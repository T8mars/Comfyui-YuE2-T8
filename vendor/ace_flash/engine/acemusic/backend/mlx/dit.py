"""Native MLX inference for the streaming DiT (music tokens to audio latents).

The caption and lyrics encoders use the selected MLX model precision.
"""

from collections import OrderedDict
import json
import math
import os
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gated_delta
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from ...dit_refiner import MISSING_REFINER
from ...solver import ab3
from ...timeline import WINDOW_FRAMES


def _rms(x, weight, eps):
    return mx.fast.rms_norm(x.astype(mx.float32), 1 + weight.astype(mx.float32), eps).astype(x.dtype)


class OffsetRMSNorm(nn.RMSNorm):
    """Apply Qwen's learned offset before rounding back to BF16."""

    def __call__(self, x):
        return _rms(x, self.weight, self.eps)


def _gdn(layer, x, kernel):
    """Keep the trained normalization and run the fused MLX recurrence."""
    batch, time, _ = x.shape
    qkv = layer.in_proj_qkv(x)
    qkv = nn.silu(layer.conv1d(mx.pad(qkv, [(0, 0), (layer.conv_kernel_size - 1, 0), (0, 0)])))
    q, k, v = mx.split(qkv, [layer.key_dim, 2 * layer.key_dim], axis=-1)
    q = q.reshape(batch, time, layer.num_k_heads, layer.head_k_dim)
    k = k.reshape(q.shape)
    v = v.reshape(batch, time, layer.num_v_heads, layer.head_v_dim)
    refiner_query = q  # The refiner reads the post-convolution query before L2 normalization.
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    a = layer.in_proj_a(x).astype(mx.float32)
    beta = mx.sigmoid(layer.in_proj_b(x)).astype(mx.float32)
    log_decay = -mx.exp(layer.A_log.astype(mx.float32)) * nn.softplus(a + layer.dt_bias)
    recurrent = mx.zeros((batch, layer.num_v_heads, layer.head_v_dim, layer.head_k_dim), dtype=mx.float32)
    out, _ = kernel(
        q.astype(mx.float32) * (layer.head_k_dim**-0.5),
        k.astype(mx.float32),
        v.astype(mx.float32),
        mx.exp(log_decay),
        beta,
        recurrent,
    )
    # The original GDN returns the input dtype before gated RMS normalization.
    out = out.astype(x.dtype).astype(mx.float32)
    normalized = mx.fast.rms_norm(out, None, layer.layer_norm_epsilon).astype(x.dtype) * layer.norm.weight
    gate = nn.silu(layer.in_proj_z(x).reshape(v.shape).astype(mx.float32))
    return layer.out_proj((normalized * gate).astype(x.dtype).reshape(batch, time, -1)), refiner_query


def _refiner_constants(weights, config, *, bidirectional):
    """Extract a complete six-layer refiner set before native strict weight loading."""
    fields = ("refiner_key", "refiner_value", "refiner_scale")
    found = {key for key in weights if key.rsplit(".", 1)[-1] in fields}
    if not found:
        if bidirectional:
            raise ValueError(MISSING_REFINER)
        return {}
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
    if not bidirectional or config["num_hidden_layers"] != 24 or config["hidden_size"] != 2048 or found != expected:
        raise ValueError("Refiner constants must cover exactly the six final Flash DiT blocks")
    result = {}
    for i in range(18, 24):
        key, value, scale = (weights.pop(f"layers.{i}.{name}") for name in fields)
        if (
            key.shape != (16, 2048)
            or value.shape != key.shape
            or scale.shape != ()
            or key.dtype != mx.bfloat16
            or value.dtype != mx.bfloat16
            or scale.dtype != mx.float32
        ):
            raise ValueError(f"Invalid shape or dtype of the refiner constants for layer {i}")
        # Materialize the per-head views once, independently of the song length.
        heads = config["num_attention_heads"] if i in (19, 23) else config["linear_num_key_heads"]
        dim = 2048 // heads
        key = key.reshape(16, heads, dim).transpose(1, 0, 2)
        value = value.reshape(16, heads, dim).transpose(1, 0, 2)
        mx.eval(key, value, scale)
        result[i] = key, value, scale
    return result


def _attention_with_query(layer, x, mask):
    """Run native attention and recover its normalized, rotated query."""
    # mlx-lm exposes only the mixed output. Keep its attention implementation and
    # construct the same query expression for MLX's compiled graph to share.
    output = layer(x, mask)
    q, _ = mx.split(layer.q_proj(x).reshape(*x.shape[:2], layer.num_attention_heads, -1), 2, axis=-1)
    q = layer.rope(layer.q_norm(q).transpose(0, 2, 1, 3))
    return output, q.transpose(0, 2, 1, 3)


def _apply_refiner(output, query, constants, audio_start, mask):
    """Read 16 refiner vectors only at valid audio positions, before the residual."""
    key, value, scale = constants
    batch, _, heads, dim = query.shape
    q = query[:, audio_start:].transpose(0, 2, 1, 3)
    delta = mx.fast.scaled_dot_product_attention(q, key[None], value[None], scale=dim**-0.5)
    delta = delta.transpose(0, 2, 1, 3).reshape(batch, -1, heads * dim)
    audio = output[:, audio_start:]
    refined = audio + (delta.astype(mx.float32) * scale).astype(audio.dtype)
    if mask is not None:
        # The same valid endpoint used by the reverse scan excludes streaming padding.
        valid = mx.isfinite(mask[..., audio_start:]).reshape(1, -1, 1)
        refined = mx.where(valid, refined, audio)
    return mx.concatenate((output[:, :audio_start], refined), axis=1)


class Tower:
    def __init__(self, config, weights, *, norm, bidirectional, bits=16):
        self.refiner_constants = _refiner_constants(weights, config, bidirectional=bidirectional)
        args = TextModelArgs.from_dict({"model_type": "qwen3_5", **config})
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.eps, self.norm, self.bidirectional = args.rms_norm_eps, norm, bidirectional
        self.gdn_kernel = gated_delta.gated_delta_kernel
        if bidirectional and mx.metal.is_available() and mx.device_info().get("device_name") == "Apple M5 Max":
            # The long DiT forward uses more GPU lanes with one value row per SIMD group.
            # Stock mlx-lm versions without a separate selector keep their native kernel.
            self.gdn_kernel = getattr(gated_delta, "gated_delta_kernel_unpacked", self.gdn_kernel)
        for i, layer in enumerate(self.layers):
            if not layer.is_linear:
                layer.self_attn.q_norm = OffsetRMSNorm(args.head_dim, eps=self.eps)
                layer.self_attn.k_norm = OffsetRMSNorm(args.head_dim, eps=self.eps)
            prefix = f"layers.{i}."
            loaded = []
            for key, tensor in weights.items():
                if not key.startswith(prefix):
                    continue
                name = key.removeprefix(prefix)
                value = tensor.astype(mx.bfloat16)
                if name.endswith("conv1d.weight"):
                    value = value.swapaxes(1, 2)
                loaded.append((name, value))
            layer.load_weights(loaded, strict=True)
            if bits != 16:
                nn.quantize(layer, group_size=64, bits=bits)
            layer.eval()
        # Materialize the converted weights now. A compiled function captures them as
        # constants; left lazy, every new input shape (each song's text length) would
        # evaluate and keep its own copy of the whole tower.
        mx.eval([layer.parameters() for layer in self.layers])
        self.compiled = mx.compile(self.forward)

    def forward(self, x, attention=None, reverse=None, audio_start=None):
        # Keep the default dispatch for short prefixes, including the text encoders.
        kernel = self.gdn_kernel if x.shape[1] >= WINDOW_FRAMES else gated_delta.gated_delta_kernel
        for index, layer in enumerate(self.layers):
            normalized = _rms(x, layer.input_layernorm.weight, self.eps)
            constants = self.refiner_constants.get(index)
            if not layer.is_linear:
                if constants is None:
                    update = layer.self_attn(normalized, attention)
                else:
                    update, query = _attention_with_query(layer.self_attn, normalized, attention)
            elif self.bidirectional and index % 2 == 1:
                update, query = _gdn(layer.linear_attn, normalized[:, reverse], kernel)
                update = update[:, reverse]
                if constants is not None:
                    # Put the query back in song order before selecting audio positions.
                    query = query[:, reverse]
            else:
                update, query = _gdn(layer.linear_attn, normalized, kernel)
            if constants is not None:
                if audio_start is None:
                    raise ValueError("Refiner inference requires the native audio start position")
                update = _apply_refiner(update, query, constants, audio_start, attention)
            x = x + update
            x = x + layer.mlp(_rms(x, layer.post_attention_layernorm.weight, self.eps))
        return _rms(x, self.norm, self.eps)


@mx.compile
def _apg(cond, uncond, previous, valid, momentum, eta, threshold, scale):
    delta = ((cond - uncond) + momentum * previous) * valid
    value = delta.astype(mx.float32)
    direction = cond.astype(mx.float32) * valid
    if threshold > 0:
        norm = mx.sqrt(mx.sum(value * value, axis=0)).astype(delta.dtype)
        factor = mx.minimum(1, mx.array(threshold, dtype=delta.dtype) / mx.maximum(norm, 1e-12))
        value = (delta * factor).astype(mx.float32)
    unit = direction / mx.maximum(mx.sqrt(mx.sum(direction * direction, axis=0)), 1e-12)
    parallel = mx.sum(value * unit, axis=0) * unit
    orthogonal = (value - parallel).astype(cond.dtype)
    guided = cond + (scale - 1) * (orthogonal + eta * parallel.astype(cond.dtype))
    return guided.astype(mx.float32) * valid, delta


class AceMusicFlashDiT:
    def __init__(self, assets):
        from transformers import AutoTokenizer

        precision = os.environ.get("ACEMUSIC_WEIGHT_BITS", "4")
        if precision not in {"4", "8", "16"}:
            raise ValueError(f"ACEMUSIC_WEIGHT_BITS must be 4, 8, or 16 (got {precision!r})")
        text_bits = int(precision)
        self.text_encoder_bits = text_bits
        config = json.loads((assets / "config.json").read_text())
        self.settings = config["sampler"]
        self.weights = mx.load(str(assets / "weights.safetensors"))

        def tower(prefix):
            # Release each tower's checkpoint tensors once its runtime weights are ready.
            return {
                key.removeprefix(prefix): self.weights.pop(key) for key in tuple(self.weights) if key.startswith(prefix)
            }

        self.prompt = Tower(
            config["text_tower"],
            tower("prompt_encoder.transformer."),
            norm=self.weights["prompt_encoder.norm.weight"],
            bidirectional=False,
            bits=text_bits,
        )
        self.lyric = Tower(
            config["text_tower"],
            tower("lyrics_encoder.transformer."),
            norm=self.weights["lyrics_encoder.norm.weight"],
            bidirectional=False,
            bits=text_bits,
        )
        self.backbone = Tower(
            config["tower"],
            tower("model.transformer."),
            norm=self.weights["model.final_norm.weight"],
            bidirectional=True,
        )
        self.embed = {}
        for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
            # Release the original table after packing. Lookup unpacks only the selected rows.
            weight = self.weights.pop(f"{prefix}.embed_tokens.weight")
            embedding = nn.Embedding(*weight.shape)
            embedding.weight = weight
            if text_bits != 16:
                embedding = embedding.to_quantized(group_size=64, bits=text_bits)
            self.embed[name] = embedding
            mx.eval(self.embed[name].parameters())
        self.tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer", local_files_only=True)
        self.text_cache = {name: OrderedDict() for name in self.embed}
        # Audio frames per DiT token; the projections hold one slice per frame of a patch.
        pin = self.weights["model.proj_in.weight"]
        self.patch = pin.shape[-1]
        self.input_weight = mx.concatenate([pin[..., i] for i in range(self.patch)], axis=1)
        # Load the remaining weights once (lazy constants are re-evaluated per compiled shape).
        mx.eval(self.weights, self.input_weight)
        self.forward = mx.compile(self._forward)

    def _linear(self, x, name):
        return mx.addmm(self.weights[f"model.{name}.bias"], x, self.weights[f"model.{name}.weight"].T)

    def conditions(self, request):
        from ...lm.conditions import Condition, format_condition

        caption, lyrics = format_condition(Condition(**request))
        embeddings, hits = [], {}
        for name, text, limit, tower in (("prompt", caption, 512, self.prompt), ("lyric", lyrics, 2048, self.lyric)):
            cache = self.text_cache[name]
            hits[name] = text in cache
            if hits[name]:
                cache.move_to_end(text)
            else:
                ids = self.tokenizer(text, truncation=True, max_length=limit)["input_ids"]
                value = tower.compiled(self.embed[name](mx.array(ids))[None], "causal")[0]
                cache[text] = value
                if len(cache) > 8:
                    cache.popitem(last=False)
            embeddings.append(cache[text])
        return embeddings, hits

    def prepare_condition(self, request):
        started = perf_counter()
        states, hits = self.conditions(request)
        mx.eval(states)
        now = perf_counter()
        return {"seconds": now - started, "finished_at": now, "cache_hits": hits}

    def _forward(self, latent, static, music, text, time, attention, reverse):
        target = self._linear(latent.astype(mx.bfloat16), "target_proj")
        patches = mx.concatenate((target, static), axis=1).reshape(latent.shape[0] // self.patch, -1)
        audio = mx.addmm(self.weights["model.proj_in.bias"], patches, self.input_weight.T) + music
        frequencies = mx.exp(-math.log(10000) * mx.arange(128, dtype=mx.float32) / 128)
        theta = time * frequencies
        time_embedding = mx.concatenate((mx.cos(theta), mx.sin(theta)))[None].astype(mx.bfloat16)
        time_embedding = self._linear(nn.silu(self._linear(time_embedding, "t_embed.mlp.0")), "t_embed.mlp.2")
        sequence = mx.concatenate((text, time_embedding, audio))[None]
        hidden = self.backbone.forward(sequence, attention, reverse, text.shape[0] + 1)[0, -audio.shape[0] :]
        weight = self.weights["model.proj_out.weight"]
        bias = self.weights["model.proj_out.bias"]
        expanded = mx.stack([mx.addmm(bias, hidden, weight[..., i]) for i in range(self.patch)], axis=1)
        return self._linear(expanded.reshape(latent.shape[0], -1), "flow_head")

    def generate(
        self, ids, condition, reference, *, seed, redo, steps, scale, sampler="ab3", noise=None, full_context=False
    ):
        frames = len(ids)
        # The live streaming path keeps its original padded 768-frame shape; the rows past the
        # song are left out of attention. A whole song follows the full-song recipe, as the
        # PyTorch and C++ DiTs do: an odd length gets one more row, holding silence, the final
        # token repeated and the mask id 0, and it takes part in attention.
        if full_context:
            model_frames = frames + frames % 2
            patches = model_frames // self.patch
        else:
            model_frames = WINDOW_FRAMES
            patches = (frames + self.patch - 1) // self.patch
        if not 0 < frames <= model_frames or not 0 <= redo <= len(reference) < frames:
            raise ValueError("invalid DiT window")
        if any(type(code) is not int or not 0 <= code < 32768 for code in ids):
            raise ValueError("invalid music token")
        started = perf_counter()
        (prompt, lyric), hits = self.conditions(condition)
        mx.eval(prompt, lyric)
        condition_done = perf_counter()
        pos = mx.arange(model_frames)
        marks = mx.where(pos % 5 == 0, pos // 5 + 1, 0)
        silence = self.weights["silence_latents"][0]
        source = mx.tile(silence, (math.ceil(model_frames / len(silence)), 1))[:model_frames]
        static = mx.concatenate(
            (
                self._linear(source.astype(mx.bfloat16), "src_proj"),
                self.weights["model.embeddings.mask_embed.weight"][
                    (pos < frames).astype(mx.int32) if full_context else mx.ones_like(pos)
                ],
                self.weights["model.embeddings.time_embed.weight"][marks],
            ),
            axis=1,
        )
        codes = mx.array(ids + [ids[-1]] * (model_frames - frames))
        music = self.weights["model.embeddings.ace_music_token_embed.weight"][codes].reshape(
            model_frames // self.patch, -1
        )
        music = music @ self.weights["model.embeddings.ace_music_token_proj.weight"].T
        vocal = self.weights["model.vocal_ref_encoder.null_token"].reshape(1, -1)
        text = mx.concatenate((self._linear(prompt, "prompt_proj"), self._linear(lyric, "lyric_proj"), vocal))
        null = mx.concatenate(
            (
                self._linear(mx.broadcast_to(self.weights["prompt_null_emb"], prompt.shape), "prompt_proj"),
                self._linear(mx.broadcast_to(self.weights["lyrics_null_emb"], lyric.shape), "lyric_proj"),
                vocal,
            )
        )
        sequence = mx.arange(len(text) + 1 + model_frames // self.patch)
        valid_end = len(text) + 1 + patches
        attention = mx.where(sequence < valid_end, 0.0, -mx.inf).astype(mx.bfloat16)[None, None, None]
        reverse = mx.where(sequence < valid_end, valid_end - 1 - sequence, sequence)
        valid = (pos < frames)[:, None]
        if full_context:
            # Noise for the song's own rows only (the same values as PyTorch's seeded noise);
            # the padding row starts, and stays, at the silence latent.
            if noise is None:
                noise = mx.random.normal((frames, 128), key=mx.random.key(seed))
            noise = mx.concatenate((noise[:frames], source[frames:].astype(noise.dtype)))
        elif noise is None:
            noise = mx.random.normal((model_frames, 128), key=mx.random.key(seed))
        elif len(noise) == frames and frames < model_frames:
            noise = mx.pad(noise, [(0, model_frames - frames), (0, 0)])
        locked = len(reference) - redo
        momentum = mx.zeros((model_frames, 128), dtype=mx.bfloat16)
        opts = self.settings
        mx.eval(static, music, text, null, attention, reverse, noise)

        def velocity(x, time, step, midpoint):
            nonlocal momentum
            if locked:
                x = mx.concatenate(((1 - time) * reference[:locked] + time * noise[:locked], x[locked:]))
            t = mx.array(time, dtype=mx.float32)
            pred = self.forward(x, static, music, text, t, attention, reverse)
            if scale == 1 or not opts["cfg_interval_start"] <= step / steps < opts["cfg_interval_end"]:
                return pred.astype(mx.float32) * valid
            uncond = self.forward(x, static, music, null, t, attention, reverse)
            if opts["guidance_mode"] == "cfg":
                return (uncond + scale * (pred - uncond)).astype(mx.float32) * valid
            value, updated = _apg(
                pred, uncond, momentum, valid, opts["apg_momentum"], opts["apg_eta"], opts["apg_norm_threshold"], scale
            )
            if not midpoint:
                momentum = updated
            return value

        def update(state, value, delta):
            state = state - delta * value
            mx.eval(state, momentum)
            return state

        grid = mx.linspace(1, 0, steps + 1)
        shift = opts["shift"]
        grid = (shift * grid / (1 + (shift - 1) * grid)).tolist()
        if sampler == "ab3":
            result = ab3(noise, grid, velocity, update)
        else:
            result = noise
            for index, (start, end) in enumerate(zip(grid, grid[1:])):
                result = update(result, velocity(result, start, index, False), start - end)
        if redo:
            blend = mx.linspace(0, 1, redo)[:, None]
            result = mx.concatenate(
                (
                    reference[:locked],
                    reference[locked:] * (1 - blend) + result[locked : len(reference)] * blend,
                    result[len(reference) : frames],
                )
            )
        else:
            result = mx.concatenate((reference, result[locked:frames]))
        mx.eval(result)
        return result, {
            "frames": frames,
            "model_frames": model_frames,
            "condition_cache_hit": all(hits.values()),
            "condition_seconds": condition_done - started,
            "seconds": perf_counter() - started,
            "steps": steps,
            "nfe": steps + int(sampler == "ab3"),
            "sampler": sampler,
            "gdn_backend": "mlx",
            "shift": shift,
            "guidance": opts["guidance_mode"],
            "cfg_scale": scale,
        }
