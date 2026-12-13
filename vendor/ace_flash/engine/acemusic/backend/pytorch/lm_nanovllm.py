"""Flash Loop 2 on a hand-written Qwen3.5 backbone, with a captured HIP decode graph.

This runtime exists because the portable path (`lm_transformers.py`) decodes one token at a
time through Transformers' generic cache, paying a Python and kernel-launch cost per layer
visit. Here the decode step is one captured graph: the 32 visits, the 8 full-attention
layers, the 24 gated delta rule layers and the output head replay with a single launch.

What it keeps from the other runtimes, because the sampler must not drift:

* the released sampling recipe: window repetition penalty, top-k with ties by id, then top-p
  (imported from `lm_transformers.py` rather than copied);
* the stage mask of the music stage and the stop tokens of every stage;
* the loop layout and the learned injection, which `model.py` mirrors from
  `lm_transformers.Boundary` and `lm_loop_rocm.loop_forward`.

What it deliberately does not have yet: batching (``max_batch`` is one) and the host-side split
of the embedding table. The DSpark drafter is implemented and verified (`nanovllm/dspark.py`,
`nanovllm/speculative.py`) but not wired in: a verification block of nine rows measured 150 ms
against 21 ms for one captured token here, because the delta-rule layers update their state once
per position, so a round of three tokens costs what fourteen do. It needs a block kernel for the
recurrence before it can be enabled; the numbers are in the backend README.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter

from ...host.accelerator import enable_gpu_compatibility

# Moore Threads: the compatibility layer must precede the first ``import torch`` below.
enable_gpu_compatibility()

import torch

from ...lm import contract
from ...lm.stages import LMStages, Paused, serve
from ...host.logging_setup import get_logger
from .lm_transformers import SAMPLES, penalize, truncate
from .nanovllm import NanoVLLMRunner

try:
    import triton
    import triton.language as tl
except ImportError:  # the worker keeps the counting chain on a build without Triton
    triton = None

# gfx1200 is outside PyTorch's default ROCm flash list; without this the AOTriton prefill
# kernels are never used. Set before the first CUDA call, which is why it is module level.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


if triton is not None:

    @triton.jit
    def _penalty_kernel(logits_ptr, ring_ptr, table_ptr, WINDOW, W: tl.constexpr):
        """Scale one row of logits by the window repetition penalty.

        One program per entry of the window: it counts how often its row appears among the
        window's last ``WINDOW`` entries and skips itself when an earlier entry already
        carries that row, so a row is written exactly once with its total count — which is
        what counting the window in Python and writing each distinct row once produces.
        ``table[count]`` is ``float(penalty) ** count``, rounded once in double precision, so
        the factor is the reference's to the bit.
        """
        lane = tl.program_id(0)
        offsets = tl.arange(0, W)
        window = tl.load(ring_ptr + offsets, mask=offsets < WINDOW, other=-1)
        row = tl.load(ring_ptr + lane, mask=lane < WINDOW, other=-1)
        mine = window == row
        count = tl.sum(mine.to(tl.int32), axis=0)
        earlier = tl.sum((mine & (offsets < lane)).to(tl.int32), axis=0)
        # A row the head does not score is stored as -1 and never written back.
        apply = (lane < WINDOW) & (row >= 0) & (earlier == 0)
        address = tl.where(apply, row, 0)
        value = tl.load(logits_ptr + address, mask=apply, other=0.0)
        factor = tl.load(table_ptr + count, mask=apply, other=1.0)
        tl.store(logits_ptr + address, tl.where(value < 0, value * factor, value / factor), mask=apply)


log = get_logger("lm/nanovllm")


class AceMusicFlashNanoVLLMLM(LMStages):
    """Serve the shared stage protocol from the captured-graph runner."""

    # One sequence, one graph: the runner keeps a single KV cache and a single recurrence.
    max_batch = 1

    def __init__(self, checkpoint, *, device=None, dtype="bfloat16", context=None, eager=None):
        from transformers import AutoTokenizer

        checkpoint = Path(checkpoint)
        self.dtype = SAMPLES[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, extra_special_tokens={})
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stops = contract.stop_token_ids(self.tokenizer)
        self.cot_stops = contract.cot_stop_token_ids(self.tokenizer)
        log.info("building the Flash loop from {}", checkpoint)
        self.runner = NanoVLLMRunner(checkpoint, device=device, dtype=dtype, context=context or 24576, eager=eager)
        self.loop_depth = (len(self.runner.model.layout) - 16) // 8
        self.config = self.runner.config
        self.weight_precision = self.runner.weight_precision
        # A packed layer keeps its weights as buffers, so both lists have to be counted; the
        # caches and rotary tables are buffers too, and they are part of what the card holds.
        weights = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.runner.model.parameters(), *self.runner.model.buffers())
        )
        log.info(
            "language model ready: {} logical visits over {} physical layers, {}, "
            "{:.2f} GiB of weights on {}, context {}",
            len(self.runner.model.layout),
            24,
            self.weight_precision,
            weights / 2**30,
            self.runner.device,
            self.runner.context,
        )
        self.masks = {}
        self.ids = {}
        # ``row_of[token id]`` is that id's position among the scored rows, or missing when the
        # stage cannot emit it; ``None`` while the head scores the whole table.
        self.row_of = None
        # The repetition penalty's window and its powers, kept on the card: see ``penalize``.
        self.ring = None
        self.ring_len = 0
        self.ring_at = 0
        self.factor_table = None
        self.factor_key = None

    def mask(self, stage):
        """Tokens a text stage may emit, as a boolean row of forbidden ids.

        Only the ABC stage needs one: the plan stage scores the whole vocabulary and the
        music stage scores just its own rows, which is the same restriction without paying
        to mask 280 845 values every token.
        """
        if stage not in self.masks:
            allowed = torch.ones(self.config.vocab_size, dtype=torch.bool)
            if stage == "abc":
                allowed[self.text_limit :] = False
            self.masks[stage] = (~allowed).to(self.runner.device)
        return self.masks[stage]

    def stage_ids(self, stage):
        """The token ids the head scores in this stage, sorted; ``None`` for the whole table.

        The music stage may only emit music codes and its stop tokens, so its head multiplies
        the hidden row by 32 770 of the 280 845 embedding rows: 134 MiB of weights per token
        instead of 1.07 GiB. The distribution over those rows is the one masking produces.
        """
        if stage != "music":
            return None
        if "music" not in self.ids:
            self.ids["music"] = sorted({*range(self.first, self.last + 1), *self.stops})
        return self.ids["music"]

    def pick(self, logits, stage, recipe, history, generator):
        """One row from the stage distribution: mask, window penalty, top-k, top-p.

        Returns a device scalar, so the caller can turn it into a token id and read that back
        in one round trip instead of stopping twice per token.
        """
        if stage == "abc":
            logits = logits.masked_fill(self.mask(stage), float("-inf"))
        logits = self.penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = torch.softmax(logits, dim=-1)
        probs = truncate(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])
        return torch.multinomial(probs, 1, generator=generator)[0]

    def penalize(self, logits, history, penalty, window):
        """The window repetition penalty over the scored rows, counted on the card.

        ``lm_transformers.penalize`` works on the full vocabulary; here the rows are a subset,
        so the history is mapped to row indices first (``self.row_of``, built once per stage)
        and ids outside it are dropped, which is what masking them to minus infinity does in
        the reference.

        The reference counts the window in Python and then hands the (row, factor) pairs to
        the device once per token. On this ROCm build those two small host-to-device copies
        cost about 0.9 ms of a 19 ms token — most of the sampler — so the window instead lives
        in device memory here, and a stage extends it by the single row it just emitted with
        one element store. That keeps the reference's arithmetic: a token's logit is scaled by
        ``penalty`` once per occurrence among the last ``window`` of them, negative logits up
        and positive ones down.
        """
        if not window or penalty == 1 or not history:
            return logits
        ring = self._penalty_window(history, window)
        table = self._penalty_factors(penalty, window)
        # A device scalar leaves the row's own dtype alone; ``pick`` hands in float32.
        out = logits if logits.dtype == torch.float32 else logits.float()
        if triton is None or not out.is_cuda or not out.is_contiguous():
            # Without Triton the whole-vocabulary case is the reference function itself; a
            # narrowed head has to map ids to rows first, which is what ``_penalty_rows``
            # does with the same window.
            if self.row_of is None:
                return penalize(out, history, penalty, window)
            return self._penalty_rows(out, ring, table, window)
        out = out.clone()
        _penalty_kernel[(triton.next_power_of_2(window),)](
            out, ring, table, window, W=triton.next_power_of_2(window), num_warps=1
        )
        return out

    @staticmethod
    def _penalty_rows(out, ring, table, window):
        """The same arithmetic in library kernels, for a build without Triton."""
        device = ring.device
        same = ring[:, None] == ring[None, :]
        counts = same.sum(dim=1)
        # One write per distinct row: repeated occurrences all carry the same total count.
        first = same.to(torch.uint8).argmax(dim=1)
        keep = (torch.arange(window, device=device) == first) & (ring >= 0)
        rows = ring[keep]
        if rows.numel() == 0:
            return out
        factor = table[counts[keep]]
        values = out[rows]
        return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))

    def _penalty_factors(self, penalty, window):
        """``penalty ** count`` for every count the window can produce.

        Built once per stage in double precision and rounded to float32, which is the value
        ``float(penalty) ** count`` produces in the reference count; a float32 ``torch.pow``
        of the same numbers differs in the last bit for the larger exponents.
        """
        key = (float(penalty), window)
        if self.factor_key != key:
            self.factor_table = torch.tensor(
                [float(penalty) ** count for count in range(window + 1)], dtype=torch.float32, device=self.runner.device
            )
            self.factor_key = key
        return self.factor_table

    def _penalty_window(self, history, window):
        """The last ``window`` scored rows of the stage, as one device buffer.

        ``history`` is the stage's own tokens and only ever grows, so the buffer is extended by
        whatever arrived since the last call. A new stage — or a stage resumed with a longer
        history — refills it in one go.
        """
        device = self.runner.device
        if self.ring is None or self.ring.numel() != window or len(history) < self.ring_len:
            self.ring = torch.full((window,), -1, dtype=torch.int64, device=device)
            self.ring_len, self.ring_at = 0, 0
        tail = history[self.ring_len :]
        if not tail:
            return self.ring
        if self.row_of is None:
            rows = [int(token) for token in tail]
        else:
            # An id the head does not score cannot be penalised, which is what masking it to
            # minus infinity does; -1 marks it in the buffer and is never written back.
            rows = [self.row_of.get(int(token), -1) for token in tail]
        if len(rows) >= window:
            self.ring.copy_(torch.tensor(rows[-window:], dtype=torch.int64, device=device))
            self.ring_at = 0
        elif len(rows) == 1:
            # The steady case: a device-side element store, no host-to-device copy.
            self.ring[self.ring_at].fill_(rows[0])
            self.ring_at = (self.ring_at + 1) % window
        else:
            places = (self.ring_at + torch.arange(len(rows), device=device)) % window
            self.ring.index_copy_(0, places, torch.tensor(rows, dtype=torch.int64, device=device))
            self.ring_at = (self.ring_at + len(rows)) % window
        self.ring_len = len(history)
        return self.ring

    def sample(self, state: dict, *, seed: int, limit: int, cancel: Path, emit):
        """Prefill the stage's prefix once, capture, then replay one token per step."""
        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.runner.context - len(prefix))
        if remaining <= 0:
            return "length", None
        recipe = self.sampling[stage]
        # The penalty window covers the stage's own tokens, including those of a resumed stage.
        history = list(state["ids"])
        generator = torch.Generator(device=self.runner.device).manual_seed(int(seed))
        ids = self.stage_ids(stage)
        vocabulary = self.runner.set_vocabulary(ids)
        self.row_of = None if vocabulary is None else {int(token): row for row, token in enumerate(ids)}
        started = perf_counter()
        logits = self.runner.prefill(prefix)
        prefill = perf_counter() - started
        log.info(
            "stage {}: prefilled {} tokens in {:.2f} s ({:.1f} tok/s), {} tokens to generate",
            stage,
            len(prefix),
            prefill,
            len(prefix) / prefill if prefill > 0 else 0.0,
            remaining,
        )
        emit("cache", stage=stage, candidate=len(prefix), hit=None, enabled=False)
        self.runner.capture()
        for index in range(remaining):
            if cancel.exists():
                raise Paused
            row = self.pick(logits.float(), stage, recipe, history, generator)
            token = int(row) if vocabulary is None else int(vocabulary[row])
            history.append(token)
            state["ids"].append(token)
            if stage == "music":
                codes = contract.raw_music_tokens_from_ids(
                    [token], music_token_id_offset=self.first, music_token_id_max=self.last
                )
                state["music_tokens"].extend(codes)
                emit("delta", stage=stage, ids=[token], music_tokens=codes)
                if token in self.stops:
                    return "stop", token
            else:
                text = self.decode(state["ids"])
                if stage == "abc":
                    if "</abc>" in text:
                        emit("delta", stage=stage, ids=[token], text=text)
                        return "stop", "</abc>"
                    emit("delta", stage=stage, ids=[token], text=text.removesuffix("</abc>"))
                    if token in self.cot_stops:
                        return "stop", token
                else:
                    emit("delta", stage=stage, ids=[token], text=text)
                    if token in self.cot_stops:
                        return "stop", token
            if index + 1 < remaining:
                logits = self.runner.decode(token)
        return "length", None

    def close(self):
        """Release the graph, the caches and the weights."""
        log.info("releasing the language model weights")
        self.ring = None
        self.ring_len = 0
        self.ring_at = 0
        self.factor_table = None
        self.factor_key = None
        self.runner.release()
        self.config = None


def main():
    """Start the resident captured-graph language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", help="Torch device; defaults to cuda, then cpu")
    parser.add_argument("--dtype", choices=tuple(SAMPLES), default="bfloat16")
    parser.add_argument(
        "--context", type=int, default=None, help="KT cache length and loop state table; defaults to 24576"
    )
    parser.add_argument("--eager", action="store_true", help="decode without a captured graph, for A/B comparisons")
    parser.add_argument(
        "--bits",
        type=int,
        choices=(4, 8, 16),
        default=None,
        help="pack the linears of a bfloat16 checkpoint to this width; a "
        "pack-quantized checkpoint runs at the width it was written with. "
        "Defaults to 4, where a decode step reads the fewest bytes",
    )
    args = parser.parse_args()
    # The runner reads the width from the environment, which is also how the service passes
    # it. Leaving it unset lets the checkpoint's own scheme (W4A16/W8A16) decide, and a
    # bfloat16 checkpoint keep the four-bit default.
    if args.bits is not None:
        os.environ["ACEMUSIC_NANOVLLM_BITS"] = str(args.bits)
    serve(
        lambda: AceMusicFlashNanoVLLMLM(
            args.checkpoint, device=args.device, dtype=args.dtype, context=args.context, eager=args.eager
        ),
        args.checkpoint,
        backend="nanovllm",
    )


if __name__ == "__main__":
    main()
