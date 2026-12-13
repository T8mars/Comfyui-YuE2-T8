"""Shared looped language model, stage vocabulary and DSpark sampling for Apple silicon."""

from pathlib import Path
from threading import Lock
from time import perf_counter

from ...lm import contract
from ...lm.loop_config import DraftCheckpoint, loop_depth
from ...host.loading import model_load
from ...lm.stages import STOPS
from . import sampled_round

STAGES = {"low": ("plan",), "high": ("plan", "music"), "max": ("plan", "abc", "music")}
LIMITS = {"plan": 1024, "abc": 8192}
# Draft tokens per round, by stage and number of requests decoding together. Measured on an
# M5 Max at 8-bit: a wider batch verifies more rows per round, so shorter drafts pay there.
DRAFT_CAP = {"plan": {1: 7, 2: 7, 3: 4, 4: 4}, "abc": {1: 7, 2: 7, 3: 7, 4: 7}, "music": {1: 4, 2: 4, 3: 3, 4: 3}}


def text_limit(tokenizer):
    """First token id the text stages may not emit: ``<|endoftext|>`` and everything above it.

    The reference Flash decoder masks ids from here up in the ABC stage (its
    ``ace_vocab_limit``); above it are the control tokens and the music tokens.
    """
    return int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))


class LoopLMRuntime:
    """Own the same checkpoint, draft model and stage heads in the benchmark and music worker."""

    def __init__(self, target, drafter):
        self.target_path = target
        self._draft_checkpoint = DraftCheckpoint(target, drafter, loop_depth())
        self.drafter_path = self._draft_checkpoint.path
        self.lock = Lock()
        self.state = {}
        self.model = self.target = self.tokenizer = self.drafter = None

    def close(self):
        self._draft_checkpoint.close()

    def load_models(self, bits):
        """Load the target and drafter with the same precision and stage vocabulary."""
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_dspark.load import load_drafter
        from mlx_dspark.target import Target
        from mlx_lm import load

        bits = int(bits)
        started = perf_counter()
        self.model = self.target = self.drafter = self.music_stage = None
        with self.lock:
            self.state.update(bits=None)
        mx.clear_cache()
        # The checkpoint holds weights only; the loop is built by flash_loop.py from this package.
        with model_load("Language model", self.target_path):
            model, tokenizer = load(
                self.target_path,
                trust_remote_code=True,
                model_config={
                    "model_file": str(Path(__file__).parents[2] / "lm" / "flash_loop.py"),
                    "checkpoint": self.target_path,
                },
            )
            if bits != 16:
                # MLX affine round-to-nearest on every Linear and the tied embedding, group 64.
                nn.quantize(model, group_size=64, bits=bits, mode="affine")
                mx.eval(model.parameters())
            target = Target(model, tokenizer)
            target.verify_tap()
        # The draft runs at the target's precision.
        drafter = None
        if self.drafter_path is not None:
            with model_load("DSpark drafter", self.drafter_path):
                drafter, _ = load_drafter(str(self.drafter_path), quantize=bits != 16, bits=bits if bits != 16 else 4)
        sampled_round.install()
        first, last = contract.validate_music_tokenizer(tokenizer)
        music = list(range(first, last + 1)) + sorted(contract.stop_token_ids(tokenizer))
        # Music-token stage: target head, draft head and the accept test on these tokens only.
        music_stage = sampled_round.StageVocabulary(model, drafter, music)
        # Publish only once everything is built, so a failed load leaves no half-loaded model.
        self.model, self.tokenizer, self.target, self.drafter = model, tokenizer, target, drafter
        self.first, self.last, self.music_stage = first, last, music_stage
        self.stops = set(contract.stop_token_ids(tokenizer))
        self.limit = text_limit(tokenizer)
        # Loading holds the BF16 weights next to the quantized ones; hand that back now.
        mx.clear_cache()
        with self.lock:
            self.state.update(
                bits=bits,
                load_seconds=round(perf_counter() - started, 1),
                memory_gib=round(mx.get_active_memory() / 2**30, 2),
            )

    def select_head(self, stage):
        """Apply the validated output vocabulary for this generation stage."""
        if stage == "music":
            self.music_stage.enter()
        else:
            self.music_stage.leave()
            # ABC: the reference decoder's text limit. Think must stay able to emit </think>,
            # a control token above that limit, so only the music tokens are masked there
            # (the reference masks nothing in the plan stage).
            self.model.set_head(block=(self.limit if stage == "abc" else self.first, self.last))

    def generate_one(self, stage, ids, limit, seed, recipe, draft, *, on_round=None, streamer=None, history=()):
        """Decode a single token sequence with the same sampled round on both entry points."""
        from mlx_dspark.generate import speculative_generate

        (temperature, top_k, top_p), rule = recipe[stage]
        # mlx-dspark clamps a zero proposal limit to one. Route disabled stages
        # through the target-only sampler even when another stage uses DSpark.
        if self.drafter is None or draft == 0:
            from .batch_round import batch_speculate

            emitted = []
            def commit(_row, tokens):
                if streamer is None:
                    return False
                emitted.extend(tokens)
                streamer.update(emitted)
                return streamer.stopped

            results, _ = batch_speculate(
                self.target, self.tokenizer, None, [ids], limits=[limit], stops=STOPS[stage],
                seed=seed, temperature=temperature, top_k=top_k, top_p=top_p, rule=rule,
                stage=self.music_stage if stage == "music" else None, on_commit=commit,
                prior_history=[list(history)],
            )
            return results[0]
        with sampled_round.use(*(rule or (1.0, 1)), history=history):
            return speculative_generate(
                self.target,
                self.tokenizer,
                self.drafter,
                lookup_drafts=False,
                max_draft_tokens=draft,
                prompt_ids=ids,
                max_new_tokens=limit,
                seed=seed,
                stop=STOPS[stage],
                on_round=on_round,
                _streamer=streamer,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
