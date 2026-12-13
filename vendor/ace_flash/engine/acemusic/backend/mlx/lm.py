"""Resident looped language model on MLX, decoding with the DSpark draft model."""

import argparse
import os
from pathlib import Path

from mlx_dspark.generate import _Streamer, eos_token_ids

from ...lm import contract
from ...lm.loop_config import loop_depth
from ...lm.stages import LMStages, Paused, serve
from . import batch_round
from .lm_runtime import DRAFT_CAP, STOPS, LoopLMRuntime


class StageStream(_Streamer):
    """Forward only the IDs accepted by the target, including the initial prefill token."""

    def __init__(self, model, state, cancel, emit):
        self.model, self.state, self.cancel, self.emit = model, state, cancel, emit
        self.seen = 0
        self.marker = next(iter(STOPS[state["stage"]] or ()), None)
        super().__init__(model.tokenizer, eos_token_ids(model.tokenizer), None, STOPS[state["stage"]])

    def update(self, out_ids):
        """Emit the newly committed suffix once, stopping at the session boundary."""
        if self.cancel.exists():
            # Let DSpark flush its pending work before returning the session checkpoint.
            self.stopped = True
            return
        stage = self.state["stage"]
        ids = out_ids[self.seen :]
        self.seen = len(out_ids)
        if not ids:
            return
        if stage == "music":
            codes = contract.raw_music_tokens_from_ids(
                ids,
                music_token_id_offset=self.model.first,
                music_token_id_max=self.model.last,
            )
            self.state["ids"].extend(ids)
            self.state["music_tokens"].extend(codes)
            self.emit("delta", stage=stage, ids=ids, music_tokens=codes)
        else:
            # A speculative round may accept tokens past the textual end marker.
            # Handle a marker split across rounds or a pause at the same boundary.
            previous = self.state["ids"]
            text = self.model.decode(previous + ids)
            if self.marker in text:
                text = text[: text.index(self.marker) + len(self.marker)]
                while len(ids) > 1 and self.marker in self.model.decode(previous + ids[:-1]):
                    ids = ids[:-1]
                self.stopped = True
                self.text = text
            previous.extend(ids)
            self.emit("delta", stage=stage, ids=ids, text=text.removesuffix("</abc>"))


class AceMusicFlashLoopLM(LMStages):
    """Use the current AR runtime with the demo's prompt, pause and music-token handoff protocol."""

    # Up to four songs decode together through the batched speculative round (batch_round).
    max_batch = 4

    def __init__(self, checkpoint, drafter, draft_text=None, draft_music=None):
        import mlx.core as mx

        # None keeps the measured per-stage table (DRAFT_CAP); a value from --draft-text or
        # --draft-music replaces it, 0 decoding without proposals.
        self.draft = {"plan": draft_text, "abc": draft_text, "music": draft_music}

        # Without a limit MLX keeps every freed buffer for reuse, and the cache grew by about
        # 1 GB per song until macOS killed a worker. 2 GiB, as in the audio worker, measured
        # the same decoding speed.
        mx.set_cache_limit(2 * 1024**3)
        self.loop_depth = loop_depth()
        # With both stages disabled the worker needs only the target checkpoint.
        if draft_text == 0 and draft_music == 0:
            drafter = None
        self.runtime = LoopLMRuntime(str(checkpoint), drafter)
        bits = int(os.environ.get("ACEMUSIC_WEIGHT_BITS", "4"))
        self.runtime.load_models(bits)
        self.weight_precision = "BF16" if bits == 16 else f"{bits}-bit"
        self.tokenizer = self.runtime.tokenizer
        self.first, self.last = self.runtime.first, self.runtime.last
        self.context = 24576
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")

    def sample(self, state, *, seed, limit, cancel, emit):
        """Use the AR benchmark's single-request sampler and stream its real music tokens."""
        stage = state["stage"]
        # A pause can land just after the accepted terminal token but before stage_end.
        previous = state["ids"]
        if previous:
            if stage == "music" and previous[-1] in self.runtime.stops:
                return "stop", previous[-1]
            if stage != "music" and STOPS[stage][0] in self.decode(previous):
                return "stop", self.think_id if stage == "plan" else STOPS[stage][0]
        ids = state["prefix"] + previous
        remaining = min(limit - len(state["ids"]), self.context - len(ids))
        if remaining <= 0:
            return "length", None
        stream = StageStream(self, state, cancel, emit)
        chosen = self.sampling[stage]
        request = dict(
            stage=stage,
            ids=ids,
            limit=remaining,
            seed=seed,
            stream=stream,
            history=state["ids"],
            sampling=tuple(chosen[k] for k in ("temperature", "top_k", "top_p", "penalty", "window")),
        )
        group = getattr(self.rows, "group", None)
        result = group.decode(request) if group is not None else self.decode_rows([request])[0]
        if cancel.exists():
            raise Paused
        if stream.marker and stream.stopped:
            return "stop", self.think_id if stage == "plan" else stream.marker
        return result.finish_reason, None

    def close(self):
        """Release the local HF config view owned by this worker."""
        self.runtime.close()

    def draft_tokens(self, stage, rows):
        """Proposals per round: the requested length, else the table for that batch width."""
        requested = self.draft[stage]
        return DRAFT_CAP[stage][rows] if requested is None else requested

    def decode_rows(self, requests):
        """One stage for one request (the resident single-request sampler) or for several
        together (the batched round); requests of one call share the stage and sampling."""
        stage = requests[0]["stage"]
        temperature, top_k, top_p, penalty, window = requests[0]["sampling"]
        rule = (penalty, window) if window else None
        self.runtime.select_head(stage)
        if len(requests) == 1 or any(r["history"] for r in requests):
            # A request that resumes inside a stage carries its earlier tokens for the window
            # penalty; only the single-request sampler takes them.
            recipe = {stage: ((temperature, top_k, top_p), rule)}
            return [
                self.runtime.generate_one(
                    stage,
                    r["ids"],
                    r["limit"],
                    r["seed"],
                    recipe,
                    self.draft_tokens(stage, 1),
                    streamer=r["stream"],
                    history=r["history"],
                )
                for r in requests
            ]
        committed = [[] for _ in requests]

        def on_commit(row, tokens):
            # Stream each row as the single sampler does; a pause or an end marker ends the row.
            committed[row].extend(tokens)
            stream = requests[row]["stream"]
            stream.update(committed[row])
            return stream.stopped

        results, _ = batch_round.batch_speculate(
            self.runtime.target,
            self.tokenizer,
            self.runtime.drafter,
            [r["ids"] for r in requests],
            limits=[r["limit"] for r in requests],
            stops=STOPS[stage],
            seed=requests[0]["seed"],
            rule=rule,
            draft_tokens=self.draft_tokens(stage, len(requests)),
            on_commit=on_commit,
            stage=self.runtime.music_stage if stage == "music" else None,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        return results


def main():
    """Start the resident MLX language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, help="DSpark draft model")
    parser.add_argument("--draft-text", type=int, help="draft proposals per round for text tokens")
    parser.add_argument("--draft-music", type=int, help="draft proposals per round for music tokens")
    args = parser.parse_args()
    serve(
        lambda: AceMusicFlashLoopLM(args.checkpoint, args.drafter, args.draft_text, args.draft_music),
        args.checkpoint,
        backend="mlx",
    )


if __name__ == "__main__":
    main()
