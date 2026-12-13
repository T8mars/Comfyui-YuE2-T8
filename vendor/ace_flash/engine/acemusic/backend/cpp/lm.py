"""Resident looped language model on llama.cpp."""

import argparse
from pathlib import Path

from ...lm import contract
from ...lm.loop_config import loop_depth, ortho_epsilon
from ...lm.stages import LMStages, Paused, STOPS, serve
from .. import DRAFT_MAX, DRAFT_MUSIC, DRAFT_TEXT, draft_length
from .engine import LM_PROGRAM, Program, Tokenizer

CONTEXT = 24576


def protocol_path(path):
    """Quote paths containing spaces for C++ std::quoted, including Windows separators."""
    value = str(path)
    if any(c.isspace() for c in value) or '"' in value:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value


class AceMusicFlashLoopLM(LMStages):
    """Sample each stage in ``acemusic-lm`` and keep the stage protocol's token cursor."""

    # acemusic-lm stops a stage when the job's cancel file appears.
    cancel_file_watched = True

    # Proposals per round by stage; ``__init__`` replaces this from the options. A round costs
    # one draft pass and one target pass whatever its size, so a block of proposals pays off
    # when they hold. Measured on an RX 9060 XT with the F16 GGUF and 7 proposals: about 40% of
    # text proposals hold, which roughly doubles the rate, against about 20% for music tokens,
    # where a draft pass per target token costs more than the tokens it saves (36 against
    # 57 ms/token). The defaults live in the backend package (DRAFT_TEXT, DRAFT_MUSIC); a
    # length of 0 decodes without the draft model, which is then not even loaded.
    draft = {"plan": DRAFT_TEXT, "abc": DRAFT_TEXT, "music": DRAFT_MUSIC}

    def __init__(self, model, drafter=None, draft_text=DRAFT_TEXT, draft_music=DRAFT_MUSIC, *, checkpoint=None):
        # Plan and the score are text stages; the music stage is the music-token range.
        self.loop_depth = loop_depth()
        self.draft = {"plan": draft_text, "abc": draft_text, "music": draft_music}
        # Without proposals the program never reads the draft model, so it is not loaded either.
        drafting = drafter is not None and any(self.draft.values())
        command = [LM_PROGRAM, "--model", model, "--context", CONTEXT]
        if drafting:
            command.extend(["--drafter", drafter])
        expected_epsilon = None
        if checkpoint is not None:
            expected_epsilon = ortho_epsilon(Path(checkpoint) / "loop")
            command.extend(["--expect-ortho-eps", expected_epsilon or 0.0])
        self.program = Program(command)
        # Older packaged binaries ignore unknown options and cannot execute the new projection.
        metadata_checked = self.program.ready[-1] == "loop-checked"
        if expected_epsilon is not None and not metadata_checked:
            self.program.close()
            raise RuntimeError("Update the acemusic-cpp package to load this checkpoint.")
        precision = self.program.ready[2:-1] if metadata_checked else self.program.ready[2:]
        self.weight_precision = " ".join(precision)
        self.tokenizer = Tokenizer(self.program)
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.stops = sorted(contract.stop_token_ids(self.tokenizer))
        # First id the text stages may not emit: <|endoftext|> and everything above it.
        self.text_limit = self.tokenizer.eos_token_id

    def sample(self, state, *, seed, limit, cancel, emit):
        stage = state["stage"]
        previous = state["ids"]
        marker = next(iter(STOPS[stage] or ()), None)
        written = b""
        # A pause can land just after the accepted terminal token but before stage_end.
        if previous:
            if stage == "music" and previous[-1] in self.stops:
                return "stop", previous[-1]
            if stage != "music":
                # Tokenization and sampling share a pipe. Finish reading the retained
                # text before the sample command begins sending its token stream.
                prefix = self.decode(previous)
                if marker in prefix:
                    return "stop", self.think_id if stage == "plan" else marker
                written = prefix.encode()
        ids = state["prefix"] + previous
        remaining = min(limit - len(previous), CONTEXT - len(ids))
        if remaining <= 0:
            return "length", None

        recipe = self.sampling[stage]
        # Think may write any text and </think>; the score only text; the music stage only
        # music tokens and the two end tokens.
        allow = (self.first, self.last) if stage == "music" else (-1, -1)
        block = (-1, -1) if stage == "music" else (self.first if stage == "plan" else self.text_limit, self.last)
        stops = self.stops + ([self.think_id] if stage == "plan" else [])
        halt = cancel.path.with_name(cancel.path.name + ".halt")
        halt.unlink(missing_ok=True)
        self.program.send(
            f"sample {seed} {remaining} {recipe['temperature']} {recipe['top_k']} {recipe['top_p']} {recipe['penalty']} "
            f"{recipe['window']} {len(previous)} "
            f"{allow[0]} {allow[1]} {block[0]} {block[1]} {protocol_path(cancel.path)} {protocol_path(halt)} "
            f"{self.draft[stage]} {len(stops)} "
            f"{' '.join(map(str, stops))}\n"
            f"ids {len(ids)} {' '.join(map(str, ids))}\n"
        )
        finished = False
        while True:
            words = self.program.line().split()
            if words[0] == "end":
                break
            if finished:
                continue  # tokens sampled before the program saw the halt file
            token = int(words[1])
            if stage == "music":
                previous.append(token)
                state["music_tokens"].append(token - self.first)
                emit("delta", stage=stage, ids=[token], music_tokens=[token - self.first])
                continue
            previous.append(token)
            written += bytes.fromhex(words[2]) if len(words) > 2 else b""
            text = written.decode(errors="replace")
            if marker in text:
                text = text[: text.index(marker) + len(marker)]
                finished = True
                halt.touch()
            emit("delta", stage=stage, ids=[token], text=text.removesuffix("</abc>"))
        halt.unlink(missing_ok=True)
        if words[1] == "paused":
            raise Paused
        if finished or (stage == "plan" and words[1] == "stop" and int(words[2]) == self.think_id):
            return "stop", self.think_id if stage == "plan" else marker
        if words[1] == "stop":
            return "stop", int(words[2])
        return "length", None

    def close(self):
        self.program.close()


def main():
    """Start the resident llama.cpp language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="looped language-model GGUF")
    parser.add_argument("--checkpoint", type=Path, required=True, help="language model directory, for its step marker")
    parser.add_argument("--drafter", type=Path, help="DSpark draft model GGUF")
    parser.add_argument(
        "--draft-text",
        type=draft_length,
        default=DRAFT_TEXT,
        help=f"proposals per round for text tokens, 0 to {DRAFT_MAX}; 0 disables drafting (default: {DRAFT_TEXT})",
    )
    parser.add_argument(
        "--draft-music",
        type=draft_length,
        default=DRAFT_MUSIC,
        help=f"proposals per round for music tokens, 0 to {DRAFT_MAX}; 0 disables drafting (default: {DRAFT_MUSIC})",
    )
    args = parser.parse_args()
    serve(
        lambda: AceMusicFlashLoopLM(args.model, args.drafter, args.draft_text, args.draft_music, checkpoint=args.checkpoint),
        args.checkpoint,
        backend="cpp",
    )


if __name__ == "__main__":
    main()
