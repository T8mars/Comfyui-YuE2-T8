"""Run the DiT and the audio decoder in ``acemusic-audio`` for the music session coordinator."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ...host.loading import model_load, report_model_loads
from ...host.encoding import utf8_streams
from ...lm.conditions import Condition, format_condition
from ...host.logging_setup import configure, get_logger
from ..audio import audio_handler, serve_requests
from .engine import AUDIO_PROGRAM, LM_PROGRAM, Program, Tokenizer

log = get_logger("audio/cpp")


class Audio:
    """Both models behind the methods ``audio_handler`` calls; arrays cross as .npy files."""

    patch = 1

    def __init__(self, program, tokenizer, folder):
        self.program, self.tokenizer, self.folder = program, tokenizer, Path(folder)

    def _texts(self, request):
        """Tokenize caption and lyrics as the DiT's encoders expect them and save the ids."""
        paths = []
        for name, text, limit in zip(("prompt", "lyric"), format_condition(Condition(**request)), (512, 2048)):
            paths.append(f"{name}.npy")
            np.save(self.folder / paths[-1], np.asarray(self.tokenizer.encode(text)[:limit], np.int32))
        return paths

    def prepare_condition(self, condition):
        prompt, lyric = self._texts(condition)
        seconds, prompt_hit, lyric_hit = self.program.ask(f"condition {prompt} {lyric}")
        return {
            "seconds": float(seconds),
            "finished_at": perf_counter(),
            "cache_hits": {"prompt": prompt_hit == "1", "lyric": lyric_hit == "1"},
        }

    def generate(self, music_tokens, condition, reference, *, seed, redo, steps, scale, sampler, full_context):
        prompt, lyric = self._texts(condition)
        np.save(self.folder / "music_tokens.npy", np.asarray(music_tokens, np.int32))
        np.save(self.folder / "reference.npy", np.asarray(reference, np.float32))
        frames, model_frames, condition_seconds, seconds, hit = self.program.ask(
            f"dit music_tokens.npy {prompt} {lyric} reference.npy latent.npy "
            f"{seed} {redo} {steps} {sampler} {int(full_context)}"
        )
        return np.load(self.folder / "latent.npy"), {
            "frames": int(frames),
            "model_frames": int(model_frames),
            "steps": steps,
            "nfe": steps + int(sampler == "ab3"),
            "sampler": sampler,
            "condition_cache_hit": hit == "1",
            "condition_seconds": float(condition_seconds),
            "seconds": float(seconds),
            "gdn_backend": "ggml",
            "guidance": "none",
            "cfg_scale": scale,
        }

    def _decode(self, latent, start_sample, first_piece):
        np.save(self.folder / "decode.npy", np.asarray(latent, np.float32))
        self.program.ask(f"decode decode.npy pcm.npy {start_sample} {int(first_piece)}")
        return np.load(self.folder / "pcm.npy")

    def decode(self, latent, *, start_sample=0):
        return self._decode(latent, start_sample, False)

    def iter_pcm(self, latent, *, start_sample=0):
        """The first stable piece; the handler asks for nothing after it."""
        yield self._decode(latent, start_sample, True)


def serve(args):
    """Start the audio program and a vocabulary-only language-model program for tokenizing."""
    output = sys.stdout
    sys.stdout = sys.stderr
    # Loader events and replies are read as UTF-8 whatever the machine's code page is.
    utf8_streams(output, sys.stderr)
    configure("audio/cpp")
    log.info("C++ audio worker on {}", args.device or "the default ggml device")
    with TemporaryDirectory(prefix="acemusic-audio-") as folder, ExitStack() as workers:
        with report_model_loads(output, "cpp"):
            # Use relative array names on the pipe even when the user's temp path contains spaces.
            with model_load("DiT + audio decoder (combined)", f"{args.dit}; {args.decoder}"):
                command = [AUDIO_PROGRAM, "--dit", args.dit.resolve(), "--decoder", args.decoder.resolve()]
                if args.expected_refiner:
                    command.extend(["--expected-refiner", args.expected_refiner])
                if args.device:
                    command.extend(["--device", args.device])
                program = Program(command, cwd=folder)
                workers.callback(program.close)
                # Older binaries can ignore unknown arguments. Require the native loader's acknowledgement.
                if args.expected_refiner and program.ready[-1] != args.expected_refiner:
                    raise RuntimeError("The C++ audio binary needs an update for this refiner DiT")
            with model_load("Audio text tokenizer", args.lm):
                vocab = Program([LM_PROGRAM, "--model", args.lm, "--vocab-only"])
                workers.callback(vocab.close)
                tokenizer = Tokenizer(vocab)
        audio = Audio(program, tokenizer, folder)
        handle = audio_handler(
            audio, audio, backend="cpp", to_array=lambda values: values, to_numpy=lambda values: values
        )
        serve_requests(output, {"ready": "audio", "backend": "cpp", "device": program.ready[1]}, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-refiner", help="Refiner digest of the source checkpoint")
    parser.add_argument("--dit", type=Path, required=True, help="DiT GGUF")
    parser.add_argument("--decoder", type=Path, required=True, help="audio decoder GGUF")
    parser.add_argument("--lm", type=Path, required=True, help="language-model GGUF, for its tokenizer")
    parser.add_argument("--device", help="ggml device, for example CUDA0, Vulkan0, MTL0 or CPU")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
