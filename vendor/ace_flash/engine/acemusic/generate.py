"""Generate one song from the command line with the language model, DiT and audio decoder.

From the repository root in the MLX environment:

    python -m acemusic.generate --target MODEL --drafter DRAFT --dit DIT \
        --decoder DECODER --caption "Instrumental piano trio" --out runs

Each run saves music.wav, the original stereo audio.f32 and streaming events in a
separate session directory. Model process logs are printed to the terminal as they arrive and
kept in the session's logs directory; pass --quiet to keep them in the files only. Pass
--audio-python when DiT uses a separate environment.
"""

import argparse
import json
from pathlib import Path

from .audio_output import committed_pcm, write_wav

from .backend import add_model_arguments, worker_commands
from .host.encoding import utf8_streams
from .host.logging_setup import configure, get_logger
from .options import validate_options
from .pipeline import Pipeline
from .session import Session
from .timeline import SAMPLE_RATE

log = get_logger("cli")


def generate(args):
    """Run both resident workers and save the same PCM that the streaming player receives."""
    configure("cli")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    log.info(
        "ACE Music V1 Flash: {}{} audio backend, {}{} language model",
        args.backend or "automatic",
        " staged" if args.staged else "",
        args.lm_backend or "automatic",
        "" if args.duration is None else f", {args.duration:g} s",
    )
    log.info("caption: {}", args.caption)
    options = validate_options(
        dict(
            caption=args.caption,
            lyrics=args.lyrics,
            seed=args.seed,
            duration=args.duration,
            abc=args.abc,
            music=True,
            score=args.score.read_text(encoding="utf-8") if args.score else None,
            sampler="ab3",
            steps=15,
            cfg_scale=1,
            fixed_window=True,
            streaming=not args.whole_song,
        )
    )
    session = Session(root, options)
    log.info("session {} | {}", session.id, session.directory)
    pipeline = Pipeline(worker_commands(args), session.directory / "logs", staged=args.staged, quiet=args.quiet)
    try:
        pipeline.run(session)
    finally:
        pipeline.close()
    if session.status != "complete":
        error = next((event["message"] for event in reversed(session.events) if event["event"] == "error"), "")
        log.error("generation {}: {}", session.status, error)
        raise RuntimeError(f"generation {session.status}: {error} (logs: {session.directory})")
    audio = committed_pcm(session.pcm)
    if not len(audio):
        raise ValueError("empty generated audio")
    gain = write_wav(audio, session.directory / "music.wav")
    log.success(
        "saved {} | {} music tokens, {} samples ({:.1f} s)",
        session.directory / "music.wav",
        len(session.state["music_tokens"]),
        len(audio),
        len(audio) / SAMPLE_RATE,
    )
    print(
        json.dumps(
            dict(
                session=str(session.directory),
                music_tokens=len(session.state["music_tokens"]),
                samples=len(audio),
                wav_gain=gain,
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # A title in any script reaches stdout and stderr; both are UTF-8, even when redirected.
    utf8_streams()
    add_model_arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--caption", required=True)
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--duration", type=float, help="requested seconds, capped at 600 (model decides when omitted)")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="write model process logs only to the session's logs directory, not to the terminal",
    )
    parser.add_argument(
        "--abc", action="store_true", help="generate a musical score (ABC notation) before the music tokens"
    )
    parser.add_argument(
        "--score",
        type=Path,
        help="an ABC file to follow (a cover): the model plans the song, then uses this score instead of writing one",
    )
    parser.add_argument(
        "--whole-song",
        action="store_true",
        help="render the song once after the last music token instead of streaming windows",
    )
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
