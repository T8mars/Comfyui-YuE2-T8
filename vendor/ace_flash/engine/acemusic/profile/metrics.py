"""Sample and batch statistics on a common monotonic clock."""

import re
from statistics import mean, median
from time import perf_counter

from ..session import Session
from ..timeline import SAMPLE_RATE

STAGES = ("plan", "abc", "music")
OOM = re.compile(
    r"out of (?:device |gpu |system |host )?memory|OutOfMemory|bad_alloc|"
    r"cannot allocate memory|insufficient memory|MemoryError|"
    r"no available memory for the cache blocks|less than desired GPU memory utilization|"
    r"failed to allocate (?:a |compute |backend )?buffer|"
    r"VK_ERROR_OUT_OF_(?:DEVICE|HOST)_MEMORY|kIOGPUCommandBufferCallbackErrorOutOfMemory",
    re.IGNORECASE,
)


def failure(stage, message, error_type="", diagnostics=""):
    # A SIGKILL alone can also mean a manual kill. Only an allocator diagnostic proves OOM.
    lines = [line.strip() for line in diagnostics.splitlines() if OOM.search(line)]
    evidence = lines[-1][:1000] if lines else ""
    oom = bool(OOM.search(message) or OOM.search(error_type) or evidence)
    return {
        "status": "oom" if oom else "error",
        "stage": stage,
        "reason": str(message or error_type)[:1500],
        "evidence": evidence or None,
    }


def ratio(amount, seconds):
    return amount / seconds if seconds and seconds > 0 else None


def occupied(intervals):
    """Measure the union; concurrent requests can spend the same second in the same stage."""
    total = 0.0
    end = float("-inf")
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(stop, end)
    return total


class Sample(Session):
    """Keep timing events in memory while using the normal PCM append and render path."""

    def __init__(self, root, options, key):
        super().__init__(root, options, key)
        self.live_stage = None

    def live_sample(self, origin):
        # A group may have four workers. Read each song on its own time axis.
        with self.lock:
            sample = self.result(origin)
            if self.status not in ("complete", "failed", "paused"):
                sample.pop("generation_seconds", None)
            sample["live_stage"] = self.live_stage
            sample["elapsed"] = perf_counter() - self.started
            return sample

    def emit(self, event, **fields):
        if event == "lm_progress":
            with self.lock:
                stage, tokens, seconds = fields["stage"], fields["tokens"], fields["seconds"]
                previous = self.live_stage
                same = previous and previous["stage"] == stage and tokens >= previous["tokens"]
                delta = seconds - previous["seconds"] if same else 0
                self.live_stage = dict(
                    stage=stage,
                    tokens=tokens,
                    seconds=seconds,
                    start=previous["start"] if same and delta > 0 else perf_counter() - self.started - seconds,
                    tok_s=ratio(tokens - previous["tokens"], delta) if same else None,
                )
            return
        # The live score contains cumulative ABC text; a benchmark needs only its timing.
        if event in {
            "stage_end",
            "dit",
            "decoder",
            "dit_condition",
            "audio",
            "first_pcm",
            "error",
            "warning",
            "status",
            "retry",
        }:
            with self.lock:
                if event == "stage_end" and self.live_stage and self.live_stage["stage"] == fields["stage"]:
                    self.live_stage = None
                self.events.append({"event": event, "elapsed": perf_counter() - self.started, **fields})

    def save(self):
        # Benchmarks always start from the fixed input. No resume checkpoint needs writing.
        pass

    def result(self, origin):
        row = dict(
            id=self.id,
            seed=self.options["seed"],
            target_seconds=self.options["duration"],
            queue_seconds=self.started - origin,
            audio_seconds=self.timeline.committed / SAMPLE_RATE,
            stages={},
            windows=[],
            first_pcm_seconds=None,
            playback_wait_seconds=0.0,
            warnings=[],
            status="ok" if self.status == "complete" else self.status,
        )
        play_until = None
        for event in self.events:
            name = event["event"]
            elapsed = event["elapsed"]
            if name == "stage_end":
                stage = row["stages"].setdefault(event["stage"], dict(tokens=0, seconds=0.0, spans=[]))
                stage["tokens"] += event.get("tokens", 0)
                stage["seconds"] += event["seconds"]
                stage["tok_s"] = ratio(stage["tokens"], stage["seconds"])
                if "started_at" in event:
                    first = event.get("first_output_at")
                    decode_seconds = event["ended_at"] - first if first is not None else None
                    decode_tokens = event.get("tokens", 0) - event["first_output_tokens"]
                    stage["spans"].append(
                        dict(
                            start=event["started_at"] - origin,
                            end=event["ended_at"] - origin,
                            reason=event.get("reason"),
                            first_output_seconds=None if first is None else first - event["started_at"],
                            first_output_tokens=event["first_output_tokens"],
                            decode_tok_s=ratio(decode_tokens, decode_seconds),
                        )
                    )
            elif name in ("dit", "decoder", "dit_condition"):
                row["windows"].append(
                    {
                        k: event[k]
                        for k in (
                            "event",
                            "start",
                            "end",
                            "seconds",
                            "elapsed",
                            "ready_elapsed",
                            "mlx_memory_mib",
                            "nfe",
                        )
                        if k in event
                    }
                )
            elif name == "audio":
                if play_until is not None:
                    row["playback_wait_seconds"] += max(0.0, elapsed - play_until)
                play_until = max(elapsed, play_until or 0.0) + (event["end"] - event["start"]) / SAMPLE_RATE
                row["audio_complete_seconds"] = elapsed
            elif name == "first_pcm":
                row["first_pcm_seconds"] = elapsed
            elif name == "status":
                row["generation_seconds"] = elapsed
            elif name == "error":
                row.update(failure(event.get("stage", "unknown"), event["message"], event.get("error_type", "")))
            elif name == "warning":
                row["warnings"].append(event["message"])
        if row["status"] == "ok" and self.timeline.committed == 0:
            row.update(failure("audio", "Generation completed without playable PCM"))
        return row


def summarize(samples, wall_seconds):
    successful = [s for s in samples if s["status"] == "ok"]
    durations = [s["generation_seconds"] for s in successful]
    first_pcm = [s["first_pcm_seconds"] for s in successful if s["first_pcm_seconds"] is not None]
    audio = sum(s["audio_seconds"] for s in successful)
    rates = {}
    ar_ends = []
    for name in STAGES:
        stages = [s["stages"][name] for s in successful if name in s["stages"]]
        spans = [(span["start"], span["end"]) for stage in stages for span in stage["spans"]]
        tokens = sum(s["tokens"] for s in stages)
        rates[name] = dict(tokens=tokens, active_seconds=occupied(spans), tok_s=ratio(tokens, occupied(spans)))
        if name == "music":
            ar_ends = [end for _, end in spans]
    ar_wall = max(ar_ends, default=None)
    ar_tokens = sum(stage["tokens"] for stage in rates.values())
    return dict(
        succeeded=len(successful),
        attempted=len(samples),
        wall_seconds=wall_seconds,
        audio_seconds=audio,
        realtime=ratio(audio, wall_seconds) if successful else None,
        mean_seconds=mean(durations) if durations else None,
        median_seconds=median(durations) if durations else None,
        slowest_seconds=max(durations, default=None),
        first_pcm_median=median(first_pcm) if first_pcm else None,
        ar_batch_seconds=ar_wall,
        ar_batch_tok_s=ratio(ar_tokens, ar_wall),
        stages=rates,
        dit_seconds=sum(w["seconds"] for s in successful for w in s["windows"] if w["event"] == "dit"),
        decoder_seconds=sum(w["seconds"] for s in successful for w in s["windows"] if w["event"] == "decoder"),
    )


def recommendations(rows):
    eligible = [r for r in rows if r["status"] == "ok"]

    def pick(candidates, metric, reverse=False):
        ranked = [r for r in candidates if r["summary"].get(metric) is not None]
        if ranked:
            best = sorted(ranked, key=lambda r: r["summary"][metric], reverse=reverse)[0]
            return {"row": best["index"], "metric": metric, "value": best["summary"][metric]}
        return None

    single = [r for r in eligible if r["concurrency"] == 1]
    stable = {}
    for row in eligible:
        key = f"{row['backend']} / {row['precision']} / {row['mode']}"
        stable[key] = max(row["concurrency"], stable.get(key, 0))
    return dict(
        single_song=pick(single, "median_seconds"),
        first_audio=pick(single, "first_pcm_median"),
        batch=pick(eligible, "realtime", reverse=True),
        max_ar_concurrency=stable,
    )
