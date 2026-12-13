"""Text handling shared by saved prompts, native filters and generation inputs."""

from __future__ import annotations

import re
import unicodedata

SEARCH_FIELDS = ("id", "name", "caption", "lyrics", "language", "family", "style")
SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}


def clean_text(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    return text.lstrip("\ufeff").strip() if name == "score" else text


def retake_prefix(score, value):
    """Validate the displayed ABC cut before opening a worker or allocating a branch."""
    prefix = clean_text(value, "score")
    source = clean_text(score, "score")
    if not prefix:
        raise ValueError("Expected an ABC prefix")
    if not source.startswith(prefix):
        raise ValueError("按小节重做需要原谱开头的连续内容，请从第一行复制到目标小节末尾。")
    if re.search(r"^K:[^\n]*\Z", prefix, re.M) and source.startswith(prefix + "\n"):
        return prefix + "\n"
    if not prefix.endswith(("|", "|]", "|:", "::", ":]")):
        raise ValueError("请将 ABC 前缀截到完整小节线，或保留完整的 K: 调号行。")
    return prefix


def validate_sampling(values):
    """Reject invalid values before an expensive call to wake the executor."""
    if values.get("sampler", "ab3") not in ("ab3", "euler", "euler16", "euler50"):
        raise ValueError("Unknown sampler")

    def check(stage, param, value):
        label = f"sampling.{stage}.{param}"
        if stage not in ("plan", "abc", "music") or param not in SAMPLING_RANGES:
            raise ValueError(f"Unknown {label}")
        if value in (None, ""):
            return
        if type(value) not in (float, int, str):
            raise ValueError(f"{label} must be numeric")
        lo, hi = SAMPLING_RANGES[param]
        try:
            n = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be numeric") from exc
        if not lo <= n <= hi or param in ("top_k", "window") and not n.is_integer():
            raise ValueError(
                f"Invalid {label}, expected {lo} to {hi}" + (" (integer)" if param in ("top_k", "window") else "")
            )

    nested = values.get("sampling")
    if nested is not None:
        if not isinstance(nested, dict):
            raise ValueError("sampling must be an object")
        for stage, controls in nested.items():
            if stage not in ("plan", "abc", "music") or not isinstance(controls, dict):
                raise ValueError(f"Invalid sampling stage {stage}")
            for param, value in controls.items():
                check(stage, param, value)
    for name, value in values.items():
        if isinstance(name, str) and name.startswith("sampling."):
            if name.count(".") != 2:
                raise ValueError(f"Unknown {name}")
            _, stage, field = name.split(".", 2)
            check(stage, field, value)


def validate_score(score):
    if not score:
        return
    header = re.search(r"^K:[^\n]*\n", score, re.M)
    if header:
        body = score[header.end() :]
        # Lyrics, comments and chord labels can all contain a literal bar.
        notes = re.sub(r'^[ \t]*(?:%|[A-Za-z]:)[^\n]*|"[^"\n]*"|%[^\n]*', " ", body, flags=re.M)
        last = notes.rfind("|")
        if last > 0 and re.search("[A-Ga-gzZ]", notes[:last]):
            if re.search(r"^[QML]:\s*(?:0+/\d+|\d+/0+)(?=\s|=|$)", score, re.M):
                raise ValueError("ABC 乐谱中速度、拍号和音长的分子、分母必须大于 0。")
            return
    raise ValueError("The musical score needs a K: header and at least one complete bar")


def folded(value):
    return " ".join(unicodedata.normalize("NFC", value or "").casefold().split())


def matching(options, identifier, language, family, style, keyword):
    query = folded(keyword)
    lang = folded(language).replace("_", "-")
    family, style = folded(family), folded(style)
    chosen = folded(identifier)
    for x in options:
        if chosen not in ("", "random", "*", folded(x["id"])):
            continue
        code = folded(x.get("language")).replace("_", "-")
        if lang and code != lang and not code.startswith(lang + "-"):
            continue
        if family not in folded(x.get("family")) or style not in folded(x.get("style")):
            continue
        if query and not any(query in folded(x.get(k)) for k in SEARCH_FIELDS):
            continue
        yield x


def caption_with_tags(caption, tags):
    caption = clean_text(caption, "caption")
    seen = {folded(t) for t in re.split("[,，]", caption)}
    parts = [caption] if caption else []
    for tag in re.split("[,，]", tags):
        key = folded(tag)
        if key and key not in seen:
            parts.append(tag.strip())
            seen.add(key)
    return ", ".join(parts)


def same_prompt(a, b):
    return all(clean_text(a.get(k, ""), k) == clean_text(b.get(k, ""), k) for k in ("caption", "lyrics")) and all(
        folded(a.get(k)) == folded(b.get(k)) for k in ("family", "style", "language")
    )
