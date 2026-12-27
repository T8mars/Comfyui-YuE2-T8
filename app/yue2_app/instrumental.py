"""Route a new instrumental plan's lead into YuE2's single instrumental voice."""
from __future__ import annotations

import re

from .assistant_rules.yue2_abc import DURATIONS, TOKEN, parse_abc

_RESTS = sorted(DURATIONS, reverse=True)
_SUNG_SECTION = re.compile(r"% (?:verse|chorus|pre[- ]?chorus|bridge)(?: \d+)?", re.I)


def requested(value) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() in {"on", "true", "1"})


def _bars(line: str):
    """Expand the native Z2–Z4 rest shorthand before pairing the two voices."""
    for bar in line[:-1].split("|"):
        found = re.fullmatch(r"Z([2-4])?", bar.strip())
        if found:
            yield from ["Z"] * int(found[1] or 1)
        else:
            yield bar


def _rests(units: int) -> str:
    parts = []
    for length in _RESTS:
        count, units = divmod(units, length)
        if count:
            parts.append(f"z{length}" * count)
    return "".join(parts)


def _chords_and_rests(bar: str) -> str:
    """Leave chord symbols and inline keys at their original offsets."""
    out = []
    units = 0
    for token in TOKEN.finditer(bar):
        if token["note"]:
            units += int(token["duration"] or 1)
        else:
            out.extend((_rests(units), token[0]))
            units = 0
    return "".join(out) + _rests(units)


def instrumental_abc(text: str) -> str:
    source = parse_abc(text)
    lead = source.voices["Vocal"]
    if not lead.notes:
        return text

    lines = text.splitlines()
    # The native parser guarantees pairs of Vocal/Ins lines on a shared bar grid.
    indices = iter(source.music_lines)
    for vocal_line in indices:
        ins_line = next(indices)
        vocal, instruments = [], []
        for a, b in zip(_bars(lines[vocal_line]), _bars(lines[ins_line]), strict=True):
            if any(m["note"] not in (None, "z") for m in TOKEN.finditer(a)):
                # Ins is monophonic. Prefer the lead in occupied bars, keep fills elsewhere.
                a, b = _chords_and_rests(a), TOKEN.sub(lambda m: "" if m["chord"] else m[0], a)
            vocal.append(a)
            instruments.append(b)
        lines[vocal_line] = "|".join(vocal) + "|"
        lines[ins_line] = "|".join(instruments) + "|"
    result = "\n".join("% interlude" if _SUNG_SECTION.fullmatch(line) else line for line in lines) + "\n"

    # Reparse to catch damaged ties, accidentals or meter changes at a handoff.
    checked = parse_abc(result)
    silent = checked.voices["Vocal"]
    notes = {tuple(note) for note in checked.voices["Ins"].notes}
    if (silent.notes or silent.chords != lead.chords or silent.keys != lead.keys or silent.bars != lead.bars
            or any(tuple(note) not in notes for note in lead.notes)):
        raise ValueError("Instrumental routing changed the melody, harmony or beat grid")
    return result


def prepare_plan(pipe, plan, request: dict) -> None:
    """Only touch a freshly generated score. Supplied ABC and restored plans stay exact."""
    if (not requested(request.get("instrumental")) or request.get("abc") or not plan.abc
            or plan.request.abc is not None or plan.truncated):
        return
    try:
        score = instrumental_abc(plan.abc)
    except ValueError:
        # Generated ABC may fall outside the supported grammar. Never rewrite it partially.
        plan.timing["instrumental_routing"] = "unsupported_score"
        return
    if score == plan.abc:
        return
    from yue2.protocol import token_prefixes
    ids = pipe.tokenizer.encode(score)
    prefix = token_prefixes(plan.request, pipe.tokenizer, ids)
    plan.abc, plan.abc_ids, plan.prefix = score, ids, prefix
    plan.timing["instrumental_routing"] = "lead_to_instruments"
