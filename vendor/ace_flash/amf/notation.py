"""ABC export and native preview. Run only in the optional notation environment."""

from __future__ import annotations
import sys
import json
import math
import re
from pathlib import Path

from fractions import Fraction
from music21 import abcFormat, bar, harmony, stream, tempo, tie


# Only split actual inline fields. Chord names, annotations, comments and lyric lines
# can themselves contain letters that look like rests, voices or tempo changes.
FIELD = re.compile(r'"[^"\n]*"|![^!\n]*!|%.*|\[([VQKML]):([^\]]*)\]')
REST = re.compile(r'"[^"\n]*"|![^!\n]*!|%.*|[xXzZ]\d*')


def _parts(lines):
    """Turn alternating V: and [V:...] fragments into simultaneous parts."""
    start = next((i for i, line in enumerate(lines) if line.startswith("K:")), None)
    if start is None:
        return {None: lines}
    header = lines[: start + 1]
    defaults = [v.split(":", 1)[1].strip().split()[0] for v in header if re.match(r"^V:\s*\S", v)]
    header = [line for line in header if not line.startswith("V:")]
    voices = {}
    current = None
    pending = []
    for line in lines[start + 1 :]:
        line = re.sub(r"^([A-Ga-g])(?=:\|)", r"\1 ", line)
        if not re.match(r"^[A-Za-z]:", line):
            line = FIELD.sub(lambda m: "\n" + m[1] + ":" + m[2] + "\n" if m[1] else m[0], line)
        for fragment in line.splitlines():
            fragment = fragment.strip()
            if not fragment:
                continue
            voice = re.match(r"^V:\s*(\S+)", fragment)
            if voice:
                current = voice[1]
                continue
            if current is None:
                if fragment.startswith("%") or re.match("^[A-Za-z]:", fragment):
                    pending.append(fragment)
                    continue
                current = defaults[0] if defaults else "1"
            voices.setdefault(current, []).append(fragment)
    return {name: header + pending + body for name, body in voices.items()}


def _rests(lines):
    """Encode measure rests in units of L: for music21, preserving hidden rests."""
    meter = Fraction(1)
    unit = None
    hidden = []
    output = []

    def replace(match):
        value = match[0]
        if value[0] not in "ZXzx":
            return value
        if value[0].islower():
            hidden.append(value[0] == "x")
            return "z" + value[1:]
        count = int(value[1:] or "1")
        if not 1 <= count <= 40000 - len(hidden):
            raise ValueError("Invalid number of rest measures")
        length = meter / (unit or Fraction(1, 16 if meter < Fraction(3, 4) else 8))
        hidden.extend([value[0] == "X"] * count)
        return "|".join(["z" + str(length)] * count)

    for line in lines:
        if re.match("^[A-Za-z]:", line):
            field = line[2:].split("%", 1)[0].strip()
            if line.startswith("M:"):
                meter = Fraction(field) if re.fullmatch(r"\d+/\d+", field) else Fraction(1)
            elif line.startswith("L:") and re.fullmatch(r"\d+/\d+", field):
                unit = Fraction(field)
        else:
            line = REST.sub(replace, line)
        output.append(line)
    return "\n".join(output) + "\n", hidden


class _PartHandler(abcFormat.ABCHandler):
    def definesMeasures(self):
        # The default requires two ordinary barlines, dropping short repeat sections.
        return super().definesMeasures() or any(
            isinstance(t, abcFormat.ABCBar) and ":" in t.src for t in self.tokens
        )


def _parse_part(lines):
    text, hidden = _rests(lines)
    handler = _PartHandler(abcVersion=(2, 1, 0))
    handler.parseHeaderForVersionInformation(text[:100])
    handler.process(text)
    song = abcFormat.translate.abcToStreamScore(handler)
    part = song.parts[0]
    notes = [n for n in part.recurse().notesAndRests if not isinstance(n, harmony.ChordSymbol)]
    if not notes:
        raise ValueError("No playable bars")
    for rest, invisible in zip((n for n in notes if n.isRest), hidden):
        rest.style.hideObjectOnPrint = invisible

    # ABC translation drops some metadata between measures and ties on whole chords.
    # Retain the parser's tokens to restore these at the corresponding notes.
    index = 0
    for token in handler.tokens:
        if isinstance(token, abcFormat.ABCNote):
            if isinstance(token, abcFormat.ABCChord) and not token.subTokens:
                continue
            if index < len(notes) and notes[index].isChord and token.tie:
                notes[index].tie = tie.Tie(token.tie)
            index += 1
        elif isinstance(token, abcFormat.ABCMetadata) and 0 < index < len(notes):
            if token.isTempo():
                change = token.getMetronomeMarkObject()
            elif token.isKey():
                change = token.getKeySignatureObject()
            elif token.isMeter():
                change = token.getTimeSignatureObject()
            else:
                continue
            if change is not None:
                target = notes[index]
                site = target.activeSite
                if not any(m.offset == target.offset for m in site.getElementsByClass(type(change))):
                    site.insert(target.offset, change)
    if not part.hasMeasures():
        repeats = [t.src for t in handler.tokens if isinstance(t, abcFormat.ABCBar) and ":" in t.src]
        if repeats:
            part.makeMeasures(inPlace=True)
            measures = list(part.getElementsByClass(stream.Measure))
            if "|:" in repeats:
                measures[0].leftBarline = bar.Repeat(direction="start")
            if ":|" in repeats:
                measures[-1].rightBarline = bar.Repeat(direction="end")
    return song


def parse(text):
    lines = [line.strip() for line in text.strip().lstrip("\ufeff").splitlines() if line.strip()]
    references = sum(line.startswith("X:") for line in lines)
    if references > 1:
        raise ValueError("一次只能预览或导出一首曲子，请只保留一段 X: 乐谱。")
    if not references:
        lines.insert(0, "X:1")
    voices = _parts(lines)
    if not voices:
        raise ValueError("No playable bars")
    songs = [_parse_part(body) for body in voices.values()]
    if len(songs) == 1:
        return songs[0]
    score = stream.Score()
    score.metadata = songs[0].metadata
    for name, song in zip(voices, songs):
        track = song.parts[0]
        track.partName = name
        score.insert(0, track)
    return score


def _performance(song):
    # Expand repeats and merge ties only in the guide. A tempo change on any
    # staff applies to all voices, including notes sustained across that change.
    parts = []
    tempos = {}
    for part in list(song.parts) or [song]:
        played = part.expandRepeats() if part.recurse().getElementsByClass(bar.Repeat) else part
        track = played.flatten().stripTies()
        parts.append(track)
        for mark in track.getElementsByClass(tempo.MetronomeMark):
            bpm = mark.getQuarterBPM()
            if bpm is None or not math.isfinite(bpm) or bpm <= 0:
                raise ValueError("ABC 速度必须为正数。")
            if mark.offset in tempos and tempos[mark.offset] != bpm:
                raise ValueError("同一位置的不同声部标有冲突的速度。")
            tempos[mark.offset] = bpm
    if len(parts) > 1:
        for track in parts:
            present = {mark.offset for mark in track.getElementsByClass(tempo.MetronomeMark)}
            for offset, bpm in tempos.items():
                if offset not in present and offset < track.highestTime:
                    track.insert(offset, tempo.MetronomeMark(number=bpm))
    return parts


def render(song, fmt, folder, page):
    events = []
    duration = 0.0
    for index, part in enumerate(_performance(song)):
        for item in part.secondsMap:
            n = item["element"]
            if getattr(n, "isRest", False):
                duration = max(duration, float(item["offsetSeconds"] + item["durationSeconds"]))
                continue
            if not (getattr(n, "isNote", False) or getattr(n, "isChord", False)) or isinstance(
                n, harmony.ChordSymbol
            ):
                continue
            start, length = float(item["offsetSeconds"]), float(item["durationSeconds"])
            if length <= 0:
                continue
            duration = max(duration, start + length)
            for pitch in n.pitches:
                events.append([start, length, pitch.midi, index])
                if len(events) > 40000:
                    raise ValueError("Too many notes to preview")
    if not math.isfinite(duration) or not 1 <= round(duration * 48000) <= 600 * 48000:
        raise ValueError("Preview needs a positive duration of at most 600 seconds")
    duration = round(duration * 48000) / 48000
    if fmt == "staff":
        import verovio, resvg_py
        from music21.musicxml.m21ToXml import GeneralObjectExporter

        xml = GeneralObjectExporter(song).parse().decode()
        # T8 desktop: Verovio's Windows loader still opens font assets via
        # narrow paths. Use an ASCII relative resource path in this one-shot
        # renderer. Keep the target absolute before changing its private cwd.
        if sys.platform == "win32" and not verovio.__file__.isascii():
            import os
            folder = folder.resolve()
            os.chdir(Path(verovio.__file__).resolve().parent)
            verovio.setDefaultResourcePath("data")
        tk = verovio.toolkit()
        tk.setOptions(
            {
                "pageWidth": 1960,
                "pageHeight": 2010,
                "scale": 68,
                "adjustPageHeight": True,
                "header": "none",
                "footer": "none",
                "breaks": "auto",
            }
        )
        if not tk.loadData(xml):
            raise ValueError("Could not engrave ABC")
        count = tk.getPageCount()
        if not 1 <= page <= count:
            raise ValueError(f"Choose page 1-{count}（总页数 {count}，当前请求第 {page} 页）")
        svg = tk.renderToSVG(page)
        # The private SMuFL tempo glyph needs a font that a headless SVG backend
        # may not have. Keep the tempo readable even without Leipzig installed.
        svg = re.sub(
            r'<tspan font-family="Leipzig" font-size="[^"]+">\ueca5</tspan>',
            '<tspan font-family="Arial" font-size="315px">BPM</tspan>',
            svg,
        )
        (folder / "sheet.png").write_bytes(resvg_py.svg_to_bytes(svg_string=svg, background="white"))
    else:
        count = max(1, math.ceil(duration / 30))
        if not 1 <= page <= count:
            raise ValueError(f"Choose page 1-{count}（总页数 {count}，当前请求第 {page} 页）")
    (folder / "guide.json").write_text(
        json.dumps(dict(events=events, pages=count, duration=duration, beats=float(song.highestTime),
                        measures=max((len(p.getElementsByClass(stream.Measure)) for p in song.parts), default=0)), allow_nan=False), "utf-8"
    )


if __name__ == "__main__":
    file, fmt, target = sys.argv[1:4]
    song = parse(Path(file).read_text("utf-8"))
    if fmt in ("staff", "piano roll"):
        render(song, fmt, Path(target), int(sys.argv[4]))
    else:
        # T8 desktop: some pickup measures reuse a score header object.
        # Give each placement a unique instance before music21 builds the
        # MIDI conductor track, preserving the original beat offsets.
        if fmt == "midi":
            from copy import deepcopy
            seen = set()
            for site in list(song.recurse(streamsOnly=True, includeSelf=True)):
                for event in list(site.getElementsByClass(["TimeSignature", "KeySignature", "MetronomeMark"])):
                    if id(event) in seen:
                        site.replace(event, deepcopy(event))
                    seen.add(id(event))
        song.write(fmt, fp=target)
