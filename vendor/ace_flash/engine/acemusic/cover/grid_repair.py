"""ComfyUI addition. Reuse SheetSage2 exports when sub-grid tails prevent ABC serialization."""

from pathlib import Path
import sys


def rebuild(model_root, folder):
    import pretty_midi

    sys.path.insert(0, str(Path(model_root).resolve()))
    from SheetSage2 import notation_sheetsage2 as notation

    beats = notation.read_beats(folder / "beat.lab")
    measures, _ = notation.infer_measures(beats, meter_conflict="infer")
    grid = notation._build_grid(beats, measures)[0]

    def keep(start, end):
        return notation._quantize_time(end, grid) > notation._quantize_time(start, grid)

    melody = pretty_midi.PrettyMIDI(str(folder / "melody.mid"))
    removed = 0
    for part in melody.instruments:
        dropped = [note for note in part.notes if not keep(note.start, note.end)]
        removed += len(dropped)
        part.notes[:] = [note for note in part.notes if note not in dropped]
    if not any(track.notes for track in melody.instruments):
        raise ValueError("No melody remains on the decoded grid")

    def intervals(rows):
        nonlocal removed
        selected = [r for r in rows if keep(r[0], r[1])]
        removed += len(rows) - len(selected)
        return selected

    chords = intervals(notation.read_chords(folder / "chord.lab"))
    keys = intervals(notation.read_keys(folder / "key.lab"))
    structures = notation.read_structures(folder / "structure.lab")
    if not removed:
        raise ValueError("No sub-grid events detected")
    abc, score = notation.generate_abc_from_data(melody, beats, chords, keys, structures)
    notation.validate_serialized_abc(abc, score)
    return abc, removed
