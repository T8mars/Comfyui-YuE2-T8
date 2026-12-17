"""Create immutable, song-disjoint snapshots from explicit ACE sessions or ABC pairs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import uuid
import zipfile

import numpy as np

from ..lm import contract

FIRST, LAST = 248077, 280844
STOPS = (248044, 248046)
LIMIT = 24576
MODEL = "ace-music-v1-flash"
TASKS = ("music", "abc", "dit")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def child(folder, identifier, suffix=""):
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("Expected a 32-character ID")
    folder = Path(folder)
    target = folder / (identifier + suffix)
    if target.resolve() != folder.resolve() / target.name:
        raise ValueError("Unexpected training path")
    return target


def json_write(path, value):
    temp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def check_ids(seq, top, label):
    if (
        not isinstance(seq, list)
        or not 0 < len(seq) <= LIMIT
        or any(type(x) is not int or x < 0 or x > top for x in seq)
    ):
        raise ValueError(f"Invalid or missing {label}")
    return seq


def aligned(state, latent):
    if state.get("lm_complete") is not True or state.get("stage") != "music":
        raise ValueError("Requires a completed music generation")
    if state.get("music_id_range") != [FIRST, LAST]:
        raise ValueError("Wrong ACE music vocabulary")
    codes = check_ids(state.get("music_tokens"), LAST - FIRST, "music codes")
    n = len(codes)
    prefix = check_ids(state.get("prefix"), LAST, "prefix")
    ids = check_ids(state.get("ids"), LAST, "music IDs")
    if n > contract.MAX_CODE_NEW_TOKENS or ids[:n] != [FIRST + x for x in codes]:
        raise ValueError("Music IDs do not align with codes")
    if ids[n:] and (len(ids) != n + 1 or ids[n] not in STOPS):
        raise ValueError("Unexpected music stop token")
    if len(prefix) + len(ids) > LIMIT:
        raise ValueError("Training sequence exceeds ACE context")
    if latent.shape != (n, 128) or latent.dtype.kind != "f" or not np.isfinite(latent).all():
        raise ValueError("Invalid or misaligned latent")
    return codes, prefix, ids


def read_session(path, job, task):
    sid = job["id"]
    if job["status"] != "complete" or not re.fullmatch(r"compute-[a-f0-9]{32}\.npz", job.get("checkpoint") or ""):
        raise ValueError("Choose a completed ACE session with a compute archive")
    path = Path(path) / job["checkpoint"]
    if path.is_symlink() or path.stat().st_size > 64 << 20:
        raise ValueError("Unexpected archive")
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > 96 << 20:
            raise ValueError("Archive too large")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        if (
            meta.get("version") != 1
            or meta["id"] != sid
            or meta["committed"] != job["samples"]
            or path.name != f"compute-{meta['attempt']}.npz"
        ):
            raise ValueError("Session and checkpoint do not match")
        state, options = meta["state"] or {}, meta["options"]
        if state.get("lm_complete") is not True:
            raise ValueError("Paused or incomplete checkpoint")
        row = dict(
            id=sid,
            caption=options["caption"],
            lyrics=options.get("lyrics", ""),
            plan=state.get("plan", ""),
            abc=state.get("abc", ""),
            condition=state.get("condition"),
            depth=options.get("loop_depth", 2),
            precision=options.get("flash_precision"),
            source=job.get("source"),
            family=job.get("training_song"),
            code_revision=(job.get("config") or {}).get("code_revision"),
        )
        if task == "abc":
            if options.get("score") or options.get("abc_prefix") or job.get("source"):
                raise ValueError("Given or continued scores are conditions, not ABC targets")
            prefix = check_ids(state.get("abc_prompt_ids"), FIRST - 1, "ABC prefix")
            target = check_ids(state.get("abc_tokens"), STOPS[0] - 1, "ABC target")
            if not row["abc"].strip() or len(prefix) + len(target) > LIMIT:
                raise ValueError("Missing or overlong ABC score")
            row.update(prefix=prefix, target=target)
            return row, None
        latent = z["latent"]
        codes, prefix, ids = aligned(state, latent)
        if not isinstance(row["condition"], dict):
            raise ValueError("Missing DiT text conditions")
        row.update(prefix=prefix, target=ids, codes=codes)
        return row, latent.astype(np.float32)


def abc_pair(item, tok):
    from ..lm.contract import build_chat_prompt, prepare_user_prompt

    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("caption", "plan", "abc")):
        raise ValueError("Each ABC pair requires caption, plan and abc strings")
    if not isinstance(item.get("lyrics", ""), str):
        raise ValueError("Expected a string for lyrics")
    caption, lyrics = item["caption"], item.get("lyrics", "")
    plan, abc = item["plan"].strip(), item["abc"].strip()
    if not plan or not abc or any(marker in (caption + lyrics + plan + abc) for marker in ("<abc>", "</abc>")):
        raise ValueError("Supply a plan and a separate plain ABC score")
    if not plan.startswith("<think>"):
        plan = "<think>\n" + plan + "\n</think>"
    if not plan.endswith("</think>") or abc in caption + lyrics + plan:
        raise ValueError("Invalid plan or target leaked into prefix")
    chat = build_chat_prompt(prepare_user_prompt(caption, lyrics) + "\n\n# Reference\nnone\nuse_abc: true")
    prefix = tok.encode(chat + plan + "\n<abc>\n", add_special_tokens=False)
    target = tok.encode(abc + "\n</abc>", add_special_tokens=False)
    check_ids(prefix, FIRST - 1, "ABC prefix")
    check_ids(target, STOPS[0] - 1, "ABC target")
    if len(prefix) + len(target) > LIMIT:
        raise ValueError("ABC pair exceeds ACE context")
    return dict(
        id=digest(abc.encode())[:32],
        caption=caption,
        lyrics=lyrics,
        plan=plan,
        abc=abc,
        family=item.get("song"),
        depth=2,
        prefix=prefix,
        target=target,
    ), None


def split(rows, fraction, seed):
    """Union linked takes before deduplication, including links via discarded takes."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 0.5:
        raise ValueError("validation fraction must be 0..0.5")
    parent = {}

    def root(k):
        while parent.setdefault(k, k) != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen, kept = set(), []
    for row in rows:
        key = "id:" + row["id"]
        lyrics = "".join(row["lyrics"].casefold().split())
        score = "".join(row["abc"].split())
        content = (
            digest(np.asarray(row["codes"], dtype="<i4").tobytes()) if "codes" in row else digest(score.encode())
        )
        tags = ["content:" + content, "prompt:" + row["caption"].strip().casefold() + "\n" + lyrics]
        if row.get("source"):
            tags.append("id:" + row["source"])
        if row.get("family"):
            tags.append("song:" + str(row["family"]))
        if score:
            tags.append("score:" + score)
        if not contract.is_instrumental_lyric(row["lyrics"]):
            tags.append("lyrics:" + lyrics)
        for tag in tags:
            a, b = sorted([root(key), root(tag)])
            parent[b] = a
        if content not in seen:
            kept.append(row)
            seen.add(content)
    for row in kept:
        row["group"] = digest(root("id:" + row["id"]).encode())[:32]
    groups = sorted({r["group"] for r in kept})
    random.Random(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction))) if fraction else 0
    valid = set(groups[:count])
    for row in kept:
        row["split"] = "validation" if row["group"] in valid else "train"
    return kept


def prepare(home, task, sessions, rights, fraction=0.2, seed=42, pairs=None, models=None, check=lambda: None):
    if task not in TASKS or not isinstance(rights, str) or not rights.strip():
        raise ValueError("Choose a task and record the authorization/source for the selected data")
    if pairs and (task != "abc" or not isinstance(pairs, list)):
        raise ValueError("ABC pairs must be a JSON array for task abc")
    identifier = uuid.uuid4().hex
    folder = child(Path(home) / "datasets", identifier)
    folder.mkdir(parents=True)
    rows = []
    try:
        for directory, job in sessions:
            check()
            row, latent = read_session(directory, job, task)
            if latent is not None:
                path = child(folder, row["id"], ".npy")
                np.save(path, latent, allow_pickle=False)
                row["latent_sha256"] = digest(path.read_bytes())
            rows.append(row)
        if pairs:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(Path(models) / "lm", local_files_only=True, extra_special_tokens={})
            for pair in pairs:
                check()
                rows.append(abc_pair(pair, tok)[0])
        if not rows:
            raise ValueError("Select at least one session or ABC pair")
        kept = split(rows, fraction, seed)
        if len({r["depth"] for r in kept}) != 1 or kept[0]["depth"] not in (1, 2, 3):
            raise ValueError("Select a single valid loop depth")
        summary = dict(
            dataset=identifier,
            model=MODEL,
            task=task,
            depth=kept[0]["depth"],
            seed=seed,
            train=sum(r["split"] == "train" for r in kept),
            validation=sum(r["split"] == "validation" for r in kept),
            duplicates=len(rows) - len(kept),
        )
        for path in folder.glob("*.npy"):
            if path.stem not in {r["id"] for r in kept}:
                path.unlink()
        json_write(folder / "manifest.json", dict(**summary, rights=rights.strip(), rows=kept))
        return summary
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def dataset(home, identifier):
    folder = child(Path(home) / "datasets", identifier)
    data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        data["dataset"] != identifier
        or data["model"] != MODEL
        or data["task"] not in TASKS
        or not data["rights"].strip()
    ):
        raise ValueError("Invalid ACE dataset")
    return folder, data


def latent(folder, row):
    path = child(folder, row["id"], ".npy")
    if digest(path.read_bytes()) != row["latent_sha256"]:
        raise ValueError("The cached latent changed. Prepare the dataset again.")
    return np.load(path, allow_pickle=False)
