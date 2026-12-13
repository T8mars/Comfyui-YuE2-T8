"""Reduce a DSpark drafter to the tokens the music stage can emit.

    python -m acemusic.backend.pytorch.lm_reduce_drafter DRAFTER WEIGHTS/lm --out DRAFTER-music

Without ``--out`` the result goes to the cache inside the language model's folder, which is
what ``acemusic`` runs before it starts vLLM.

The released drafter carries two copies of the language model's 280,845-row table: its
input embedding and its output head, 1.07 GiB each. vLLM shares both with the target
when they are equal to the target's. This writes a drafter that

* has no input embedding of its own, so vLLM takes the target's;
* keeps only the control and music rows of its output head and of the Markov bias
  (everything from ``<|endoftext|>`` up, 32,801 rows), with the ``d2t`` table vLLM uses
  to map those rows back to token ids.

The reduced drafter proposes control and music tokens only. In the plan and ABC stages
its proposals are rejected, so those stages decode at the speed of plain decoding. It
runs with or without ACEMUSIC_SPLIT_VOCAB; with it, neither model keeps the text rows
on the GPU while music tokens are generated.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def reduce_drafter(source: Path, target: Path, out: Path):
    """Write the vLLM music vocabulary from a matching pair of local checkpoints."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    if out.resolve() in (source.resolve(), target.resolve()):
        raise ValueError("Choose an output directory separate from the source checkpoints")
    tokenizer = AutoTokenizer.from_pretrained(target, extra_special_tokens={}, local_files_only=True)
    limit = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    with safe_open(str(target / "model.safetensors"), framework="pt", device="cpu") as archive:
        table = archive.get_tensor("model.language_model.embed_tokens.weight")
    vocabulary = len(table)
    if not 0 < limit < vocabulary:
        raise ValueError(f"text limit {limit} outside the vocabulary of {vocabulary}")

    output = {}
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as archive:
        if "embed_tokens.weight" not in archive.keys():
            raise ValueError("Expected a full DSpark drafter with its input embedding")
        for name in archive.keys():
            tensor = archive.get_tensor(name)
            if name in ("embed_tokens.weight", "lm_head.weight"):
                # Only a copy of the target's table can be dropped or cut this way.
                if tensor.dtype != table.dtype or not torch.equal(tensor, table):
                    raise ValueError(f"{name} differs from the target's embedding; this drafter cannot be reduced")
                if name == "lm_head.weight":
                    output[name] = tensor[limit:].clone()
            elif name == "markov_head.markov_w2.weight":
                if len(tensor) != vocabulary:
                    raise ValueError(f"{name} has {len(tensor)} rows, expected {vocabulary}")
                output[name] = tensor[limit:].clone()
            else:
                output[name] = tensor
    for name in ("lm_head.weight", "markov_head.markov_w2.weight"):
        if name not in output:
            raise ValueError(f"the drafter has no {name}")
    rows = vocabulary - limit
    # vLLM maps a draft id to its token id as id + d2t[id].
    output["d2t"] = torch.full((rows,), limit, dtype=torch.long)

    out.mkdir(parents=True, exist_ok=True)
    save_file(output, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["draft_vocab_size"] = rows
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    # The target provides the tokenizer. The two files above are the entire inference export.
    return {
        "text_limit": limit,
        "vocabulary": vocabulary,
        "draft_vocab_size": rows,
        "source_bytes": (source / "model.safetensors").stat().st_size,
        "bytes": (out / "model.safetensors").stat().st_size,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, target):
    """Validate both inputs and reuse a completed cache under the setup lock."""
    cache = target / ".acemusic" / "drafter"
    marker = cache / "prepared-v1.json"
    inputs = {}
    for folder, filenames in (
        (source, ("model.safetensors", "config.json")),
        (target, ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")),
    ):
        for name in filenames:
            inputs[f"{folder.name}/{name}"] = digest(folder / name)
    files = ("model.safetensors", "config.json")
    if marker.is_file():
        try:
            prior = json.loads(marker.read_text())
            if prior["inputs"] == inputs and all(
                (cache / name).is_file() and prior["outputs"][name] == digest(cache / name) for name in files
            ):
                print(f"Reusing verified music drafter in {cache}", flush=True)
                return cache
        except (ValueError, KeyError, TypeError):
            pass
    print("Preparing vLLM music drafter from local weights…", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as directory:
        staging = Path(directory)
        reduce_drafter(source, target, staging)
        outputs = {name: digest(staging / name) for name in files}
        (staging / marker.name).write_text(json.dumps({"inputs": inputs, "outputs": outputs}))
        cache.mkdir(exist_ok=True)
        # The record is published last. An interrupted setup is safe to rerun.
        for name in (*files, marker.name):
            (staging / name).replace(cache / name)
    return cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a vLLM drafter for this installed LM")
    parser.add_argument("source", type=Path, help="Full DSpark drafter directory")
    parser.add_argument("target", type=Path, help="Matching language model directory")
    parser.add_argument("--out", type=Path, help="Write the reduced drafter here instead of the cache")
    options = parser.parse_args()
    if options.out:
        print(json.dumps(reduce_drafter(options.source, options.target, options.out), indent=2))
    else:
        prepare(options.source, options.target)
