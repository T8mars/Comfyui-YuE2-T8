"""Pinned research components. Run this file explicitly to install. No downloads from node execution."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request


TOKENIZER = "HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer/resolve/55b6fe2c7d22bd53b02761a1d8e0c7f101250a30"
NETWORK = "ManyOtherFunctions/Yue2-WannabeTokenizer/resolve/093dc3d008601abc2c3ae51eceebf61329805a40"
SPECTRAL = "romananderson/ACE-Music-V1-Flash-utils/resolve/489cf0671de7b5d0bf0d070ae833e470e87baee7"
COMPONENTS = {
    "flash-audiotok-v1.safetensors": (TOKENIZER, 1698037984, "7b5db1eab8f9ce013c2a2e3c4ca09b15a4a78aad938dd3b0ddd45ee960b8c113"),
    "wannabe_tokenizer/audio.py": (NETWORK, 5723, "de28ba5a1396a304bc6ae4db46bb3ff9be5c239838ddc609b5aefa423cc32731"),
    "wannabe_tokenizer/encoder.py": (NETWORK, 9946, "21267d279d26ce72e408e139755525e570e6ebfc2a9d7032ce0e195829da8799"),
    "wannabe_tokenizer/quantizer.py": (NETWORK, 10143, "fcdbc2d50c7cd599fa722063909dac1292b4e23b56f2f165c99fc51b70d61f01"),
    "ace_spec_encoder_v2.py": (SPECTRAL, 33490, "2c36799289d8f99226a07edbbfd8338d5e01f1ab63f6be5ccb5c519a44dee558"),
    "ace_spec_encoder_v2.safetensors": (SPECTRAL, 168874368, "eb2ae8878c7640df7ac08667d7b7135d11b6a2b1e4a65495709809b3de6605fd"),
}


def valid(path, size, checksum, *, verify=True):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if not verify:
        return True
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest() == checksum


def missing(models, task="dit", verify=True):
    base = Path(models) / "recording_encoder"
    return [name for name, (source, size, checksum) in COMPONENTS.items()
            if (task == "dit" or source != SPECTRAL) and not valid(base / name, size, checksum, verify=verify)]


def install(models):
    base = Path(models).resolve() / "recording_encoder"
    for name in missing(models):
        source, size, checksum = COMPONENTS[name]
        path = base / name
        if path.resolve() != path or path.exists():
            raise ValueError(f"Unexpected path or incorrect existing file. Check manually: {path}")
        print(f"Downloading {name} ({size:,} bytes)", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                tmp = Path(output.name)
                with urllib.request.urlopen(f"https://huggingface.co/{source}/{name}", timeout=90) as response:
                    while block := response.read(1024 * 1024):
                        if output.tell() + len(block) > size:
                            raise ValueError(f"Oversize file {name}")
                        output.write(block)
            if not valid(tmp, size, checksum):
                raise ValueError(f"Wrong SHA-256 for {name}")
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    print(f"Verified research encoder in {base}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optional local recording encoder for noncommercial research")
    parser.add_argument("--models", required=True, type=Path, help="ACE model directory containing lm, dit and decoder")
    parser.add_argument("--personal-research", action="store_true",
                        help="Confirm personal research use under the HoppouAI model card and ACE terms")
    args = parser.parse_args()
    if not args.personal_research or not (args.models / "lm").is_dir():
        parser.error("Read the HoppouAI model terms. Specify the ACE model folder and --personal-research.")
    install(args.models)

