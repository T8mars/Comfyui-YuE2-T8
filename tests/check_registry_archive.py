"""Check the actual output of 'comfy node pack' in a Git checkout."""

import subprocess
import sys
import zipfile
from pathlib import Path


def check(archive: Path) -> None:
    # NUL delimiters preserve non-ASCII names even if Git's quotePath is enabled.
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf-8").split("\0")
    required = {
        name for name in tracked
        if not name.startswith(("tests/", ".github/"))
        and (name.endswith((".py", ".bat", ".ps1")) or name.startswith("workflows/"))
    }
    required.update({"pyproject.toml", "LICENSE", "vendor/yue2_vae_rs/NOTICE", "vendor/yue2_vae_rs/LICENSE",
                     "vendor/yue2_vae_rs256/NOTICE", "vendor/yue2_vae_rs256/LICENSE"})
    with zipfile.ZipFile(archive) as package:
        if bad := package.testzip():
            raise SystemExit(f"Corrupt Registry entry: {bad}")
        names = set(package.namelist())
        if missing := sorted(required - names):
            raise SystemExit(f"Missing {len(missing)} Registry files: {missing[:12]}")
        forbidden = sorted(
            name for name in names
            if name.lower().startswith(("models/", "runtime/", "userdata/", "uploads/", "outputs/"))
            or Path(name).name.lower() in {"roadmap.md", "python.exe", "yue2-t8.exe"}
            or name.lower().endswith((".safetensors", ".gguf", ".ckpt", ".onnx", ".pt", ".pth"))
        )
        if forbidden:
            raise SystemExit(f"Unexpected Registry payload: {forbidden[:12]}")
        print(f"Checked {len(names)} Registry entries including {len(required)} required files.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
