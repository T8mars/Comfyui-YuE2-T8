"""Child processes of the C++ backend and the tokenizer the language-model program provides."""

from pathlib import Path
import atexit
import glob
import os
import site
import subprocess

from ...process import NO_WINDOW
from ...settings import DATA

REPOSITORY = Path(__file__).parents[3]
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
LM_PROGRAM = "acemusic-lm" + EXE_SUFFIX
AUDIO_PROGRAM = "acemusic-audio" + EXE_SUFFIX


def program_directory(program=None):
    """Keep both workers on the same build, including when several builds are installed."""
    override = os.environ.get("ACEMUSIC_CPP_DIR")
    installed = DATA / "cpp"
    candidates = [Path(override).expanduser()] if override else [REPOSITORY / "src/cpp/build", installed]
    for folder in candidates:
        if all((folder / name).is_file() for name in (LM_PROGRAM, AUDIO_PROGRAM)):
            return folder.resolve()
    # Mixed-backend source builds can contain just the selected worker.
    for folder in candidates:
        if program and (folder / program).is_file():
            return folder.resolve()
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"C++ backend programs missing in {checked}. Extract the matching acemusic-cpp package "
        f"into {installed} or set ACEMUSIC_CPP_DIR to its extracted directory."
    )


def library_path():
    """The environment for a program: ``PATH`` with the ROCm runtime the pip packages hold.

    A ROCm SDK installed with pip keeps its DLLs inside the Python environment, where a
    program started from here would not look for them on Windows. Elsewhere, or without those
    packages, the program's own environment is enough.
    """
    if os.name != "nt":
        return None
    directories = [
        directory
        for root in site.getsitepackages()
        if Path(root).is_dir()
        for directory in glob.glob(os.path.join(root, "_rocm_sdk_*", "bin"))
    ]
    if not directories:
        return None
    environment = dict(os.environ)
    environment["PATH"] = os.pathsep.join([*directories, environment.get("PATH", "")])
    return environment


class Program:
    """A resident program answering line commands; its diagnostics go to this worker's stderr."""

    def __init__(self, command, *, cwd=None):
        executable = program_directory(command[0]) / command[0]
        self.process = subprocess.Popen(
            [str(executable), *(str(word) for word in command[1:])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=cwd,
            env=library_path(),
            creationflags=NO_WINDOW,
        )
        # Windows keeps a file open while any process holds it. The program inherits this
        # worker's stderr, which is the session's log file, so it has to exit with the worker:
        # otherwise the log cannot be deleted or rotated afterwards.
        atexit.register(self.close)
        self.ready = self.line().split()
        if not self.ready or self.ready[0] != "ready":
            raise RuntimeError(f"{command[0]} did not start")

    def send(self, text):
        self.process.stdin.write(text if isinstance(text, bytes) else text.encode())
        self.process.stdin.flush()

    def line(self):
        return self.process.stdout.readline().decode().rstrip("\n")

    def ask(self, text):
        """Send one command line and return the words of its ``ok`` answer."""
        self.send(text + "\n")
        answer = self.line().split()
        if not answer or answer[0] != "ok":
            raise RuntimeError(f"The C++ program failed on: {text.split()[0]}")
        return answer[1:]

    def close(self):
        """Stop the program and wait for it: its memory goes back to the device."""
        if self.process.poll() is not None:
            return
        try:
            # End of input is the program's own exit condition.
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class Tokenizer:
    """The language model's tokenizer, served by ``acemusic-lm``.

    It has the methods the stage protocol and ``contract`` call on a Transformers tokenizer.
    The DiT's text tokenizer assigns the same ids to text, so it serves both models.
    """

    def __init__(self, program):
        self.program = program
        self.eos_token_id = self.convert_tokens_to_ids("<|endoftext|>")

    def encode(self, text, add_special_tokens=False):
        data = text.encode()
        self.program.send(f"tokenize {len(data)}\n".encode() + data + b"\n")
        return [int(word) for word in self.program.line().split()[2:]]

    def decode(self, ids, skip_special_tokens=False):
        if not ids:
            return ""
        self.program.send(f"detokenize {len(ids)} {' '.join(map(str, ids))}\n")
        size = int(self.program.line().split()[1])
        text = self.program.process.stdout.read(size + 1)[:size]
        return text.decode(errors="replace")

    def convert_tokens_to_ids(self, token):
        ids = self.encode(token)
        return ids[0] if len(ids) == 1 else None
