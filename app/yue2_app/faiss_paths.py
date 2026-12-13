"""FAISS FileIOReader uses ANSI Windows paths. Stream through Python for Unicode names."""
from pathlib import Path


def load_index(path, flags=0):
    import faiss
    with Path(path).open("rb") as stream:
        return faiss.read_index(faiss.PyCallbackIOReader(stream.read, 1024*1024), flags)


def enable_worker_paths():
    """Limit the adapter to the one RVC subprocess, including upstream training utilities."""
    import faiss
    original_read, original_write = faiss.read_index, faiss.write_index

    def read(path, *args):
        if isinstance(path, (str, Path)) and not str(path).isascii():
            return load_index(path, *args)
        return original_read(path, *args)

    def write(index, path, *args):
        if isinstance(path, (str, Path)) and not str(path).isascii():
            with Path(path).open("wb") as stream:
                writer=faiss.PyCallbackIOWriter(stream.write, 1024*1024)
                original_write(index, writer, *args)
                # Flush the callback's buffered tail before closing the file.
                del writer
            return
        return original_write(index, path, *args)

    faiss.read_index,faiss.write_index=read,write
