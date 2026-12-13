"""Private measurement process, supervised by the resident model executor."""

import argparse
import json
from pathlib import Path
import sys

from ..backend import add_model_arguments
from ..host.encoding import utf8_streams
from .runner import Benchmark, Cancellation, scratch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--cancel", required=True, type=Path)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--selection", type=json.loads)
    args = parser.parse_args()
    # Song titles and prompts can hold any script; the engine reads this stream as UTF-8.
    utf8_streams()
    protocol, sys.stdout = sys.stdout, sys.stderr

    def send(event, data):
        print(json.dumps(dict(event=event, data=data), allow_nan=False), file=protocol, flush=True)

    with (
        scratch(args.cancel.parent, prefix="measure-") as root,
        Cancellation(args.cancel) as cancel,
    ):
        result = Benchmark(args, cancel, send).run(Path(root))
        send("result", result)


if __name__ == "__main__":
    main()
