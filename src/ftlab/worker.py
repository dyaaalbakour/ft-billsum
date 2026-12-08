"""Child-process entry point: train one spec and write its record as JSON.

    python -m ftlab.worker --spec spec.json --data train.jsonl --out record.json \
        --progress progress.jsonl --workdir <dir>

Run by ftlab.runner, never by hand in normal use. Running each spec in its own child
process gives every experiment clean memory and lets the parent stop a step that is
thrashing swap, which nothing inside the process can interrupt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ftlab import train_hf
from ftlab.config import Spec
from ftlab.device import pick_device


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--progress", required=True)
    p.add_argument("--workdir", required=True)
    args = p.parse_args(argv)

    spec = Spec.from_dict(json.loads(Path(args.spec).read_text()))
    rec = train_hf.train(spec, args.data, pick_device(spec.smoke), args.workdir, args.progress)
    Path(args.out).write_text(json.dumps(rec, default=str))


if __name__ == "__main__":
    main()
