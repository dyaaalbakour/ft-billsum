"""ftlab-download: fetch every model this machine's matrix needs, the BERTScore models
and BillSum, before a run.

Downloads then happen once, outside the timed run, and a network hiccup cannot fail a
spec halfway through `make run`. Only weights, configs and tokenizer files are fetched.
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from ftlab import config as C
from ftlab.device import machine_info

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt", "vocab.json"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="")
    args = p.parse_args(argv)
    load_dotenv()  # HF_TOKEN, if set, is read from the environment by huggingface_hub; never printed

    from huggingface_hub import snapshot_download

    m = C.load_matrix()
    tier = C.machine_tier(machine_info()["total_ram_gb"])
    specs = C.expand(m, C.select_rows(m, tier, args.only), only=args.only)
    smoke_model = m.smoke["model"]
    from ftlab.evaluate import BERTSCORE_MODEL, SMOKE_BERTSCORE_MODEL

    repos = sorted({s.model for s in specs} | {s.tokenizer for s in specs} | {smoke_model}
                   | {BERTSCORE_MODEL, SMOKE_BERTSCORE_MODEL})
    for repo in repos:
        print(f"[download] {repo}", flush=True)
        snapshot_download(repo, allow_patterns=PATTERNS)

    from ftlab.data import load_billsum

    for split in ("train", "test", "ca_test"):
        print(f"[download] BillSum {split}: {len(load_billsum(split))} rows", flush=True)
    print("[download] done")


if __name__ == "__main__":
    main()
