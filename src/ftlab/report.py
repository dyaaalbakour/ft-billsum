"""Results -> results/results.jsonl and results/summary.md.

`ftlab-report` re-renders summary.md from an existing results.jsonl, so the report
can change without re-running any experiment.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


def _gb(x) -> str:
    return "" if x is None else f"{x:.2f}"


def _params(n) -> str:
    if n is None:
        return ""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}K"


def _num(x, fmt: str) -> str:
    return "" if x is None else format(x, fmt)


def _short_model(r: dict) -> str:
    m = r.get("target_model") or r.get("model", "")
    return m.split("/")[-1]


def _est(key: str):
    return lambda r: _gb((r.get("estimate") or {}).get(key))


def _rss(r: dict):
    return _gb(r.get("peak_rss_child_gb") or r.get("peak_rss_gb"))


COLUMNS = [
    ("spec", lambda r: r["spec"]),
    ("method", lambda r: r["method"]),
    ("model", _short_model),
    ("seq", lambda r: str(r["seq_len"])),
    ("grad ckpt", lambda r: "yes" if r.get("grad_ckpt") else "no"),
    ("status", lambda r: r["status"]),
    ("trainable", lambda r: _params(r.get("trainable_params") or (r.get("estimate") or {}).get("trainable"))),
    ("est. GB", _est("total")),
    ("est. logits GB", _est("logits_fp32")),
    ("peak MPS driver GB", lambda r: _gb(r.get("peak_driver_gb"))),
    ("peak MPS alloc GB", lambda r: _gb(r.get("peak_alloc_gb"))),
    ("peak RSS GB", _rss),
    ("step s", lambda r: _num(r.get("median_step_s"), ".2f")),
    ("tok/s", lambda r: _num(r.get("tokens_per_s"), ".0f")),
    ("loss first -> last", lambda r: "" if r.get("final_loss") is None
     else f"{_num(r.get('first_loss'), '.2f')} -> {r['final_loss']:.2f}"),
]


METHOD_NAMES = {"full": "Full FT", "lora": "LoRA", "qlora": "QLoRA"}


def _setup(r: dict) -> str:
    return METHOD_NAMES.get(r["method"], r["method"]) + (" + GC" if r.get("grad_ckpt") else "")


def _size(r: dict) -> str:
    m = re.search(r"(\d+(?:\.\d+)?B)", _short_model(r))
    return m.group(1) if m else _short_model(r)


def _peak_vs_estimate(r: dict) -> str:
    peak, est = r.get("peak_driver_gb"), (r.get("estimate") or {}).get("total")
    return f"{'–' if peak is None else f'{peak:.1f}'}" + ("" if est is None else f" ({est:.1f})")


# The table to present: one readable setup per row, measured peak next to the estimate, and
# speed only for runs that finished. Every column is in COLUMNS, under "All measurements".
COMPACT_COLUMNS = [
    ("Setup", _setup),
    ("Model", _size),
    ("Tokens", lambda r: str(r["seq_len"])),
    ("Status", lambda r: r["status"]),
    ("Trainable", lambda r: _params(r.get("trainable_params") or (r.get("estimate") or {}).get("trainable"))),
    ("Peak GB (estimate)", _peak_vs_estimate),
    ("tok/s", lambda r: _num(r.get("tokens_per_s"), ".0f") if r["status"] == "ok" else "–"),
]
COMPACT_NOTE = ("GC = gradient checkpointing. Peak GB is the most GPU memory the Metal driver held (GiB), with "
                "the back-of-the-envelope estimate in brackets; for swapped and OOM runs it is the peak when the "
                "run stopped, and no speed is given.")


def _markdown(columns: list, rows: list[dict]) -> str:
    head = "| " + " | ".join(c for c, _ in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(f(r) for _, f in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def render_compact_table(rows: list[dict]) -> str:
    return _markdown(COMPACT_COLUMNS, rows)


def render_table(rows: list[dict]) -> str:
    return _markdown(COLUMNS, rows)


def render_notes(rows: list[dict]) -> str:
    notes = [f"- **{r['spec']}** ({r['status']}): {r['reason']}" for r in rows if r.get("reason")]
    notes += [f"- **{r['spec']}** (warning): {r['warning']}" for r in rows if r.get("warning")]
    return "\n".join(notes)


def render_machine(machine: dict) -> str:
    v = machine.get("versions", {})
    gpu = machine.get("gpu_limit_gb")
    return (
        f"- **Machine:** {machine.get('chip')} ({machine.get('model')}), "
        f"{machine.get('total_ram_gb', 0):.0f} GB RAM, Metal GPU limit "
        f"{'n/a' if gpu is None else f'{gpu:.1f} GB'}, macOS {machine.get('macos')}\n"
        f"- **Libraries:** " + ", ".join(f"{k} {val}" for k, val in v.items())
    )


def render_summary(rows: list[dict], machine: dict, data_counts: dict | None = None, title: str = "Results") -> str:
    parts = [f"# {title}", "", render_machine(machine), "", render_compact_table(rows), "", COMPACT_NOTE, "",
             "## All measurements", ""]
    if data_counts:
        parts.append("**Training data kept after length filtering:** " + ", ".join(
            f"{L} tokens: {c['kept']} of {c['scanned']} ({c['kept_pct']:.0f}%)" for L, c in sorted(data_counts.items(), key=lambda kv: int(kv[0]))
        ))
        parts.append("")
    parts += [render_table(rows), ""]
    notes = render_notes(rows)
    if notes:
        parts += ["**Notes**", "", notes, ""]
    return "\n".join(parts)


def write_outputs(rows: list[dict], out_dir: Path, machine: dict, data_counts: dict | None = None, title: str = "Results") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "results.jsonl"
    with jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    meta = out_dir / "run_meta.json"
    meta.write_text(json.dumps({"machine": machine, "data_counts": data_counts}, indent=2, default=str))
    summary = out_dir / "summary.md"
    summary.write_text(render_summary(rows, machine, data_counts, title))
    return {"results": str(jsonl), "summary": str(summary)}


README = REPO / "README.md"
README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


def update_readme(rows: list[dict], readme: Path = README) -> None:
    """Replace the results table between the README's markers."""
    text = readme.read_text()
    if README_START not in text or README_END not in text:
        return
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    body = (f"{render_compact_table(rows)}\n\n{COMPACT_NOTE} Every measured column, the machine and the notes: "
            "[results/summary.md](results/summary.md).")
    readme.write_text(f"{head}{README_START}\n{body}\n{README_END}{tail}")


def main(argv: list[str] | None = None) -> None:
    """ftlab-report: re-render summary.md from results.jsonl."""
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--dir", default=str(RESULTS), help="folder holding results.jsonl")
    args = p.parse_args(argv)
    d = Path(args.dir)
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines() if line.strip()]
    meta_path = d / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"machine": rows[0].get("machine", {})}
    (d / "summary.md").write_text(render_summary(rows, meta["machine"], meta.get("data_counts")))
    if d.resolve() == RESULTS.resolve():
        update_readme(rows)
    print((d / "summary.md").read_text())


if __name__ == "__main__":
    main()
