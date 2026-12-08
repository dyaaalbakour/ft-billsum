"""Experiment matrix: the row and spec dataclasses, YAML loading and tier selection.

A *row* is one line of configs/experiments.yaml. A *spec* is one row at one sequence
length, the unit the flow runs: `lora_05b` with seq_lens [2048, 4096] becomes the
specs `lora_05b@2048` and `lora_05b@4096`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiments.yaml"
TIERS = (8, 16, 32)
METHODS = {"full", "lora", "qlora"}
OPTIMIZERS = {"adamw", "adafactor"}


@dataclass(frozen=True)
class LoraParams:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: tuple[str, ...] = ("q_proj", "v_proj")


@dataclass(frozen=True)
class QloraParams:
    quant_type: str = "nf4"
    double_quant: bool = True


@dataclass(frozen=True)
class Experiment:
    """One row of the matrix."""

    name: str
    model: str
    method: str
    grad_ckpt: bool
    optimizer: str
    seq_lens: tuple[int, ...]
    tier: int
    expectation: str = ""
    family: str = "qwen2.5"

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"{self.name}: method {self.method!r} not in {sorted(METHODS)}")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"{self.name}: optimizer {self.optimizer!r} not in {sorted(OPTIMIZERS)}")
        if self.tier not in TIERS:
            raise ValueError(f"{self.name}: tier {self.tier} not in {TIERS}")


@dataclass(frozen=True)
class Spec:
    """One experiment at one sequence length: what a single foreach task runs."""

    name: str                 # e.g. "lora_05b@2048"
    row: str                  # e.g. "lora_05b"
    model: str
    method: str
    grad_ckpt: bool
    optimizer: str
    seq_len: int
    tier: int
    family: str
    tokenizer: str
    max_steps: int
    lr: float
    grad_accum: int = 1
    lora: LoraParams = field(default_factory=LoraParams)
    qlora: QloraParams = field(default_factory=QloraParams)
    expectation: str = ""
    smoke: bool = False
    # In smoke mode the model is swapped for a tiny one; keep the real one for the report.
    target_model: str = ""
    # Fine-tuning (Phase 3). The defaults are what the memory matrix measures: constant
    # learning rate, nothing saved.
    lr_scheduler: str = "constant"
    warmup_steps: int = 0
    save_adapter: bool = False    # LoRA / QLoRA only: write the adapter under the run folder

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lora"]["targets"] = list(self.lora.targets)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Spec":
        d = dict(d)
        lora = dict(d.pop("lora"))
        lora["targets"] = tuple(lora["targets"])
        qlora = d.pop("qlora", None) or {}
        return cls(**d, lora=LoraParams(**lora), qlora=QloraParams(**qlora))


@dataclass(frozen=True)
class Matrix:
    experiments: tuple[Experiment, ...]
    defaults: dict
    families: dict
    qlora: dict
    smoke: dict


def load_matrix(path: str | Path = DEFAULT_CONFIG) -> Matrix:
    raw = yaml.safe_load(Path(path).read_text())
    rows = []
    for r in raw["experiments"]:
        r = dict(r)
        r["seq_lens"] = tuple(int(s) for s in r["seq_lens"])
        rows.append(Experiment(**r))
    names = [r.name for r in rows]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"duplicate experiment names: {sorted(dupes)}")
    return Matrix(
        experiments=tuple(rows),
        defaults=raw.get("defaults", {}),
        families=raw.get("families", {}),
        qlora=raw.get("qlora", {}),
        smoke=raw.get("smoke", {}),
    )


def machine_tier(total_ram_gb: float) -> int:
    """The largest tier at or below this machine's RAM (a 32 GB Mac reports ~32.0)."""
    fitting = [t for t in TIERS if t <= total_ram_gb + 0.5]
    if not fitting:
        raise ValueError(f"{total_ram_gb:.1f} GB is below the smallest tier ({TIERS[0]} GB)")
    return max(fitting)


def _wanted(only: str) -> set[str]:
    """`only` is a comma-separated list of row names (lora_05b) or spec names (lora_05b@4096)."""
    return {n.strip() for n in only.split(",") if n.strip()}


def select_rows(matrix: Matrix, tier: int, only: str = "") -> list[Experiment]:
    """Rows at or below `tier`, optionally filtered by `only`."""
    rows = [r for r in matrix.experiments if r.tier <= tier]
    wanted = _wanted(only)
    if wanted:
        known = {r.name for r in matrix.experiments} | {
            f"{r.name}@{L}" for r in matrix.experiments for L in r.seq_lens
        }
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"--only names not in the matrix: {unknown}")
        rows = [r for r in rows if r.name in wanted or any(w.split("@")[0] == r.name for w in wanted)]
    return rows


def expand(
    matrix: Matrix,
    rows: list[Experiment],
    *,
    only: str = "",
    smoke: bool = False,
    max_steps: int | None = None,
    grad_accum: int = 1,
) -> list[Spec]:
    """One spec per row and sequence length. `smoke` swaps in the tiny model and 3 steps."""
    d = matrix.defaults
    lora_cfg = d.get("lora", {})
    lora = LoraParams(**{**lora_cfg, "targets": tuple(lora_cfg.get("targets", LoraParams.targets))})
    qlora = QloraParams(**matrix.qlora)
    wanted = _wanted(only)
    specs = []
    for r in rows:
        for L in r.seq_lens:
            name = f"{r.name}@{L}"
            if wanted and name not in wanted and r.name not in wanted:
                continue
            spec = Spec(
                name=name,
                row=r.name,
                model=r.model,
                method=r.method,
                grad_ckpt=r.grad_ckpt,
                optimizer=r.optimizer,
                seq_len=L,
                tier=r.tier,
                family=r.family,
                tokenizer=matrix.families[r.family]["tokenizer"],
                max_steps=max_steps or d.get("max_steps", 30),
                lr=d["lr_full"] if r.method == "full" else d["lr_lora"],
                grad_accum=grad_accum,
                lora=lora,
                qlora=qlora,
                expectation=r.expectation,
                target_model=r.model,
            )
            if smoke:
                s = matrix.smoke
                spec = replace(
                    spec,
                    model=s["model"],
                    tokenizer=s["model"],  # same Qwen2.5 vocabulary and chat template
                    max_steps=max_steps or s.get("max_steps", 3),
                    smoke=True,
                )
            specs.append(spec)
    return specs


def main(argv: list[str] | None = None) -> None:
    """ftlab-specs: print the specs this machine would run, with memory and time estimates."""
    from ftlab import estimate
    from ftlab.device import machine_info

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--only", default="")
    p.add_argument("--max_steps", type=int, default=0)
    args = p.parse_args(argv)

    m = load_matrix(args.config)
    info = machine_info()
    tier = machine_tier(info["total_ram_gb"])
    rows = select_rows(m, tier, args.only)
    specs = expand(m, rows, only=args.only, max_steps=args.max_steps or None)
    skipped = [r.name for r in m.experiments if r.tier > tier]
    print(f"{info['chip']}, {info['total_ram_gb']:.0f} GB RAM, GPU limit "
          f"{info['gpu_limit_gb'] or 0:.1f} GB -> tier {tier}")
    if skipped:
        print(f"Rows above this tier (not run): {', '.join(skipped)}")
    print(estimate.plan_table(specs, info.get("gpu_limit_gb")))


if __name__ == "__main__":
    main()
