"""FinetuneFlow (Phase 3): fine-tune one LoRA setup on BillSum and save the adapter.

Steps:
  1. start        - stamp the run folder, build the spec from the matrix row, print the plan
  2. prepare_data - n_train random train bills that fit in 2048 tokens (held-out bills excluded)
  3. finetune     - one pass over them with the HF Trainer, in the same watched child
                    process as the memory sweep; the LoRA adapter is saved under the run folder
  4. end          - write results/finetune/: summary.md and train_record.json

The training setup is the memory matrix's row unchanged: lora_05b is Qwen2.5-0.5B-Instruct,
LoRA r=8 / alpha 16 on q_proj and v_proj, every bill right-padded to 2048 tokens, batch 1, no
gradient checkpointing, fused AdamW at 2e-4. Only the learning-rate schedule differs
(cosine with warmup instead of constant), and the adapter is kept. Batch 1 over n_train bills
is n_train optimiser steps. The adapter stays in runs/ (git-ignored): weights are never committed.

Run:
    make smoke-finetune   # tiny model on CPU, 3 bills, results in results/smoke/finetune/
    make finetune         # lora_05b on 300 bills on MPS (~14 min), results in results/finetune/
"""
import os

# Same as memlab_flow.py: keep Metaflow local even when run by hand.
os.environ.setdefault("METAFLOW_DEFAULT_DATASTORE", "local")
os.environ.setdefault("METAFLOW_DEFAULT_METADATA", "local")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datetime as dt  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

from dotenv import load_dotenv  # noqa: E402
from metaflow import FlowSpec, Parameter, step  # noqa: E402

from ftlab import config as C  # noqa: E402
from ftlab import data as D  # noqa: E402
from ftlab import estimate, runner  # noqa: E402
from ftlab.device import machine_info  # noqa: E402

load_dotenv()  # HF_TOKEN, if present, is read from the environment. Never printed.

REPO = Path(__file__).resolve().parent.parent
SEQ_LEN = 2048


class FinetuneFlow(FlowSpec):
    """Fine-tune one LoRA row of the matrix on n_train bills and keep the adapter."""

    smoke = Parameter("smoke", default=False, type=bool, help="Tiny model on CPU, 3 bills")
    row = Parameter("row", default="lora_05b", help="Matrix row to train (configs/experiments.yaml), at 2048 tokens")
    n_train = Parameter("n_train", default=300, type=int, help="Training bills = optimiser steps (batch 1, one pass)")
    lr_scheduler = Parameter("lr_scheduler", default="cosine", help="Trainer lr_scheduler_type")
    warmup_steps = Parameter("warmup_steps", default=10, type=int, help="Linear warm-up steps")
    out = Parameter("out", default="", help="Results folder (default results/finetune/, or results/smoke/finetune/)")

    @step
    def start(self):
        """Stamp the run folder, build the spec and print the plan."""
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(REPO / "runs" / f"finetune_{timestamp}{'_smoke' if self.smoke else ''}")
        Path(self.run_dir).mkdir(parents=True, exist_ok=True)
        default_out = REPO / "results" / ("smoke/finetune" if self.smoke else "finetune")
        self.results_dir = str((REPO / self.out) if self.out else default_out)
        self.machine = machine_info()

        matrix = C.load_matrix()
        steps = 3 if self.smoke else self.n_train
        specs = C.expand(matrix, C.select_rows(matrix, C.machine_tier(self.machine["total_ram_gb"]), self.row),
                         only=f"{self.row}@{SEQ_LEN}", smoke=self.smoke, max_steps=steps)
        if not specs or specs[0].method == "full":
            raise ValueError(f"{self.row}@{SEQ_LEN}: not a LoRA / QLoRA row of the matrix for this machine")
        self.spec = replace(specs[0], lr_scheduler=self.lr_scheduler, warmup_steps=min(self.warmup_steps, steps),
                            save_adapter=True)
        self.train_rows = matrix.smoke.get("train_rows") if self.smoke else None

        s = self.spec
        print(f"[start] Run folder: {self.run_dir}")
        print(f"  {s.name}: {s.model}, {s.method} r={s.lora.r} alpha={s.lora.alpha} on {', '.join(s.lora.targets)}, "
              f"gc={s.grad_ckpt}, padded to {s.seq_len}, batch 1")
        print(f"  {s.max_steps} bills = {s.max_steps} steps, lr {s.lr} {s.lr_scheduler} with {s.warmup_steps} warm-up steps")
        print(f"  Instruction ({D.load_prompts()['instruction']}): {D.INSTRUCTION}")
        if not self.smoke:
            print(estimate.plan_table([s], self.machine["gpu_limit_gb"]))
        self.next(self.prepare_data)

    @step
    def prepare_data(self):
        """n_train random train bills that fit in 2048 tokens with the instruction."""
        out = Path(self.run_dir) / "data" / self.spec.tokenizer.replace("/", "__")
        self.data = D.prepare(out, self.spec.tokenizer, [SEQ_LEN], self.spec.max_steps, train_rows=self.train_rows)[SEQ_LEN]
        c = self.data
        print(f"[prepare_data] <= {SEQ_LEN} tokens: {c['kept']} of {c['scanned']} train bills ({c['kept_pct']:.0f}%); "
              f"wrote {c['written']} (mean {c['mean_tokens']:.0f} tokens)")
        if c["written"] < self.spec.max_steps:
            raise ValueError(f"only {c['written']} bills fit, fewer than {self.spec.max_steps} steps")
        self.next(self.finetune)

    @step
    def finetune(self):
        """Train in a watched child process; the adapter is saved only after all steps."""
        self.record = rec = runner.run_spec(self.spec, self.data["path"], self.machine, self.run_dir)
        print(f"[finetune] {self.spec.name}: {rec['status']} {rec.get('reason', '')}".rstrip())
        if rec["status"] != "ok" or not rec.get("adapter"):
            raise RuntimeError(f"training did not finish ({rec['status']}: {rec.get('reason', '')}); "
                               f"see {rec.get('log')}")
        self.next(self.end)

    @step
    def end(self):
        """Write the training summary and record."""
        summary = render_summary(self.spec, self.data, self.record)
        for d in (Path(self.results_dir), Path(self.run_dir)):
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.md").write_text(summary)
            (d / "train_record.json").write_text(json.dumps(self.record, indent=1, default=str))
        print(summary)
        print(f"\n[end] Adapter: {self.record['adapter']}")
        print(f"  Summary: {self.results_dir}/summary.md")


def render_summary(spec: C.Spec, data: dict, rec: dict) -> str:
    losses = rec.get("losses") or []
    k = min(30, len(losses) // 2) or 1
    first, last = statistics.mean(losses[:k]), statistics.mean(losses[-k:])
    m = rec.get("machine") or {}
    peak = "n/a (CPU)" if rec.get("peak_driver_gb") is None else f"{rec['peak_driver_gb']:.2f} GB"
    return "\n".join([
        f"# Fine-tuning: {spec.name}{' (smoke)' if spec.smoke else ''}", "",
        f"- **Model:** {spec.model}, {spec.method}, r={spec.lora.r}, alpha {spec.lora.alpha}, dropout {spec.lora.dropout}, "
        f"on {', '.join(spec.lora.targets)} ({rec['trainable_params']:,} trainable of {rec['total_params']:,}).",
        f"- **Data:** {data['written']} random BillSum `train` bills of the {data['kept']:,} that fit in {spec.seq_len} tokens "
        f"with the instruction (held-out bills excluded); mean {data['mean_tokens']:.0f} real tokens, each right-padded "
        f"to {spec.seq_len}; loss on the summary tokens only.",
        f"- **Training:** one pass, batch 1, {rec['steps_done']} steps; {rec['optim']} at lr {spec.lr}, {spec.lr_scheduler} "
        f"schedule with {spec.warmup_steps} warm-up steps; gradient checkpointing {'on' if spec.grad_ckpt else 'off'}; "
        f"{rec['precision']['weights']} base, {rec['precision']['adapters']} adapters, {rec['precision']['compute']}.",
        f"- **Machine:** {m.get('chip', '?')}, {m.get('total_ram_gb', 0):.0f} GB, on {rec['device']}.", "",
        "| | |", "|---|---|",
        f"| training time | {rec['train_wall_s'] / 60:.1f} min ({rec['median_step_s']:.2f} s per step, median) |",
        f"| peak GPU memory (driver) | {peak} |",
        f"| swap growth | {rec['swap_delta_gb']:+.2f} GB |",
        f"| training loss, first {k} steps (mean) | {first:.3f} |",
        f"| training loss, last {k} steps (mean) | {last:.3f} |",
        "",
        f"Training loss is per bill and noisy: each step is one bill. The adapter is in `{rec['adapter']}` "
        "(git-ignored, like all weights). Evaluation on the fixed eval set is the next step.",
        "",
    ])


if __name__ == "__main__":
    FinetuneFlow()
