"""MemoryLabFlow: fine-tune small models under memory-saving setups, one at a time.

Steps:
  1. start          - stamp the run folder, detect the machine, select specs for its tier
  2. prepare_data   - filter BillSum by templated length, write a training subset per length
  3. run_experiment - foreach spec: train max_steps with the HF Trainer in a watched child
                      process, and record memory, speed and status
  4. join_results   - gather every spec (OOM, swapped and skipped included), write results/
  5. end            - say where the results are

Everything runs on this laptop with a local datastore and local metadata; the Makefile
sets both, and the defaults below cover running this file by hand.

Run (always one experiment at a time: parallel branches would share unified memory):
    make smoke        # tiny model on CPU, 3 steps per spec, results in results/smoke/
    make probe        # lora_05b@2048 for 8 steps on MPS, to calibrate the time estimate
    make run          # the real matrix on MPS, results in results/
    uv run python src/memlab_flow.py run --max-workers 1 --only lora_05b@2048

Resume after a failure:
    uv run python src/memlab_flow.py resume --origin-run-id <id>
"""
import os

# The global Metaflow config points at S3 and a metadata service. Environment variables
# take precedence over it, so set local ones before Metaflow is imported. setdefault
# keeps an explicit override from the Makefile or the shell.
os.environ.setdefault("METAFLOW_DEFAULT_DATASTORE", "local")
os.environ.setdefault("METAFLOW_DEFAULT_METADATA", "local")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datetime as dt  # noqa: E402
from pathlib import Path  # noqa: E402

from dotenv import load_dotenv  # noqa: E402
from metaflow import FlowSpec, Parameter, catch, step  # noqa: E402

from ftlab import config as C  # noqa: E402
from ftlab import data as D  # noqa: E402
from ftlab import estimate, report, runner  # noqa: E402
from ftlab.device import machine_info  # noqa: E402

# HF_TOKEN, if present, is read by huggingface_hub from the environment. Never printed.
load_dotenv()

REPO = Path(__file__).resolve().parent.parent


class MemoryLabFlow(FlowSpec):
    """Measure peak memory, step time and trainable parameters per fine-tuning setup."""

    config_path = Parameter(
        "config_path", default=str(REPO / "configs" / "experiments.yaml"), help="Experiment matrix YAML"
    )
    only = Parameter(
        "only", default="", help="Comma-separated row or spec names to run (e.g. lora_05b,full_ft_05b@2048)"
    )
    smoke = Parameter("smoke", default=False, type=bool, help="Tiny model on CPU, 3 steps per spec")
    max_steps = Parameter("max_steps", default=0, type=int, help="Steps per spec (0 = config default: 30, smoke 3)")
    train_examples = Parameter(
        "train_examples", default=0, type=int, help="Training examples per sequence length (0 = 200, smoke 8)"
    )
    grad_accum = Parameter("grad_accum", default=1, type=int, help="Gradient accumulation steps (batch size is 1)")
    out = Parameter("out", default="", help="Results folder (default results/, or results/smoke/ with --smoke)")

    @step
    def start(self):
        """Stamp the run folder, detect the machine and expand the matrix into specs."""
        # Stamped once, here, and carried as an artifact, so every step and a resume
        # write into the same folder.
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(REPO / "runs" / f"{timestamp}{'_smoke' if self.smoke else ''}")
        Path(self.run_dir).mkdir(parents=True, exist_ok=True)
        default_out = REPO / "results" / ("smoke" if self.smoke else "")
        self.results_dir = str((REPO / self.out) if self.out else default_out)

        self.machine = machine_info()
        self.tier = C.machine_tier(self.machine["total_ram_gb"])
        matrix = C.load_matrix(self.config_path)
        rows = C.select_rows(matrix, self.tier, self.only)
        self.above_tier = [r.name for r in matrix.experiments if r.tier > self.tier]
        self.specs = C.expand(
            matrix, rows, only=self.only, smoke=self.smoke, max_steps=self.max_steps or None, grad_accum=self.grad_accum
        )
        if not self.specs:
            raise ValueError("no specs selected; check --only and the machine tier")
        self.n_train = self.train_examples or (matrix.smoke["train_examples"] if self.smoke else 200)
        self.train_rows = matrix.smoke.get("train_rows") if self.smoke else None

        gpu = self.machine["gpu_limit_gb"]
        print(f"[start] Run folder: {self.run_dir}")
        print(f"  Machine: {self.machine['chip']}, {self.machine['total_ram_gb']:.0f} GB RAM, "
              f"GPU limit {'n/a' if gpu is None else f'{gpu:.1f} GB'}, macOS {self.machine['macos']} -> tier {self.tier}")
        if self.above_tier:
            print(f"  Rows above this tier (not run): {', '.join(self.above_tier)}")
        print(f"  {len(self.specs)} specs{' (smoke)' if self.smoke else ''}, "
              f"{self.specs[0].max_steps} steps each, {self.n_train} training examples per length:")
        for s in self.specs:
            print(f"    {s.name:24s} {s.method:6s} gc={str(s.grad_ckpt):5s} {s.optimizer:6s} {s.model}")
        if not self.smoke:
            print(estimate.plan_table(self.specs, gpu))
        self.next(self.prepare_data)

    @step
    def prepare_data(self):
        """Filter BillSum by full templated length and write a subset per (tokenizer, length)."""
        needs: dict[str, set[int]] = {}
        for s in self.specs:
            needs.setdefault(s.tokenizer, set()).add(s.seq_len)
        self.data = {}
        for tok_id, lens in needs.items():
            out = Path(self.run_dir) / "data" / tok_id.replace("/", "__")
            counts = D.prepare(out, tok_id, sorted(lens), self.n_train, train_rows=self.train_rows)
            for L, c in counts.items():
                self.data[f"{tok_id}@{L}"] = c
                print(f"[prepare_data] {tok_id} <= {L} tokens: kept {c['kept']} of {c['scanned']} "
                      f"({c['kept_pct']:.0f}%), wrote {c['written']} (mean {c['mean_tokens']:.0f} tokens)")
        self.next(self.run_experiment, foreach="specs")

    @catch(var="failure")
    @step
    def run_experiment(self):
        """Train one spec; OOM and swapping are recorded as a status, not raised."""
        self.spec = spec = self.input  # first, so a caught failure still knows its spec
        data_path = self.data[f"{spec.tokenizer}@{spec.seq_len}"]["path"]
        print(f"[run_experiment] {spec.name}: {spec.model} ({spec.method}, gc={spec.grad_ckpt}, {spec.optimizer})")
        self.metrics = runner.run_spec(spec, data_path, self.machine, self.run_dir)
        m = self.metrics
        print(f"[run_experiment] {spec.name}: {m['status']} {m.get('reason', '')}".rstrip())
        self.next(self.join_results)

    @step
    def join_results(self, inputs):
        """Gather every branch, including failures, and write the results table."""
        self.merge_artifacts(inputs, include=["run_dir", "results_dir", "machine", "data", "specs"])
        by_name, failures = {}, {}
        for inp in inputs:
            failure = getattr(inp, "failure", None)
            spec = getattr(inp, "spec", None)
            if failure is None and hasattr(inp, "metrics"):
                by_name[inp.metrics["spec"]] = inp.metrics
            else:
                # After a hard crash @catch runs a fallback task that sets only `failure`,
                # so the branch may not know its spec; it is matched by elimination below.
                failures[spec.name if spec else f"unknown-{len(failures)}"] = str(failure)[:300]
        unknown = [msg for k, msg in failures.items() if k.startswith("unknown-")]
        rows = []
        for s in self.specs:
            if s.name in by_name:
                rows.append(by_name[s.name])
            else:
                reason = failures.get(s.name) or (unknown[0] if len(unknown) == 1 else "branch failed; see the Metaflow logs")
                rows.append({**runner.base_record(s, self.machine), "status": "error", "reason": reason})
        for s, r in zip(self.specs, rows):
            r["estimate"] = estimate.for_spec(s)
        self.results = rows

        by_len = {k.split("@")[-1]: v for k, v in self.data.items()}
        title = "Smoke results (tiny model, CPU)" if self.smoke else "Results"
        for d in (Path(self.results_dir), Path(self.run_dir)):
            self.outputs = report.write_outputs(rows, d, self.machine, by_len, title=title)
        if Path(self.results_dir) == REPO / "results":
            report.update_readme(rows)
        print(report.render_table(rows))
        self.next(self.end)

    @step
    def end(self):
        """Say where the results are."""
        counts = {}
        for r in self.results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print(f"\n[end] {len(self.results)} specs: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
        print(f"  Results: {self.results_dir}/results.jsonl")
        print(f"  Summary: {self.results_dir}/summary.md")
        print(f"  Run folder: {self.run_dir}")


if __name__ == "__main__":
    MemoryLabFlow()
