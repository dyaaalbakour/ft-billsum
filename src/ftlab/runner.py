"""Run one spec in a child process, watch it, and always return a result record.

The child (ftlab.worker) trains with the Hugging Face Trainer and stops itself when
swap grows or a step slows down (train_hf.MeasureCallback). The parent is the backstop
for what the child cannot see from inside one step:

- swap grown past the limit since step 2 (see train_hf.SWAP_BASELINE_STEP) and the
  child has not stopped within GRACE_S -> kill, `swapped`
- no step finished for max(STALL_FACTOR x median step, MIN_STALL_S) -> kill, `swapped`
- the child dies on its own: an out-of-memory message, or a SIGKILL it did not get
  from us (macOS kills processes under memory pressure) -> `OOM`; anything else -> `error`

Peak RSS of the child comes from getrusage(RUSAGE_CHILDREN) after it exits.
"""
from __future__ import annotations

import json
import os
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from ftlab.config import Spec
from ftlab.device import GB, swap_used_gb
from ftlab.train_hf import SWAP_BASELINE_STEP, SWAP_LIMIT_GB

POLL_S = 1.0
GRACE_S = 30.0
STALL_FACTOR = 10.0
MIN_STALL_S = 180.0
OOM_MARKERS = ("out of memory", "insufficient memory", "outofmemory")


def base_record(spec: Spec, machine: dict) -> dict:
    return {
        "spec": spec.name,
        "row": spec.row,
        "model": spec.model,
        "target_model": spec.target_model,
        "method": spec.method,
        "seq_len": spec.seq_len,
        "grad_ckpt": spec.grad_ckpt,
        "optimizer": spec.optimizer,
        "max_steps": spec.max_steps,
        "grad_accum": spec.grad_accum,
        "lr": spec.lr,
        "lr_scheduler": spec.lr_scheduler,
        "warmup_steps": spec.warmup_steps,
        "lora": spec.to_dict()["lora"] if spec.method != "full" else None,
        "qlora": spec.to_dict()["qlora"] if spec.method == "qlora" else None,
        "smoke": spec.smoke,
        "expectation": spec.expectation,
        "machine": machine,
    }


def read_progress(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def watchdog_reason(progress: list[dict], swap_delta: float, swap_over_since: float | None,
                    last_step_at: float, now: float) -> str | None:
    """Why the parent should kill the child now, or None. Pure, so it can be tested."""
    if swap_over_since is not None and now - swap_over_since > GRACE_S:
        return f"swap grew {swap_delta:.1f} GB after step 2 and the run did not stop within {GRACE_S:.0f}s (killed by watchdog)"
    if progress:
        times = [p["step_s"] for p in progress]
        limit = max(STALL_FACTOR * statistics.median(times), MIN_STALL_S)
        if now - last_step_at > limit:
            return f"no step finished for {now - last_step_at:.0f}s (> {limit:.0f}s; killed by watchdog)"
    return None


def classify(returncode: int, record: dict | None, killed: str | None, log_tail: str) -> tuple[str, str]:
    """(status, reason) for a finished child."""
    if killed:
        return "swapped", killed
    if returncode == 0 and record is not None:
        return record.get("status", "ok"), record.get("reason", "")
    tail = log_tail.lower()
    if any(m in tail for m in OOM_MARKERS):
        line = next((ln for ln in reversed(log_tail.splitlines()) if any(m in ln.lower() for m in OOM_MARKERS)), "")
        return "OOM", line.strip()[:300]
    if returncode == -signal.SIGKILL:
        return "OOM", "killed by the OS with SIGKILL (memory pressure)"
    last = next((ln for ln in reversed(log_tail.splitlines()) if ln.strip()), "")
    return "error", f"exit code {returncode}: {last.strip()[:300]}"


def _partial(progress: list[dict]) -> dict:
    """What a killed or crashed child got done, from its progress file."""
    if not progress:
        return {"steps_done": 0}
    times = [p["step_s"] for p in progress]
    timed = times[2:] or times
    return {
        "steps_done": len(progress),
        "step_times_s": times,
        "median_step_s": statistics.median(timed),
        "peak_driver_gb": max(p.get("peak_driver_gb") or 0 for p in progress) or None,
        "peak_rss_gb": max(p.get("peak_rss_gb") or 0 for p in progress) or None,
    }


def run_spec(spec: Spec, data_path: str, machine: dict, run_dir: str) -> dict:
    d = Path(run_dir) / "specs" / spec.name.replace("@", "_")
    d.mkdir(parents=True, exist_ok=True)
    spec_path, out_path, progress_path, log_path = d / "spec.json", d / "record.json", d / "progress.jsonl", d / "train.log"
    for p in (out_path, progress_path):
        p.unlink(missing_ok=True)
    spec_path.write_text(json.dumps(spec.to_dict(), indent=2))

    cmd = [sys.executable, "-m", "ftlab.worker", "--spec", str(spec_path), "--data", data_path,
           "--out", str(out_path), "--progress", str(progress_path), "--workdir", str(d / "trainer")]
    tail: deque[str] = deque(maxlen=80)
    swap_base = None  # set when the child finishes step SWAP_BASELINE_STEP
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})

    def pump():
        with log_path.open("w") as log:
            for line in proc.stdout:
                log.write(line)
                tail.append(line)
                if line.startswith("[step") or "Error" in line or "error" in line:
                    print(f"  {line}", end="", flush=True)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    killed = None
    swap_over_since = None
    last_step_at, n_steps = time.perf_counter(), 0
    while proc.poll() is None:
        time.sleep(POLL_S)
        now = time.perf_counter()
        progress = read_progress(progress_path)
        if len(progress) > n_steps:
            n_steps, last_step_at = len(progress), now
        if swap_base is None and n_steps >= SWAP_BASELINE_STEP:
            swap_base = swap_used_gb()
        swap_delta = (swap_used_gb() - swap_base) if swap_base is not None else 0.0
        if swap_delta > SWAP_LIMIT_GB and not spec.smoke:
            swap_over_since = swap_over_since or now
        killed = watchdog_reason(progress, swap_delta, swap_over_since, last_step_at, now)
        if killed:
            proc.kill()
            break
    proc.wait()
    reader.join(timeout=10)

    record = json.loads(out_path.read_text()) if out_path.exists() else None
    status, reason = classify(proc.returncode, record, killed, "".join(tail))
    rec = {**base_record(spec, machine), **(record or _partial(read_progress(progress_path)))}
    rec.update({
        "status": status,
        "reason": reason,
        "wall_s": time.perf_counter() - t0,
        # ru_maxrss is in bytes on macOS; each Metaflow task runs exactly one child
        "peak_rss_child_gb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / GB,
        "log": str(log_path),
    })
    return rec
