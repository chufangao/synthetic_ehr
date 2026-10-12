"""Run a job list across every free GPU, one job per GPU at a time.

Jobs are shell commands in a JSONL file (or on stdin), one per line:

    {"name": "mimic_s0", "cmd": "python ... --device {device}", "log": "logs/a.log"}

``{device}`` and ``{gpu}`` are substituted with the assigned GPU. GPUs in use by
another process (per ``nvidia-smi``) are excluded at startup, which is how the
plan's "GPU 2 occupied by another user" constraint is honoured without
hard-coding it.

    conda run -n longehr python paper1/scripts/gpu_queue.py jobs.jsonl
    ... --exclude 2 --per-gpu 1 --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def free_gpus(min_free_mb=20000, exclude=()):
    """GPU ids with no compute process and enough free memory."""
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()
    busy = set()
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    uuid_to_idx = {}
    u = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True).stdout.strip().splitlines()
    for line in u:
        idx, uu = [x.strip() for x in line.split(",")]
        uuid_to_idx[uu] = int(idx)
    for line in p.splitlines():
        uu = line.strip()
        if uu in uuid_to_idx:
            busy.add(uuid_to_idx[uu])
    out = []
    for line in q:
        idx, free = [x.strip() for x in line.split(",")]
        idx, free = int(idx), int(free)
        if idx in exclude or idx in busy or free < min_free_mb:
            continue
        out.append(idx)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jobs", help="JSONL file of jobs, or '-' for stdin")
    ap.add_argument("--exclude", type=int, nargs="*", default=[])
    ap.add_argument("--gpus", type=int, nargs="*", default=None,
                    help="Override auto-detection.")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--min-free-mb", type=int, default=20000)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    text = sys.stdin.read() if a.jobs == "-" else Path(a.jobs).read_text()
    jobs = [json.loads(l) for l in text.splitlines() if l.strip()]
    gpus = a.gpus if a.gpus is not None else free_gpus(a.min_free_mb, set(a.exclude))
    if not gpus:
        sys.exit("gpu_queue: no free GPUs")
    slots = [g for g in gpus for _ in range(a.per_gpu)]
    print(f"[gpu_queue] {len(jobs)} jobs over GPUs {gpus} ({len(slots)} slots)", flush=True)

    if a.dry_run:
        for i, j in enumerate(jobs):
            g = slots[i % len(slots)]
            print(f"  gpu{g}: {j['name']}\n    {j['cmd'].format(device=f'cuda:{g}', gpu=g)}")
        return 0

    pending, running, done, failed = list(jobs), {}, [], []
    while pending or running:
        for g in list(slots):
            if not pending:
                break
            if sum(1 for r in running.values() if r["gpu"] == g) >= a.per_gpu:
                continue
            j = pending.pop(0)
            cmd = j["cmd"].format(device=f"cuda:{g}", gpu=g)
            log = Path(j.get("log") or f"/tmp/gpu_queue_{j['name']}.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = open(log, "w")
            p = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT)
            running[p.pid] = {"p": p, "gpu": g, "job": j, "fh": fh, "t0": time.time()}
            print(f"[gpu_queue] START gpu{g} {j['name']} -> {log}", flush=True)
        time.sleep(a.poll)
        for pid in list(running):
            r = running[pid]
            if r["p"].poll() is None:
                continue
            rc, el = r["p"].returncode, time.time() - r["t0"]
            r["fh"].close()
            (failed if rc else done).append(r["job"]["name"])
            print(f"[gpu_queue] {'FAIL' if rc else 'DONE'} gpu{r['gpu']} "
                  f"{r['job']['name']} rc={rc} {el/60:.1f} min "
                  f"({len(done)}+{len(failed)}/{len(jobs)})", flush=True)
            del running[pid]

    print(f"[gpu_queue] finished: {len(done)} ok, {len(failed)} failed", flush=True)
    if failed:
        print("[gpu_queue] failed: " + ", ".join(failed), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
