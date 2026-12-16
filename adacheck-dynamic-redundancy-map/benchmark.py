"""Repeat the five-policy comparison at different tensor sizes."""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

POLICY_ORDER = ("static", "static_verified", "periodic", "adaptive", "full")
DEMO = Path(__file__).with_name("demo.py").resolve()


def run_once(args, elements, order, scratch):
    env = os.environ.copy()
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    with TemporaryDirectory(prefix="checkpoints-", dir=scratch) as directory:
        result = subprocess.run(
            [
                sys.executable, "-m", "torch.distributed.run",
                "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1", "--nproc-per-node=4", str(DEMO),
                "--scenario", "unannounced", "--steps", str(args.steps),
                "--checkpoint-every", str(args.checkpoint_every), "--change-at", str(args.change_at),
                "--tensor-elements", str(elements), "--output", directory,
                "--policy-order", *order,
            ],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout)
        report, = Path(directory).glob("trial-*/results.json")
        policies = json.loads(report.read_text())
        for policy in policies:
            if len(policy["checkpoints"]) != args.steps // args.checkpoint_every:
                raise ValueError(f"Incomplete trial: {policy['policy']}")
            if policy["policy"] != "static" and any(
                row["mismatched_ranks"] for row in policy["checkpoints"]
            ):
                raise ValueError(f"Unexpected restore mismatch: {policy['policy']}")
        return policies


def trial_metrics(run):
    checkpoints = run["checkpoints"]
    times = run["timing_by_rank_ms"]
    return {
        "bad_checkpoints": sum(bool(row["mismatched_ranks"]) for row in checkpoints),
        "state_packages": sum(row["copies"] for row in checkpoints),
        "bytes_on_disk": sum(row["bytes_on_disk"] for row in checkpoints),
        "hash_scans": len(run["hash_scan_steps"]),
        "tensor_hash_ms": mean(rank["tensor_hash_ms"] for rank in times),
        "hash_exchange_ms": mean(rank["hash_exchange_ms"] for rank in times),
        "hash_and_exchange_ms": mean(rank["tensor_hash_ms"] + rank["hash_exchange_ms"] for rank in times),
        "checkpoint_write_ms": mean(rank["write_ms"] for rank in times),
        "hash_validation_and_write_ms": mean(
            rank["tensor_hash_ms"] + rank["hash_exchange_ms"] +
            rank["validation_logic_ms"] + rank["write_ms"] for rank in times
        ),
        "trial_wall_ms": max(rank["trial_ms"] for rank in times),
    }


def summarize(repeats):
    by_policy = {policy: [] for policy in POLICY_ORDER}
    for sample in repeats:
        for run in sample["policies"]:
            by_policy[run["policy"]].append(trial_metrics(run))
    summaries = {}
    for policy, rows in by_policy.items():
        summaries[policy] = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            summaries[policy][key] = {
                "median": round(median(values), 3),
                "min": round(min(values), 3),
                "max": round(max(values), 3),
            }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-elements", nargs="+", type=int, default=[1024, 65536, 262144])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--change-at", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs/scaling-benchmark.json"))
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 1 for size in args.tensor_elements):
        parser.error("repeats and tensor-elements must be positive")
    if len(set(args.tensor_elements)) != len(args.tensor_elements):
        parser.error("tensor-elements must be distinct")
    if not 1 <= args.checkpoint_every <= args.steps or not 3 <= args.change_at <= args.steps:
        parser.error("invalid checkpoint interval, change step, or total step count")

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": version("torch"), "workers": 4, "backend": "gloo"},
        "configuration": {"scenario": "unannounced", "steps": args.steps,
                          "checkpoint_every": args.checkpoint_every, "change_at": args.change_at,
                          "repeats_requested": args.repeats},
        "measurements": [],
    }
    with TemporaryDirectory(prefix=".adacheck-scaling-", dir=args.output.parent) as scratch:
        for index, elements in enumerate(args.tensor_elements):
            repeats = []
            for number in range(args.repeats):
                first = (index + number) % len(POLICY_ORDER)
                order = POLICY_ORDER[first:] + POLICY_ORDER[:first]
                print(f"Tensor elements={elements}, trial={number + 1}/{args.repeats}", flush=True)
                policies = run_once(args, elements, order, scratch)
                repeats.append({"repetition": number + 1, "policy_order": order, "policies": policies})
            report["measurements"].append({"tensor_elements": elements, "runs": repeats,
                                           "summary": summarize(repeats)})
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
