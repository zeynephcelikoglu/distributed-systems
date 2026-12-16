import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist


POLICIES = ("static", "static_verified", "periodic", "adaptive", "full")
VERIFIED_POLICIES = ("static_verified", "periodic", "adaptive")
STATE_NAMES = ("shared", "branch")
WORLD_SIZE = 4
DEFAULT_TENSOR_ELEMENTS = 1024

State = dict[str, torch.Tensor]
Digests = list[dict[str, str]]
ReplicaMap = dict[str, list[int]]


def gather(value):
    results = [None] * WORLD_SIZE
    dist.all_gather_object(results, value)
    return results


def tensor_bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def fingerprint(state):
    digest = hashlib.blake2s()
    for name, tensor in sorted(state.items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(len(header).to_bytes(4, "big"))
        digest.update(header)
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def replicas(keys_by_rank):
    representative_by_key = {}
    return [
        representative_by_key.setdefault(key, rank)
        for rank, key in enumerate(keys_by_rank)
    ]


def identity_map():
    return {name: list(range(WORLD_SIZE)) for name in STATE_NAMES}


def detect_replicas(first: Digests, second: Digests) -> ReplicaMap:
    # A pair belongs to the same group only if it matched at both steps.
    return {
        name: replicas([(a[name], b[name]) for a, b in zip(first, second)])
        for name in STATE_NAMES
    }


def validate_replicas(plan: ReplicaMap, current: Digests) -> ReplicaMap:
    # Split stale groups. Discovering groups across old boundaries is profiling.
    return {
        name: replicas([(owner, current[rank][name]) for rank, owner in enumerate(owners)])
        for name, owners in plan.items()
    }


@dataclass
class Profiler:
    next_step: int | None = 1
    first: Digests | None = None

    def schedule(self, step):
        if self.next_step is None:
            self.next_step = step

    def restart(self, step):
        self.next_step = step
        self.first = None

    def observe(self, step, current):
        if self.first is None:
            self.first = current
            self.next_step = step + 1
            return None
        plan = detect_replicas(self.first, current)
        self.next_step = None
        self.first = None
        return plan


class ToyTraining:
    def __init__(self, rank, tensor_elements=DEFAULT_TENSOR_ELEMENTS):
        self.rank = rank
        self.weights = {
            name: torch.nn.Parameter(torch.zeros(tensor_elements)) for name in STATE_NAMES
        }
        self.optimizers = {
            name: torch.optim.Adam([weight], lr=0.02)
            for name, weight in self.weights.items()
        }
        self.branch_group = rank // 2
        self.alternate_layout = False

    def state(self, name):
        return {
            "weight": self.weights[name].detach(),
            **self.optimizers[name].state[self.weights[name]],
        }

    def load_snapshot(self, snapshot, *, branch_group, alternate_layout):
        self.branch_group = branch_group
        self.alternate_layout = alternate_layout
        with torch.no_grad():
            for name, tensors in snapshot.items():
                weight = self.weights[name]
                weight.copy_(tensors["weight"])
                self.optimizers[name].state[weight] = {
                    key: value.clone() for key, value in tensors.items() if key != "weight"
                }

    def migrate_branches(self):
        # Move the two branches, including their Adam state, as a controlled event.
        # Before: ranks [0,1] and [2,3]. After: ranks [0,2] and [1,3].
        all_branches = gather(self.state("branch"))
        self.alternate_layout = not self.alternate_layout
        self.branch_group = self.rank % 2 if self.alternate_layout else self.rank // 2
        source = all_branches[0 if self.branch_group == 0 else 3]
        weight = self.weights["branch"]
        with torch.no_grad():
            weight.copy_(source["weight"])
        self.optimizers["branch"].state[weight] = {
            name: tensor.clone() for name, tensor in source.items() if name != "weight"
        }

    def train_step(self):
        targets = {"shared": float(self.rank + 1), "branch": float(2 * self.branch_group - 1)}
        for name, weight in self.weights.items():
            optimizer = self.optimizers[name]
            optimizer.zero_grad()
            (weight - targets[name]).square().mean().backward()
            if name == "shared":
                dist.all_reduce(weight.grad)
                weight.grad.div_(WORLD_SIZE)
            optimizer.step()

    def snapshot(self):
        return {name: self.state(name) for name in STATE_NAMES}


def file_checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(directory, step, rank, snapshot, plan, version, *, training,
                    write_shard=torch.save):
    final = directory / f"step-{step:03d}"
    pending = directory / f".step-{step:03d}-pending"
    if rank == 0:
        pending.mkdir()
    dist.barrier()

    owned = {name: state for name, state in snapshot.items() if plan[name][rank] == rank}
    checksums = {}
    if owned:
        filename = f"rank-{rank}.pt"
        write_shard(owned, pending / filename)
        checksums[filename] = file_checksum(pending / filename)
    shard_metadata = gather((training.branch_group, checksums))

    if rank == 0:
        manifest = {
            "step": step, "map_version": version, "representatives": plan,
            "layout": {
                "branch_groups": [group for group, _ in shard_metadata],
                "alternate": training.alternate_layout,
            },
            "sha256": {name: value for _, files in shard_metadata for name, value in files.items()},
        }
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2))
        pending.rename(final)
    dist.barrier()
    return final


def restore_checkpoint(directory, rank):
    manifest = json.loads((directory / "manifest.json").read_text())
    rank_to_state = {}
    restored = {}
    for name, owners in manifest["representatives"].items():
        owner = owners[rank]
        if owner not in rank_to_state:
            filename = f"rank-{owner}.pt"
            path = directory / filename
            if "sha256" in manifest and manifest["sha256"].get(filename) != file_checksum(path):
                raise ValueError(f"Checkpoint checksum mismatch: {path}")
            rank_to_state[owner] = torch.load(path, map_location="cpu", weights_only=True)
        restored[name] = rank_to_state[owner][name]
    return restored


def restore_mismatches(expected, restored):
    return [
        name
        for name, group in expected.items()
        if group.keys() != restored[name].keys()
        or any(
            tensor.dtype != restored[name][key].dtype
            or tensor.shape != restored[name][key].shape
            or tensor_bytes(tensor) != tensor_bytes(restored[name][key])
            for key, tensor in group.items()
        )
    ]


def emit_event(args, kind, **data):
    if args.events:
        print("@@adacheck " + json.dumps({"kind": kind, **data}), flush=True)


def run_trial(args, policy, scenario, directory, rank):
    directory = directory / scenario / policy
    if rank == 0:
        directory.mkdir(parents=True)
        print(f"\n{scenario} / {policy}", flush=True)
        emit_event(args, "trial", scenario=scenario, policy=policy)
    training = ToyTraining(rank, args.tensor_elements)
    profiler = Profiler(next_step=None if policy == "full" else 1)
    plan = identity_map()
    version = 0
    profile_steps = []
    profile_ms = 0.0
    checkpoint_rows = []
    scan_steps = []
    hash_ms = hash_exchange_ms = write_total_ms = validation_total_ms = 0.0

    dist.barrier()
    trial_start = perf_counter()
    for step in range(1, args.steps + 1):
        if scenario != "stable" and step in args.change_at:
            training.migrate_branches()
            if rank == 0:
                emit_event(args, "layout", step=step)
            if policy == "adaptive" and scenario == "announced":
                plan = identity_map()
                version += 1
                profiler.restart(step)
        training.train_step()

        due = step % args.checkpoint_every == 0
        snapshot = training.snapshot()
        profiling = step == profiler.next_step
        checking = due and policy in VERIFIED_POLICIES
        check_ms = 0.0
        if profiling or checking:
            scan_start = perf_counter()
            local_hashes = {name: fingerprint(state) for name, state in snapshot.items()}
            hash_done = perf_counter()
            current = gather(local_hashes)
            scan_steps.append(step)
            hash_ms += (hash_done - scan_start) * 1000
            hash_exchange_ms += (perf_counter() - hash_done) * 1000
        if profiling:
            profile_steps.append(step)
            candidate = profiler.observe(step, current)
            if candidate is not None and candidate != plan:
                plan = candidate
                version += 1
            profile_ms += (perf_counter() - scan_start) * 1000
            if rank == 0:
                emit_event(args, "profile", step=step, total_ms=round(profile_ms, 3))

        if due:
            check_start = perf_counter()
            if checking and not profiling:
                check_ms = (check_start - scan_start) * 1000
            saved_plan = validate_replicas(plan, current) if checking else plan
            stale = saved_plan != plan
            if checking:
                validation_elapsed = (perf_counter() - check_start) * 1000
                check_ms += validation_elapsed
                validation_total_ms += validation_elapsed
            checkpoint_start = perf_counter()
            path = save_checkpoint(directory, step, rank, snapshot, saved_plan, version, training=training)
            write_ms = (perf_counter() - checkpoint_start) * 1000
            write_total_ms += write_ms

            # The demo audits against the live tensors. Recovery itself reads only the files.
            read_start = perf_counter()
            restored = restore_checkpoint(path, rank)
            read_ms = (perf_counter() - read_start) * 1000
            mismatches = gather(restore_mismatches(snapshot, restored))
            if rank == 0:
                row = {
                    "step": step,
                    "map_version": version,
                    "copies": sum(len(set(owners)) for owners in saved_plan.values()),
                    "bytes_on_disk": sum(file.stat().st_size for file in path.iterdir()),
                    "stale_map": stale,
                    "mismatched_ranks": [i for i, errors in enumerate(mismatches) if errors],
                    "write_ms": round(write_ms, 3),
                    "validation_ms": round(check_ms, 3),
                    "restore_read_ms": round(read_ms, 3),
                }
                checkpoint_rows.append(row)
                print(json.dumps(row), flush=True)
                emit_event(args, "checkpoint", row={**row, "representatives": saved_plan})

            if step + 2 <= args.steps and (policy == "periodic" or (policy == "adaptive" and stale)):
                profiler.schedule(step + 1)

    timing_by_rank = gather({
        "tensor_hash_ms": hash_ms, "hash_exchange_ms": hash_exchange_ms,
        "validation_logic_ms": validation_total_ms, "write_ms": write_total_ms,
        "trial_ms": (perf_counter() - trial_start) * 1000,
    })
    return {
        "scenario": scenario,
        "policy": policy,
        "tensor_elements": args.tensor_elements,
        "profiling_steps": profile_steps,
        "hash_scan_steps": scan_steps,
        "timing_by_rank_ms": timing_by_rank,
        "profile_ms_rank0": round(profile_ms, 3),
        "checkpoints": checkpoint_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="AdaCheck replica-map refresh demo")
    parser.add_argument("--mode", choices=("all", *POLICIES), default="all")
    parser.add_argument(
        "--scenario", choices=("both", "stable", "announced", "unannounced"), default="both"
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--tensor-elements", type=int, default=DEFAULT_TENSOR_ELEMENTS,
                        help="Number of elements in each of the two trainable parameters")
    parser.add_argument("--policy-order", nargs="+", choices=POLICIES,
                        help="Optional permutation of all policies for repeated measurements")
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--change-at", type=int, action="append", help="Repeat to schedule more layout changes")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--events", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 2 or not 1 <= args.checkpoint_every <= args.steps:
        parser.error("steps must be at least 2 and include at least one checkpoint")
    if args.tensor_elements < 1:
        parser.error("tensor-elements must be positive")
    if args.policy_order and (
        args.mode != "all" or len(args.policy_order) != len(POLICIES)
        or set(args.policy_order) != set(POLICIES)
    ):
        parser.error("policy-order requires --mode all and each policy exactly once")
    args.change_at = args.change_at or [7]
    if args.scenario != "stable" and (
        len(set(args.change_at)) != len(args.change_at)
        or any(not 3 <= step <= args.steps for step in args.change_at)
    ):
        parser.error("change-at steps must be distinct and between step 3 and the last step")
    args.change_at.sort()
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD_SIZE:
        parser.error("launch with python3 -m torch.distributed.run --standalone --nproc-per-node=4")

    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        rank = dist.get_rank()
        root = [None]
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            root[0] = tempfile.mkdtemp(prefix="trial-", dir=args.output.resolve())
        dist.broadcast_object_list(root, src=0)
        directory = Path(root[0])
        scenarios = ("stable", "announced") if args.scenario == "both" else (args.scenario,)
        policies = (args.policy_order or POLICIES) if args.mode == "all" else (args.mode,)
        results = [
            run_trial(args, policy, scenario, directory, rank)
            for scenario in scenarios
            for policy in policies
        ]
        if rank == 0:
            config = {
                "mode": args.mode, "scenario": args.scenario, "steps": args.steps,
                "checkpoint_every": args.checkpoint_every, "change_at": args.change_at[0],
                "change_steps": args.change_at,
                "tensor_elements": args.tensor_elements,
                "policy_order": list(policies),
            }
            (directory / "config.json").write_text(json.dumps(config, indent=2))
            report = directory / "results.json"
            pending_report = report.with_suffix(".tmp")
            pending_report.write_text(json.dumps(results, indent=2))
            pending_report.replace(report)
            print(f"\nResults: {report}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
