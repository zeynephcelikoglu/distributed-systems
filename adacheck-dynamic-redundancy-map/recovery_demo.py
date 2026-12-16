"""Demonstrate a real worker exit and restart from a published checkpoint."""

import argparse
import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from demo import (
    ToyTraining,
    detect_replicas,
    fingerprint,
    gather,
    restore_checkpoint,
    restore_mismatches,
    save_checkpoint,
    validate_replicas,
)

CHANGE_STEP = 7
CHECKPOINT_STEP = 8
FAILURE_STEP = 10
FINAL_STEP = 12
FAILED_RANK = 2


def advance(training, step):
    if step == CHANGE_STEP:
        training.migrate_branches()
    training.train_step()


def exit_worker(directory, rank, step):
    if rank == FAILED_RANK:
        marker = directory / "fault.json"
        marker.write_text(json.dumps({"rank": rank, "step": step, "exit_code": 42}))
        print(f"Kontrollü süreç arızası: işçi {rank}, adım {step}.", flush=True)
        os._exit(42)


def save_before_failure(directory, rank, fault):
    training = ToyTraining(rank)
    samples = []
    for step in range(1, FAILURE_STEP + 1):
        advance(training, step)
        if step in (CHANGE_STEP, CHECKPOINT_STEP):
            snapshot = training.snapshot()
            samples.append(gather({name: fingerprint(state) for name, state in snapshot.items()}))
        if step == CHECKPOINT_STEP:
            plan = validate_replicas(detect_replicas(*samples), samples[-1])
            save_checkpoint(directory, step, rank, snapshot, plan, version=1, training=training)
            if rank == 0:
                print(f"Checkpoint yazıldı: adım {step}.", flush=True)

    if fault != "after":
        snapshot = training.snapshot()
        current = gather({name: fingerprint(state) for name, state in snapshot.items()})
        safe_plan = validate_replicas(plan, current)
        hook = None
        if fault == "during":
            def hook(worker, step):
                exit_worker(directory, worker, step)
        path = save_checkpoint(
            directory, FAILURE_STEP, rank, snapshot, safe_plan, version=1,
            training=training, before_publish=hook,
        )
        if rank == 0:
            shard = path / "rank-0.pt"
            if fault == "corrupt":
                with shard.open("ab") as stream:
                    stream.write(b"controlled corruption")
            elif fault == "missing":
                shard.unlink()

    dist.barrier()
    exit_worker(directory, rank, FAILURE_STEP)
    dist.barrier()


def latest_valid_checkpoint(directory, rank):
    candidates = sorted(directory.glob("step-*/manifest.json"), reverse=True)
    rejected = []
    for path in candidates:
        error = None
        try:
            manifest = json.loads(path.read_text())
            layout = manifest["layout"]
            group = layout["branch_groups"][rank]
            snapshot = restore_checkpoint(path.parent, rank)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            error = str(exc)
        errors = gather(error)
        if not any(errors):
            return manifest["step"], group, layout["alternate"], snapshot, rejected
        rejected.append({"checkpoint": path.parent.name, "reason": next(e for e in errors if e)})
    raise RuntimeError("Geri yüklenebilir checkpoint bulunamadı.")


def verify_after_restart(directory, rank, fault):
    step, group, alternate, snapshot, rejected = latest_valid_checkpoint(directory, rank)
    resumed = ToyTraining(rank)
    resumed.load_snapshot(snapshot, branch_group=group, alternate_layout=alternate)
    for resumed_step in range(step + 1, FINAL_STEP + 1):
        advance(resumed, resumed_step)

    uninterrupted = ToyTraining(rank)
    for control_step in range(1, FINAL_STEP + 1):
        advance(uninterrupted, control_step)
    mismatches = gather(restore_mismatches(uninterrupted.snapshot(), resumed.snapshot()))

    if rank == 0:
        report = {
            "fault": fault,
            "rejected_checkpoints": rejected,
            "failed_rank": FAILED_RANK,
            "failure_step": FAILURE_STEP,
            "restored_checkpoint_step": step,
            "restart_count": 1,
            "replayed_steps": list(range(step + 1, FAILURE_STEP + 1)),
            "compared_at_step": FINAL_STEP,
            "mismatched_ranks": [worker for worker, errors in enumerate(mismatches) if errors],
        }
        path = directory / "recovery.json"
        path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        print(f"Rapor: {path}", flush=True)
    if any(mismatches):
        raise RuntimeError("Yeniden başlayan eğitim kontrol çalışmasıyla eşleşmedi.")


def run_worker(args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        if args.phase == "resume":
            verify_after_restart(args.output, rank, args.fault)
        else:
            save_before_failure(args.output, rank, args.fault)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Önceden bulunmayan bir çıktı klasörü")
    parser.add_argument("--phase", choices=("crash", "resume"), help=argparse.SUPPRESS)
    parser.add_argument("--fault", choices=("after", "during", "corrupt", "missing"), default="after")
    args = parser.parse_args()
    if args.phase:
        run_worker(args)
        return

    args.output.mkdir(parents=True)
    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
        "--local-addr=127.0.0.1", "--nproc-per-node=4",
        str(Path(__file__).resolve()), "--output", str(args.output.resolve()), "--fault", args.fault,
    ]
    env = os.environ.copy()
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    crashed = subprocess.run([*command, "--phase", "crash"], env=env)
    if not crashed.returncode or not (args.output / "fault.json").is_file():
        raise SystemExit("Kontrollü arıza doğrulanamadı.")
    print("Dört işçi yeni bir işlem grubunda başlatılıyor.", flush=True)
    subprocess.run([*command, "--phase", "resume"], env=env, check=True)


if __name__ == "__main__":
    main()
