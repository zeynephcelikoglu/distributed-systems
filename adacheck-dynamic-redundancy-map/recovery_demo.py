"""Demonstrate a real worker exit and restart from a published checkpoint."""

import argparse
import errno
import io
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
WRITER_RANK = 0


def advance(training, step):
    if step == CHANGE_STEP:
        training.migrate_branches()
    training.train_step()


def exit_worker(directory, rank, step, **details):
    marker = directory / "fault.json"
    marker.write_text(json.dumps({"rank": rank, "step": step, "exit_code": 42, **details}))
    print(f"Kontrollü süreç arızası: işçi {rank}, adım {step}.", flush=True)
    os._exit(42)


def interrupt_shard_write(directory, owned, path):
    # Serialize only in the injector so we can cut a real archive halfway.
    archive = io.BytesIO()
    torch.save(owned, archive)
    data = archive.getvalue()
    partial_bytes = len(data) // 2
    with path.open("wb") as shard:
        shard.write(data[:partial_bytes])
        shard.flush()
        os.fsync(shard.fileno())
        print(f"İşçi {WRITER_RANK} yazım sırasında durduruluyor: {partial_bytes}/{len(data)} bayt.",
              flush=True)
        exit_worker(
            directory, WRITER_RANK, FAILURE_STEP,
            partial_shard=str(path.relative_to(directory)),
            partial_bytes=partial_bytes, complete_bytes=len(data),
        )


def verify_partial_shard(directory, marker):
    pending = directory / f".step-{FAILURE_STEP:03d}-pending"
    published = directory / f"step-{FAILURE_STEP:03d}"
    shard = directory / marker["partial_shard"]
    partial_bytes = shard.stat().st_size
    if (
        shard.parent != pending or shard.name != f"rank-{WRITER_RANK}.pt"
        or partial_bytes != marker["partial_bytes"]
        or not 0 < partial_bytes < marker["complete_bytes"]
        or published.exists() or (pending / "manifest.json").exists()
    ):
        raise RuntimeError("Yarım yazım veya yayımlanmamış checkpoint doğrulanamadı.")
    try:
        torch.load(shard, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError):
        return
    except OSError as exc:
        # PyTorch can seek before the start of a truncated archive on macOS.
        if exc.errno == errno.EINVAL:
            return
        raise
    raise RuntimeError("Eksik olması gereken shard diskten okunabildi.")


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
        writer = torch.save
        if fault == "during" and rank == WRITER_RANK:
            def writer(owned, path):
                interrupt_shard_write(directory, owned, path)
        path = save_checkpoint(
            directory, FAILURE_STEP, rank, snapshot, safe_plan, version=1,
            training=training, write_shard=writer,
        )
        if rank == 0:
            shard = path / "rank-0.pt"
            if fault == "corrupt":
                with shard.open("ab") as stream:
                    stream.write(b"controlled corruption")
            elif fault == "missing":
                shard.unlink()

    dist.barrier()
    if rank == FAILED_RANK:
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
        marker = json.loads((directory / "fault.json").read_text())
        report = {
            "fault": fault,
            "rejected_checkpoints": rejected,
            "failed_rank": marker["rank"],
            "failure_step": FAILURE_STEP,
            "restored_checkpoint_step": step,
            "restart_count": 1,
            "replayed_steps": list(range(step + 1, FAILURE_STEP + 1)),
            "compared_at_step": FINAL_STEP,
            "mismatched_ranks": [worker for worker, errors in enumerate(mismatches) if errors],
        }
        if fault == "during":
            report["partial_write"] = {
                "shard": marker["partial_shard"],
                "bytes_written": marker["partial_bytes"],
                "complete_archive_bytes": marker["complete_bytes"],
                "published": False,
                "readable": False,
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
    marker_path = args.output / "fault.json"
    if not crashed.returncode or not marker_path.is_file():
        raise SystemExit("Kontrollü arıza doğrulanamadı.")
    marker = json.loads(marker_path.read_text())
    expected_rank = WRITER_RANK if args.fault == "during" else FAILED_RANK
    if marker["rank"] != expected_rank or marker["step"] != FAILURE_STEP:
        raise SystemExit("Beklenmeyen işçi veya adımda arıza oluştu.")
    if args.fault == "during":
        verify_partial_shard(args.output, marker)
    print("Dört işçi yeni bir işlem grubunda başlatılıyor.", flush=True)
    subprocess.run([*command, "--phase", "resume"], env=env, check=True)


if __name__ == "__main__":
    main()
