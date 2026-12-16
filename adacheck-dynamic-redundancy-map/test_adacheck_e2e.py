"""Run real four-process checkpoint and recovery tests on CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import is_zipfile

import torch

from demo import restore_checkpoint, restore_mismatches

ROOT = Path(__file__).resolve().parent


class CheckpointEndToEndTests(TestCase):
    def run_process(self, *command):
        env = os.environ.copy()
        if sys.platform == "darwin":
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        result = subprocess.run(
            [sys.executable, *map(str, command)], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=150,
        )
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_save_restore_and_compare_across_four_workers(self):
        with TemporaryDirectory() as directory:
            self.run_process(
                "-m", "torch.distributed.run", "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--nproc-per-node=4",
                ROOT / "demo.py", "--mode", "adaptive", "--scenario", "unannounced",
                "--steps", 12, "--change-at", 7, "--tensor-elements", 2048, "--output", directory,
            )
            report, = Path(directory).glob("trial-*/results.json")
            run, = json.loads(report.read_text())
            rows = run["checkpoints"]
            self.assertEqual(run["tensor_elements"], 2048)
            self.assertEqual([row["step"] for row in rows], [4, 8, 12])
            self.assertEqual([row["copies"] for row in rows], [3, 5, 3])
            self.assertEqual([row["mismatched_ranks"] for row in rows], [[], [], []])
            checkpoint = report.parent / "unannounced/adaptive/step-012"
            states = [restore_checkpoint(checkpoint, rank) for rank in range(4)]
            self.assertFalse(torch.equal(states[0]["branch"]["weight"], states[1]["branch"]["weight"]))
            for rank in (2, 3):
                self.assertEqual(restore_mismatches(states[rank - 2], states[rank]), [])
                self.assertEqual(states[rank]["branch"]["exp_avg"].numel(), 2048)

    def test_writer_exits_with_truncated_archive_and_resumes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "recovery-partial"
            self.run_process(ROOT / "recovery_demo.py", "--fault", "during", "--output", root)
            report = json.loads((root / "recovery.json").read_text())
            partial = report["partial_write"]
            self.assertEqual((report["failed_rank"], report["failure_step"]), (0, 10))
            self.assertEqual((report["restored_checkpoint_step"], report["compared_at_step"]), (8, 12))
            self.assertEqual(report["mismatched_ranks"], [])
            self.assertEqual(partial["bytes_written"], partial["complete_archive_bytes"] // 2)
            self.assertGreater(partial["bytes_written"], 0)
            self.assertEqual((root / partial["shard"]).stat().st_size, partial["bytes_written"])
            self.assertFalse((root / "step-010").exists())
            self.assertFalse((root / partial["shard"]).with_name("manifest.json").exists())
            self.assertFalse(partial["published"])
            self.assertFalse(partial["readable"])
            self.assertFalse(is_zipfile(root / partial["shard"]))
