import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from dashboard import validate_config
from demo import Profiler, detect_replicas, file_checksum, restore_checkpoint, validate_replicas


def observations(branch):
    return [{"shared": "same", "branch": key} for key in branch]


class ReplicaTests(TestCase):
    def test_detector_needs_equality_in_both_samples(self):
        first = observations("aabb")
        second = observations("cccc")
        self.assertEqual(detect_replicas(first, second)["branch"], [0, 0, 2, 2])

    def test_validation_splits_without_discovering_new_groups(self):
        first = observations("aabb")
        moved = observations("abab")
        plan = detect_replicas(first, first)
        self.assertEqual(validate_replicas(plan, moved)["branch"], [0, 1, 2, 3])
        self.assertEqual(detect_replicas(moved, moved)["branch"], [0, 1, 0, 1])

    def test_layout_event_replaces_partial_profile(self):
        profiler = Profiler()
        self.assertIsNone(profiler.observe(1, observations("aabb")))
        profiler.restart(2)
        self.assertIsNone(profiler.observe(2, observations("abab")))
        self.assertEqual(profiler.observe(3, observations("abab"))["branch"], [0, 1, 0, 1])
        self.assertIsNone(profiler.next_step)

    def test_dashboard_accepts_multiple_distinct_changes(self):
        config = dict(mode="static_verified", scenario="unannounced", steps=16,
                      checkpoint_every=4, change_steps=[12, 8])
        self.assertEqual(validate_config(config)["change_steps"], [8, 12])
        with self.assertRaises(ValueError):
            validate_config({**config, "change_steps": [8, 8]})


class ChecksumTests(TestCase):
    def test_old_checkpoint_and_checksum_failure(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            shard = root / "rank-0.pt"
            torch.save({"shared": {"weight": torch.tensor([2.0])}}, shard)
            manifest = {"representatives": {"shared": [0, 0, 0, 0]}}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(restore_checkpoint(root, 1)["shared"]["weight"].item(), 2.0)
            manifest["sha256"] = {shard.name: file_checksum(shard)}
            path.write_text(json.dumps(manifest))
            self.assertEqual(restore_checkpoint(root, 1)["shared"]["weight"].item(), 2.0)
            with shard.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                restore_checkpoint(root, 1)
            shard.unlink()
            with self.assertRaises(FileNotFoundError):
                restore_checkpoint(root, 1)
