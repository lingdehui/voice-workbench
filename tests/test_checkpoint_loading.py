"""Verify the inference-only mapped loader preserves checkpoint values."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

SOURCE = Path(__file__).resolve().parents[1] / 'vendor/indextts25-desktop/indextts/utils/checkpoint.py'
spec = importlib.util.spec_from_file_location('workbench_checkpoint', SOURCE)
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


class CheckpointLoadingTests(unittest.TestCase):
    def test_mapped_and_copy_modes_produce_same_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.pth'
            torch.manual_seed(42)
            original = torch.nn.Linear(4, 3)
            torch.save({'model': original.state_dict()}, path)
            copied, mapped = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
            checkpoint.load_checkpoint(copied, str(path))
            checkpoint.load_checkpoint(mapped, str(path), memory_efficient=True)
            values = torch.arange(8, dtype=torch.float32).reshape(2, 4)
            self.assertTrue(torch.equal(copied(values), original(values)))
            self.assertTrue(torch.equal(mapped(values), original(values)))
            del copied, mapped

    def test_plain_state_dict_is_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'plain.pth'
            original = torch.nn.Linear(2, 1)
            torch.save(original.state_dict(), path)
            model = torch.nn.Linear(2, 1)
            self.assertEqual(checkpoint.load_checkpoint(model, str(path), memory_efficient=True), {})
            self.assertTrue(torch.equal(model.weight, original.weight))
            del model

    def test_meta_initialized_model_is_materialized(self):
        from accelerate import init_empty_weights
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.pth'
            original = torch.nn.Linear(4, 3)
            torch.save(original.state_dict(), path)
            with init_empty_weights(include_buffers=False):
                model = torch.nn.Linear(4, 3)
            self.assertTrue(model.weight.is_meta)
            checkpoint.load_checkpoint(model, str(path), memory_efficient=True)
            self.assertFalse(model.weight.is_meta)
            self.assertTrue(torch.equal(model(torch.ones(1, 4)), original(torch.ones(1, 4))))
            del model

    def test_missing_meta_parameter_is_reported(self):
        from accelerate import init_empty_weights
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'incomplete.pth'
            torch.save({'weight': torch.ones(1, 2)}, path)
            with init_empty_weights(include_buffers=False):
                model = torch.nn.Linear(2, 1)
            with self.assertRaisesRegex(RuntimeError, 'bias'):
                checkpoint.load_checkpoint(model, str(path), memory_efficient=True)
            del model


if __name__ == '__main__':
    unittest.main()
