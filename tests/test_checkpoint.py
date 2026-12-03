from collections import OrderedDict
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from kprism.checkpoint import load_checkpoint, load_checkpoint_state


class Prompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 4)
        self.register_buffer('position', torch.randn(4))

    def forward(self, value):
        return self.projection(value) + self.position


class Model(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.backbone = nn.Linear(3, 4)
            self.head = nn.Module()
            self.head.point_embed_encoder = Prompt()
            self.head.click_feature_projection = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.head.register_buffer('gate_sum', torch.ones(2) * seed)
            self.head.register_buffer('gate_count', torch.tensor(float(seed)))

    def forward(self, value):
        value = self.head.point_embed_encoder(self.backbone(value))
        for projection in self.head.click_feature_projection:
            value = projection(value)
        return value


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.source = Model(17)
        self.target = Model(0)
        self.value = torch.tensor([[0.25, -0.5, 1.0], [2.0, 0.5, -1.0]])

    def snapshot(self, model):
        return OrderedDict((name, value.detach().clone()) for name, value in model.state_dict().items())

    def assert_state_equal(self, model, expected):
        actual = model.state_dict()
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    def assert_rejected_without_mutation(self, state, error_type=RuntimeError):
        before = self.snapshot(self.target)
        with self.assertRaises(error_type):
            load_checkpoint_state(self.target, state)
        self.assert_state_equal(self.target, before)

    def test_complete_state_restores_parameters_buffers_and_predictions(self):
        self.assertFalse(torch.equal(self.target(self.value), self.source(self.value)))
        report = load_checkpoint_state(self.target, self.snapshot(self.source))
        self.assert_state_equal(self.target, self.source.state_dict())
        torch.testing.assert_close(self.target(self.value), self.source(self.value), rtol=0, atol=0)
        self.assertTrue(report['strict_load'])
        self.assertEqual(report['initialized_prompt_keys'], [])
        self.assertEqual(report['initialized_statistic_keys'], [])

    def test_ddp_prefixed_state_restores_predictions(self):
        state = OrderedDict(('module.' + key, value) for key, value in self.snapshot(self.source).items())
        report = load_checkpoint_state(self.target, state)
        self.assert_state_equal(self.target, self.source.state_dict())
        torch.testing.assert_close(self.target(self.value), self.source(self.value), rtol=0, atol=0)
        self.assertEqual(report['legacy_prompt_modules'], [])

    def test_legacy_whole_prompt_modules_keep_initialization_and_load_backbone(self):
        before = self.snapshot(self.target)
        state = OrderedDict((key, value) for key, value in self.snapshot(self.source).items()
                            if key.startswith('backbone.'))
        report = load_checkpoint_state(self.target, state)
        expected = OrderedDict((key, state.get(key, value)) for key, value in before.items())
        self.assert_state_equal(self.target, expected)
        self.assertEqual(set(report['legacy_prompt_modules']),
                         {'head.point_embed_encoder', 'head.click_feature_projection'})
        self.assertEqual(set(report['initialized_statistic_keys']),
                         {'head.gate_sum', 'head.gate_count'})
        self.assertEqual(set(report['initialized_prompt_keys']),
                         {key for key in before if 'point_embed_encoder' in key or 'click_feature_projection' in key})

    def test_missing_statistics_do_not_change_predictions(self):
        state = self.snapshot(self.source)
        del state['head.gate_sum']
        del state['head.gate_count']
        report = load_checkpoint_state(self.target, state)
        torch.testing.assert_close(self.target(self.value), self.source(self.value), rtol=0, atol=0)
        self.assertEqual(report['initialized_prompt_keys'], [])
        self.assertEqual(set(report['initialized_statistic_keys']), {'head.gate_sum', 'head.gate_count'})

    def test_partial_click_projection_is_rejected(self):
        state = self.snapshot(self.source)
        del state['head.click_feature_projection.0.weight']
        self.assert_rejected_without_mutation(state)

    def test_partial_point_encoder_is_rejected(self):
        state = self.snapshot(self.source)
        del state['head.point_embed_encoder.position']
        self.assert_rejected_without_mutation(state)

    def test_missing_backbone_parameter_is_rejected(self):
        state = self.snapshot(self.source)
        del state['backbone.weight']
        self.assert_rejected_without_mutation(state)

    def test_unknown_parameter_is_rejected(self):
        state = self.snapshot(self.source)
        state['unrecognized.weight'] = torch.ones(2, 2)
        self.assert_rejected_without_mutation(state)

    def test_wrong_shape_is_rejected(self):
        state = self.snapshot(self.source)
        state['backbone.weight'] = torch.zeros(4, 5)
        self.assert_rejected_without_mutation(state)

    def test_prefix_collision_is_rejected(self):
        state = self.snapshot(self.source)
        state['module.backbone.weight'] = state['backbone.weight'] + 1
        self.assert_rejected_without_mutation(state, ValueError)

    def test_double_prefix_is_not_silently_accepted(self):
        state = OrderedDict(('module.module.' + key, value)
                            for key, value in self.snapshot(self.source).items())
        self.assert_rejected_without_mutation(state)

    def test_nonmapping_state_is_rejected(self):
        self.assert_rejected_without_mutation([], TypeError)

    def test_nontensor_entry_is_rejected(self):
        state = self.snapshot(self.source)
        state['backbone.weight'] = 3
        self.assert_rejected_without_mutation(state, TypeError)

    def test_nonstring_key_is_rejected(self):
        state = self.snapshot(self.source)
        state[3] = torch.ones(1)
        self.assert_rejected_without_mutation(state, TypeError)

    def test_file_load_restores_model_without_optimizer_or_scheduler(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save({'model': self.snapshot(self.source), 'epoch': 105, 'global_step': 44810,
                        'optimizer': {'unrelated': True}, 'scheduler': {'kind': 'constant'}}, path)
            report = load_checkpoint(self.target, path)
        self.assert_state_equal(self.target, self.source.state_dict())
        torch.testing.assert_close(self.target(self.value), self.source(self.value), rtol=0, atol=0)
        self.assertEqual(report['checkpoint_epoch'], 105)
        self.assertEqual(report['checkpoint_iteration'], 44810)
        self.assertFalse(report['optimizer_state_loaded'])
        self.assertFalse(report['scheduler_state_loaded'])

    def test_file_load_accepts_legacy_iteration_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save({'model': self.snapshot(self.source), 'epoch': 95, 'iter_num': 167469}, path)
            report = load_checkpoint(self.target, path)
        self.assertEqual(report['checkpoint_epoch'], 95)
        self.assertEqual(report['checkpoint_iteration'], 167469)

    def test_file_without_model_payload_is_rejected(self):
        before = self.snapshot(self.target)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save({'optimizer': {}}, path)
            with self.assertRaises(TypeError):
                load_checkpoint(self.target, path)
        self.assert_state_equal(self.target, before)

    def test_saved_loaded_model_roundtrip_preserves_predictions(self):
        load_checkpoint_state(self.target, self.snapshot(self.source))
        reloaded = Model(44)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save({'model': self.snapshot(self.target)}, path)
            report = load_checkpoint(reloaded, path)
        self.assertEqual(report['initialized_prompt_keys'], [])
        torch.testing.assert_close(reloaded(self.value), self.source(self.value), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
