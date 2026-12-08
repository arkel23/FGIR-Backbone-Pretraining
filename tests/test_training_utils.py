"""Tests for the trainer loop and training utilities. Same bar as tests/test_exemplar.py: flat
tests, one behavior each, CPU-only, runs in seconds.

    python -m unittest tests.test_training_utils -v
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbone_pretraining.other_utils.build_args import parse_train_args
from backbone_pretraining.train_utils.misc_utils import count_flops, max_memory_gb
from backbone_pretraining.train_utils.save_vis_images import save_samples
from backbone_pretraining.train_utils.scaler import NativeScaler
from backbone_pretraining.train_utils.trainer import Trainer
import tools.train


CFG = str(Path(__file__).resolve().parents[1] / 'configs' / 'datasets' / 'cotton.yaml')


def loop_args(**overrides):
    # the attributes train_epoch reads, with every optional path off
    args = SimpleNamespace(
        fp16=False, gradient_accumulation_steps=1, clip_grad=None, debugging=False, wandb_log=False,
        save_optimizer=False, log_freq=1000, device='cpu', dataset_name='tiny',
        image_size=2, save_images=0, epochs=1)
    vars(args).update(overrides)
    return args


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, images):
        return self.fc(images.flatten(1))


class CrossEntropy(nn.Module):
    def forward(self, output, targets):
        return output, nn.functional.cross_entropy(output, targets)


class NoSchedule:
    def step(self, epoch):
        pass

    def step_update(self, num_updates):
        pass


class TestTrainerLoop(unittest.TestCase):
    def test_non_fp16_accumulation_uses_every_micro_batch(self):
        torch.manual_seed(0)
        model = TinyClassifier()
        reference = copy.deepcopy(model)
        images, targets = torch.randn(4, 1, 2, 2), torch.tensor([0, 1, 2, 1])
        loader = [(images[:2], targets[:2]), (images[2:], targets[2:])]
        trainer = Trainer(loop_args(gradient_accumulation_steps=2), model, CrossEntropy(),
                          torch.optim.SGD(model.parameters(), lr=1.0), NoSchedule(), loader, None, None)
        trainer.epoch = 1

        with mock.patch('backbone_pretraining.train_utils.misc_utils.wandb'):
            trainer.train_epoch()
        ref_opt = torch.optim.SGD(reference.parameters(), lr=1.0)
        nn.functional.cross_entropy(reference(images), targets).backward()
        ref_opt.step()

        # two half-batch means averaged equal the full-batch mean; float32 summation order differs
        torch.testing.assert_close(model.fc.weight, reference.fc.weight, rtol=0, atol=1e-6)

    def test_non_fp16_step_clips_the_gradient_norm(self):
        torch.manual_seed(1)
        model = TinyClassifier()
        reference = copy.deepcopy(model)
        images, targets = torch.randn(2, 1, 2, 2), torch.tensor([0, 2])
        trainer = Trainer(loop_args(clip_grad=0.01), model, CrossEntropy(),
                          torch.optim.SGD(model.parameters(), lr=1.0), NoSchedule(), [(images, targets)],
                          None, None)
        trainer.epoch = 1

        with mock.patch('backbone_pretraining.train_utils.misc_utils.wandb'):
            trainer.train_epoch()
        ref_opt = torch.optim.SGD(reference.parameters(), lr=1.0)
        nn.functional.cross_entropy(reference(images), targets).backward()
        nn.utils.clip_grad_norm_(reference.parameters(), 0.01)
        ref_opt.step()

        # same operations in the same order
        torch.testing.assert_close(model.fc.weight, reference.fc.weight, rtol=0, atol=0)


class TestWandbSteps(unittest.TestCase):
    def test_epoch_log_uses_the_current_step_without_lr(self):
        torch.manual_seed(2)
        model = TinyClassifier()
        with tempfile.TemporaryDirectory() as d:
            args = loop_args(offline=False, wandb_log=True, results_dir=d, model_name='tiny', save_freq=1000)
            trainer = Trainer(args, model, CrossEntropy(), torch.optim.SGD(model.parameters(), lr=0.1),
                              NoSchedule(), None, None, None)
            trainer.epoch, trainer.curr_iter, trainer.best_acc, trainer.ap_w = 1, 40, 0, 0
            with mock.patch('backbone_pretraining.train_utils.trainer.wandb') as wandb:
                trainer.epoch_end_routine(10.0, 1.0, 20.0, 2.0)

        logged, kwargs = wandb.log.call_args
        self.assertEqual(kwargs, {'step': 40})
        self.assertNotIn('lr', logged[0])

    def test_training_run_logs_epoch_metrics_on_an_epoch_axis(self):
        class NoTraining:
            def __init__(self, *args):
                pass

            def train(self):
                return 50.0, 1, 1.0

        args = SimpleNamespace(test_only=False, debugging=False, offline=False, wandb_log=True,
                               image_size=8, device='cpu', set_seed_all_before_train_loop=False,
                               project_name='p', entity=None,
                               run_name='r', epochs=1)
        model = SimpleNamespace(cfg=None)
        with mock.patch.object(tools.train, 'parse_train_args', return_value=args), \
                mock.patch.object(tools.train, 'build_environment', return_value=(model,) + (None,) * 6), \
                mock.patch.object(tools.train, 'computation_stats', return_value=(0,) * 6), \
                mock.patch.object(tools.train, 'Trainer', NoTraining), \
                mock.patch.object(tools.train, 'summary_stats'), \
                mock.patch.object(tools.train, 'wandb') as wandb:
            tools.train.main()

        wandb.define_metric.assert_any_call('val_*', step_metric='epoch')
        self.assertIsNone(wandb.init.call_args.kwargs['entity'])

    def test_test_crops_are_logged_with_save_images_wandb(self):
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(image_size=4, save_images=1, results_dir=d, debugging=False, vis_errors=False, offline=False, wandb_log=True,
                                   save_images_wandb=True)
            with mock.patch('backbone_pretraining.train_utils.save_vis_images.wandb') as wandb:
                save_samples(torch.rand(2, 3, 4, 4), False, 25, False, args)

        self.assertEqual(wandb.log.call_args.kwargs, {'step': 25})


class TestWandbLog(unittest.TestCase):
    def test_wandb_log_is_on_by_default(self):
        with mock.patch.object(sys, 'argv', ['train', '--cfg', CFG]):
            args = parse_train_args()
        self.assertTrue(args.wandb_log)

    def test_wandb_defaults_to_this_project_and_the_default_entity(self):
        with mock.patch.object(sys, 'argv', ['train', '--cfg', CFG]):
            args = parse_train_args()
        self.assertEqual(args.project_name, 'BackbonePretraining')
        self.assertIsNone(args.entity)

    def test_offline_turns_wandb_log_off(self):
        with mock.patch.object(sys, 'argv', ['train', '--cfg', CFG, '--offline']):
            args = parse_train_args()
        self.assertFalse(args.wandb_log)

    def test_debugging_turns_wandb_log_off(self):
        with mock.patch.object(sys, 'argv', ['train', '--cfg', CFG, '--debugging']):
            args = parse_train_args()
        self.assertFalse(args.wandb_log)

    def test_offline_training_step_does_not_call_wandb(self):
        torch.manual_seed(4)
        model = TinyClassifier()
        loader = [(torch.randn(2, 1, 2, 2), torch.tensor([0, 1]))]
        trainer = Trainer(loop_args(offline=True), model, CrossEntropy(),
                          torch.optim.SGD(model.parameters(), lr=0.1), NoSchedule(), loader, None, None)
        trainer.epoch = 1

        with mock.patch('backbone_pretraining.train_utils.misc_utils.wandb') as wandb:
            trainer.train_epoch()

        wandb.log.assert_not_called()


class TestCheckpoints(unittest.TestCase):
    def test_checkpoint_omits_optimizer_state_by_default(self):
        torch.manual_seed(5)
        model = TinyClassifier()
        with tempfile.TemporaryDirectory() as d:
            args = loop_args(results_dir=d, model_name='tiny')
            trainer = Trainer(args, model, CrossEntropy(), torch.optim.SGD(model.parameters(), lr=0.1),
                              NoSchedule(), None, None, None)
            trainer.save_model(1, 50.0, mode='last')
            state = torch.load(f'{d}/tiny_last.pth', weights_only=False)
        self.assertNotIn('optimizer', state)

    def test_save_optimizer_flag_keeps_optimizer_state(self):
        torch.manual_seed(6)
        model = TinyClassifier()
        with mock.patch.object(sys, 'argv', ['train', '--cfg', CFG, '--save_optimizer']):
            save_optimizer = parse_train_args().save_optimizer
        with tempfile.TemporaryDirectory() as d:
            args = loop_args(results_dir=d, model_name='tiny', save_optimizer=save_optimizer)
            trainer = Trainer(args, model, CrossEntropy(), torch.optim.SGD(model.parameters(), lr=0.1),
                              NoSchedule(), None, None, None)
            trainer.save_model(1, 50.0, mode='last')
            state = torch.load(f'{d}/tiny_last.pth', weights_only=False)
        self.assertIn('optimizer', state)


class TestEntryPoint(unittest.TestCase):
    def test_peak_memory_is_read_after_training(self):
        seen = {'trained': False}

        class RecordingTrainer:
            def __init__(self, *args):
                pass

            def train(self):
                seen['trained'] = True
                return 50.0, 1, 1.0

        args = SimpleNamespace(test_only=False, debugging=False, offline=True, wandb_log=False,
                               image_size=8, device='cpu', set_seed_all_before_train_loop=False,
                               epochs=1)
        model = SimpleNamespace(cfg=None)
        with mock.patch.object(tools.train, 'parse_train_args', return_value=args), \
                mock.patch.object(tools.train, 'build_environment', return_value=(model,) + (None,) * 6), \
                mock.patch.object(tools.train, 'computation_stats', return_value=(0,) * 6), \
                mock.patch.object(tools.train, 'max_memory_gb', lambda: float(seen['trained']), create=True), \
                mock.patch.object(tools.train, 'Trainer', RecordingTrainer), \
                mock.patch.object(tools.train, 'summary_stats') as summary_stats:
            tools.train.main()

        self.assertEqual(summary_stats.call_args.args[5], 1.0)


class TestUtilities(unittest.TestCase):
    def test_count_flops_reports_zero_when_profiling_fails(self):
        torch.manual_seed(7)
        model = nn.Sequential(nn.Flatten(), nn.Linear(5, 3))  # wrong input size for 3x2x2 images

        flops = count_flops(model, image_size=2, device='cpu')

        self.assertEqual(flops, 0)

    def test_max_memory_reports_process_memory_without_gpu(self):
        with mock.patch('torch.cuda.is_available', return_value=False):
            self.assertGreater(max_memory_gb(), 0)


class TestScaler(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'GradScaler needs CUDA')
    def test_scaler_clips_unscaled_gradients(self):
        torch.manual_seed(12)
        model = nn.Linear(4, 3).cuda()
        reference = copy.deepcopy(model)
        x = torch.randn(2, 4, device='cuda')
        scaler = NativeScaler()

        scaler.scale_loss(model(x).sum())
        scaler(torch.optim.SGD(model.parameters(), lr=0.1), clip_grad=1e6, parameters=model.parameters())
        reference(x).sum().backward()

        # the loss scale is a power of two, so unscaling is exact; a 1e6 norm cap never clips
        torch.testing.assert_close(model.weight.grad, reference.weight.grad, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
