"""Tests for the model registry, the flat head and --freeze_backbone. Same bar as tests/test_exemplar.py: flat
tests, one behavior each, CPU-only, no downloads.

    python -m unittest tests.test_models -v
"""
import sys
import unittest
from pathlib import Path

import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbone_pretraining.model_utils.build_model import freeze_backbone
from backbone_pretraining.model_utils.resnet import HiResNet, Bottleneck
from backbone_pretraining.model_utils.vit import HiViT
from backbone_pretraining.other_utils.build_args import parse_train_args


STUDY_BACKBONES = {
    'hiresnet50.tv_in1k', 'hiresnet50.tv2_in1k', 'hiresnet50.gluon_in1k', 'hiresnet50.fb_swsl_ig1b_ft_in1k',
    'hiresnet50.fb_ssl_yfcc100m_ft_in1k', 'hiresnet50.a1_in1k', 'hiresnet50.in1k_mocov3', 'hiresnet50.in1k_spark',
    'hiresnet50.in1k_supcon', 'hiresnet50.in1k_swav', 'hiresnet50.in21k_miil',
    'hivit_base_patch16_224.orig_in21k', 'hivit_base_patch16_224.mae', 'hivit_base_patch16_224.in1k_mocov3',
    'hivit_base_patch16_224.dino', 'hivit_base_patch16_224_miil.in21k', 'hideit_base_patch16_224.fb_in1k',
    'hideit3_base_patch16_224.fb_in1k', 'hideit3_base_patch16_224.fb_in22k_ft_in1k',
    'hivit_base_patch16_clip_224.laion2b', 'hivit_base_patch16_siglip_224.v2_webli',
}


def model_args(num_classes=10):
    args = parse_train_args(ret_parser=True).parse_args([])
    args.num_classes = num_classes
    return args


class TestRegistry(unittest.TestCase):
    def test_registry_lists_exactly_the_21_study_backbones(self):
        listed = {m for m in timm.list_models(pretrained=True) if m.startswith(('hiresnet', 'hivit', 'hideit'))}
        self.assertEqual(listed, STUDY_BACKBONES)


class TestFlatHead(unittest.TestCase):
    def test_resnet_returns_one_logit_tensor_per_image(self):
        torch.manual_seed(0)
        model = HiResNet(block=Bottleneck, layers=[1, 1, 1, 1], args=model_args(7)).eval()
        logits = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(logits.shape, (2, 7))

    def test_head_is_pre_classifier_then_head1(self):
        torch.manual_seed(1)
        model = HiViT(img_size=64, embed_dim=192, depth=1, num_heads=3, args=model_args(10))
        self.assertEqual([type(m).__name__ for m in model.pre_classifier], ['Linear', 'BatchNorm1d', 'ELU'])
        self.assertEqual(model.pre_classifier[0].out_features, 600)
        self.assertEqual((model.head1.in_features, model.head1.out_features), (600, 10))


class TestFreezeBackbone(unittest.TestCase):
    def test_frozen_vit_trains_only_the_pre_classifier_and_head1(self):
        torch.manual_seed(2)
        model = HiViT(img_size=64, embed_dim=192, depth=1, num_heads=3, args=model_args())
        freeze_backbone(model_args(), model)
        trainable = {n.split('.')[0] for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {'pre_classifier', 'head1'})

    def test_frozen_siglip_keeps_attention_pooling_frozen(self):
        torch.manual_seed(3)
        model = HiViT(img_size=64, embed_dim=192, depth=1, num_heads=3, class_token=False, global_pool='map',
                      args=model_args())
        freeze_backbone(model_args(), model)
        pool = [p.requires_grad for n, p in model.named_parameters() if n.startswith('attn_pool')]
        self.assertGreater(len(pool), 0)
        self.assertFalse(any(pool))

    def test_frozen_resnet_still_updates_batchnorm_statistics_in_train_mode(self):
        torch.manual_seed(4)
        model = HiResNet(block=Bottleneck, layers=[1, 1, 1, 1], args=model_args())
        freeze_backbone(model_args(), model)
        before = model.bn1.running_mean.clone()
        model.train()(torch.randn(2, 3, 64, 64))
        self.assertFalse(model.bn1.weight.requires_grad)
        self.assertFalse(torch.equal(model.bn1.running_mean, before))


if __name__ == '__main__':
    unittest.main()
