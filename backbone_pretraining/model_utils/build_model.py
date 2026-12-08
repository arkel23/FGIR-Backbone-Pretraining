from types import SimpleNamespace

import timm
import torch
import torch.nn as nn

from .vit import *
from .resnet import *


def build_model(args):
    # initiates model and loss
    if args.model_name in timm.list_models(pretrained=True):
        model = TIMM(args)
    else:
        raise NotImplementedError

    args.seq_len_post_reducer = model.cfg.seq_len_post_reducer

    if args.ckpt_path:
        state_dict = torch.load(
            args.ckpt_path, map_location=torch.device('cpu'), weights_only=False)['model']

        expected_missing_keys = []
        if args.transfer_learning:
            # modifications to load partial state dict
            if ('model.head.weight' in state_dict):
                expected_missing_keys += ['model.head.weight', 'model.head.bias']
            elif ('model.head.head.weight' in state_dict):
                expected_missing_keys += ['model.head.head.weight', 'model.head.head.bias']

            for key in expected_missing_keys:
                state_dict.pop(key)

        ret = model.load_state_dict(state_dict, strict=False)

        print('''Missing keys when loading pretrained weights: {}
              Expected missing keys: {}'''.format(ret.missing_keys, expected_missing_keys))
        print('Unexpected keys when loading pretrained weights: {}'.format(
            ret.unexpected_keys))

        print('Loaded from custom checkpoint.')

    if args.freeze_backbone:
        freeze_backbone(args, model)

    model.to(args.device)

    print(f'Initialized classifier: {args.model_name}')
    return model


def freeze_backbone(args, model):
    keywords = ['head', 'classifier']
    # consider adding 'attn_pool'

    for name, param in model.named_parameters():
        if any(kw in name for kw in keywords):
            param.requires_grad = True
            print('Unfrozen: ', name)
        else:
            param.requires_grad = False

    print('Total parameters (M): ', sum([p.numel() for p in model.parameters()]) / (1e6))
    print('Trainable parameters (M): ', sum([p.numel() for p in model.parameters() if p.requires_grad]) / (1e6))


class TIMM(nn.Module):
    def __init__(self, args):
        super(TIMM, self).__init__()
        # init default config

        if any(model in args.model_name for model in ['vit', 'deit']):
            self.model = timm.create_model(
                args.model_name, pretrained=args.pretrained, num_classes=1000,
                img_size=args.image_size, drop_path_rate=args.sd, args=args)
        else:
            self.model = timm.create_model(
                args.model_name, pretrained=args.pretrained, num_classes=0,
                drop_path_rate=args.sd, args=args)
        # self.model.reset_classifier(args.num_classes)

        if 'patch16' in args.model_name:
            self.cfg = SimpleNamespace(**{'seq_len_post_reducer': (args.image_size // 16) ** 2})
        else:
            self.cfg = SimpleNamespace(**{'seq_len_post_reducer': (args.image_size // 32) ** 2})

    def forward(self, images):
        x = self.model(images)
        return x
