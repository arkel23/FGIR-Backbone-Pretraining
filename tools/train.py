import os
import time
import random

import wandb
from timm.optim import create_optimizer
import torch

from backbone_pretraining.data_utils.build_dataloaders import build_dataloaders
from backbone_pretraining.model_utils.build_model import build_model
from backbone_pretraining.other_utils.build_args import parse_train_args
from backbone_pretraining.train_utils.misc_utils import summary_stats, stats_test, set_random_seed, computation_stats, max_memory_gb
from backbone_pretraining.train_utils.scheduler import build_scheduler
from backbone_pretraining.train_utils.trainer import Trainer
from backbone_pretraining.train_utils.calc_loss import OverallLoss


IGNORE = (
    'project_name', 'ckpt_path', 'transfer_learning',
    'test_only', 'test_multiple', 'offline', 'debugging', 'wandb_log', 'distributed',
    'batch_size', 'lr', 'epochs', 'eval_freq', 'cpu_workers',
    'vis_errors', 'vis_errors_save', 'compute_per_class_stats',
    'ssl',
)


def adjust_args_general(args):
    freeze = '_fz' if args.freeze_backbone else ''

    args.run_name = '{}_{}{}_{}'.format(args.dataset_name, args.model_name, freeze, args.serial)

    args.results_dir = os.path.join(args.results_dir, args.run_name)
    return args


def build_environment(args):
    if args.ckpt_path and not args.transfer_learning:
        args_temp = vars(torch.load(args.ckpt_path, map_location=torch.device('cpu'), weights_only=False)['config'])
        for k, v in args_temp.items():
            if k not in IGNORE:
                if ((k == 'dataset_root_path' and getattr(args, k, None) is not None) or
                    (k == 'test_resize_size' and (
                        getattr(args, k) >= args_temp['image_size'] and
                        getattr(args, k) < v))):
                    pass
                else:
                    setattr(args, k, v)

    if args.serial is None:
        args.serial = random.randint(0, 1000)
    # Set device and random seed
    set_random_seed(args.seed, numpy=False)

    # dataloaders
    train_loader, val_loader, test_loader = build_dataloaders(args)

    # model and criterion
    model = build_model(args)
    model.zero_grad()

    criterion = OverallLoss(args)

    # loss and optimizer
    optimizer = create_optimizer(args, model)
    lr_scheduler = build_scheduler(args, optimizer, train_loader)

    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

    if not args.ckpt_path or args.transfer_learning:
        adjust_args_general(args)
    os.makedirs(args.results_dir, exist_ok=True)

    return model, criterion, optimizer, lr_scheduler, train_loader, val_loader, test_loader


def main():
    time_start = time.time()

    args = parse_train_args()

    model, criterion, optimizer, lr_scheduler, train_loader, val_loader, test_loader = build_environment(args)

    trainer = Trainer(args, model, criterion, optimizer, lr_scheduler,
                      train_loader, val_loader, test_loader)

    flops, flops_train, max_memory, no_params, no_params_trainable, no_params_deployable = computation_stats(
        model, args.image_size, args.device)

    if args.set_seed_all_before_train_loop:
        set_random_seed(args.seed, numpy=False)

    if args.test_only:
        if args.wandb_log:
            wandb.init(config=args, project=args.project_name, entity=args.entity)
            wandb.run.name = args.run_name
        time_start = time.time()
        print(args, model.cfg)

        test_acc, class_deviation = trainer.test()

        if not args.debugging:
            time_total = time.time() - time_start
            max_memory = max_memory_gb()

            if args.test_multiple:
                num_images = (args.test_multiple + 1) * args.num_images_test
            else:
                num_images = args.num_images_test

            stats_test(test_acc, class_deviation, flops, max_memory, no_params, no_params_trainable,
                       time_total, num_images, not args.wandb_log)
            if args.wandb_log:
                wandb.finish()
    else:
        if args.wandb_log:
            wandb.init(config=args, project=args.project_name, entity=args.entity)
            wandb.run.name = args.run_name
            wandb.define_metric('epoch')
            wandb.define_metric('train_*', step_metric='epoch')
            wandb.define_metric('val_*', step_metric='epoch')
            wandb.define_metric('ap_w', step_metric='epoch')
        print(model, model.cfg)
        print(args)

        best_acc, best_epoch, class_deviation = trainer.train()

        # summary stats
        if not args.debugging:
            time_total = time.time() - time_start
            max_memory = max_memory_gb()
            summary_stats(args.epochs, time_total, best_acc, best_epoch, flops, max_memory,
                          no_params, no_params_trainable, class_deviation, not args.wandb_log)
            if args.wandb_log:
                wandb.finish()


if __name__ == '__main__':
    main()
