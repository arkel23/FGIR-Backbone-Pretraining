import argparse
import torch

from .config import adjust_config


def add_adjust_common_dependent(args):
    if args.vis_errors_save:
        args.vis_errors = True

    if args.vis_errors:
        args.test_only_bs1 = True

    if args.test_only_bs1:
        print('When using test only changes batch size to 1 to simulate streaming')
        args.test_only = True
        args.batch_size = 1

    args.effective_batch_size = args.batch_size * args.gradient_accumulation_steps

    if args.base_lr:
        args.lr = args.base_lr * (args.effective_batch_size / 8)

    args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    if not args.resize_size:
        args.resize_size = int(args.image_size * 1.34)

    if not args.test_resize_size:
        args.test_resize_size = args.resize_size

    args.wandb_log = not (args.debugging or args.offline or args.vis_errors)

    return args


def add_common_args():
    parser = argparse.ArgumentParser('Arguments for code: FGIR-ViT')
    # general
    parser.add_argument('--project_name', type=str, default='BackbonePretraining',
                        help='project name for wandb')
    parser.add_argument('--entity', type=str, default=None, help='wandb entity')
    parser.add_argument('--debugging', action='store_true',
                        help='when true disables wandb and exits after a single pass')
    parser.add_argument('--serial', default=0, type=int, help='serial number for run')
    parser.add_argument('--seed', default=0, type=int, help='random seed')
    parser.add_argument('--epochs', type=int, default=50,
                        help='number of training epochs')
    parser.add_argument('--log_freq', type=int,
                        default=100, help='print frequency (iters)')
    parser.add_argument('--save_freq', type=int,
                        default=200, help='save frequency (epochs)')
    parser.add_argument('--results_dir', type=str, default='results_train',
                        help='dir to save models from base_path')
    parser.add_argument('--per_class_acc_results', type=str, default='per_class_acc.csv')
    parser.add_argument('--ind_preds_results', type=str, default='ind_preds.csv')
    return parser


def add_data_args(parser):
    parser.add_argument('--image_size', type=int, default=224, help='image_size')
    parser.add_argument('--batch_size', type=int, default=8, help='batch_size')
    parser.add_argument('--cpu_workers', type=int, default=4, help='num of workers to use')
    parser.add_argument('--pin_memory', action='store_false', help='pin memory for gpu (def: true)')
    # dataset
    parser.add_argument('--shuffle_test', action='store_true',
                        help='if true then shuffles test data')
    parser.add_argument('--dataset_name', default=None, type=str, help='dataset name')
    parser.add_argument('--dataset_root_path', type=str, default=None,
                        help='the root directory for where the data/feature/label files are')
    # folders with images (can be same: those where it's all stored in 'data')
    parser.add_argument('--folder_train', type=str, default='data',
                        help='the directory where images are stored, ex: dataset_root_path/train/')
    parser.add_argument('--folder_val', type=str, default='data',
                        help='the directory where images are stored, ex: dataset_root_path/val/')
    parser.add_argument('--folder_test', type=str, default='data',
                        help='the directory where images are stored, ex: dataset_root_path/test/')
    # df files with img_dir, class_id
    parser.add_argument('--df_train', type=str, default='train.csv',
                        help='the df csv with img_dirs, targets, def: train.csv')
    parser.add_argument('--df_trainval', type=str, default='train_val.csv',
                        help='the df csv with img_dirs, targets, def: train_val.csv')
    parser.add_argument('--df_val', type=str, default='val.csv',
                        help='the df csv with img_dirs, targets, def: val.csv')
    parser.add_argument('--df_test', type=str, default='test.csv',
                        help='the df csv with img_dirs, targets, root/test.csv')
    parser.add_argument('--df_classid_classname', type=str, default='classid_classname.csv',
                        help='the df csv with classnames and class ids, root/classid_classname.csv')
    
    parser.add_argument('--dataset_in_memory', action='store_true',
                        help='')

    # few examples
    parser.add_argument('--img_per_class', type=str, default=None)

    return parser


def add_optim_scheduler_args(parser):
    # optimizer
    parser.add_argument('--opt', default='sgd', type=str,
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--base_lr', type=float, default=None,
                        help='base_lr if using scaling lr (lr = base_lr * bs/256')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate (default: 5e-4)')
    parser.add_argument('--opt_eps', default=1e-8, type=float,
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip_grad', type=float, default=1.0,
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='weight decay (default: 0.0)')
    # fp 16 stability and gradient accumulation
    parser.add_argument('--fp16', action='store_false', help='use fp16 (on by default)')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help='Number of steps to accumulate before backward/update pass.')
    # lr scheduler
    parser.add_argument('--sched', default='cosine', type=str,
                        help='LR scheduler (default: "cosine"')
    parser.add_argument('--t_in_epochs', action='store_true',
                        help='update per epoch (instead of per iter)')
    parser.add_argument('--lr_noise', type=float, nargs='+', default=None,
                        help='learning rate noise on/off epoch percentages')
    parser.add_argument('--lr_noise_pct', type=float, default=0.67,
                        help='learning rate noise limit percent (default: 0.67)')
    parser.add_argument('--lr_noise_std', type=float, default=1.0,
                        help='learning rate noise std-dev (default: 1.0)')
    parser.add_argument('--warmup_lr', type=float, default=1e-6,
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min_lr', type=float, default=1e-5,
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')

    parser.add_argument('--decay_epochs', type=float, default=30,
                        help='epoch interval to decay LR')
    parser.add_argument('--warmup_steps', type=int, default=500,
                        help='steps to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_epochs', type=int, default=2,
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--cooldown_epochs', type=int, default=5,
                        help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
    parser.add_argument('--patience_epochs', type=int, default=10,
                        help='patience epochs for Plateau LR scheduler (default: 10')
    parser.add_argument('--decay_rate', '--dr', type=float, default=0.1,
                        help='LR decay rate (default: 0.1)')
    return parser


def add_model_args(parser):
    # classifier
    parser.add_argument('--dim_pre_classifier', type=int, default=600)
    # frozen backbone
    parser.add_argument('--freeze_backbone', action='store_true')

    return parser


def add_augmentation_args(parser):
    # cropping
    parser.add_argument('--resize_size', type=int, default=None, help='resize_size before cropping')
    parser.add_argument('--test_resize_size', type=int, default=None, help='test resize_size before cropping')
    # flips
    parser.add_argument('--horizontal_flip', action='store_false',
                        help='use horizontal flip when training (on by default)')
    # regularization
    parser.add_argument('--sd', default=0.0, type=float,
                        help='rate of stochastic depth (def: 0.1)')
    parser.add_argument('--ls', action='store_true', help='label smoothing')
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')
    return parser


def parse_train_args(ret_parser=False):
    parser = add_common_args()
    parser.add_argument('--set_seed_all_before_train_loop', action='store_false',
                        help='if true sets random seed (not np) again just before train loop')
    parser.add_argument('--save_images', type=int, default=10000,
                        help='save images every x iterations')
    parser.add_argument('--save_images_wandb', action='store_true')
    parser.add_argument('--save_optimizer', action='store_true',
                        help='include the optimizer state in saved checkpoints')
    parser.add_argument('--train_trainval', action='store_false',
                        help='when true uses trainval for train and evaluates on test \
                        otherwise use train for train and evaluates on val')
    parser.add_argument('--compute_per_class_stats', action='store_false',
                        help='computes per class acc and class deviation')
    parser.add_argument('--test_only', action='store_true',
                        help='when true skips training and evaluates model on test dataloader')
    parser.add_argument('--test_only_bs1', action='store_true',
                        help='same as test_only but forces bs 1 to emulate streaming/on-demand classification')
    parser.add_argument('--offline', action='store_true',
                        help='do not upload results to wandb')
    parser.add_argument('--test_multiple', type=int, default=5,
                        help='test multiple loops (to reduce model loading time influence)')
    parser.add_argument('--vis_errors', action='store_true',
                        help='when true shows prediction errors (turns on test_only by def)')
    parser.add_argument('--vis_errors_save', action='store_true',
                        help='when true saves prediction errors (turns on test_only by def)')
    parser.add_argument('--eval_freq', type=int, default=200, help='eval every x epochs')
    parser.add_argument('--top_k', type=int, default=2, help='for top-k acc metric')
    # models in general
    parser.add_argument('--model_name', type=str, default='hiresnet50.tv_in1k')
    parser.add_argument('--pretrained', action='store_false', help='pretrained model on imagenet')
    parser.add_argument('--ckpt_path', type=str, default=None, help='path to custom pretrained ckpt')
    parser.add_argument('--transfer_learning', action='store_true',
                        help='not load fc layer when using custom ckpt')
    parser.add_argument('--try_fused_attn', action='store_false',
                        help='by def uses pytorch fused attn if available (flashattn)')
    parser = add_data_args(parser)
    parser = add_optim_scheduler_args(parser)
    parser = add_augmentation_args(parser)
    parser = add_model_args(parser)
    parser.add_argument('--cfg', type=str, nargs='+', default=None,
                        help='one or more yaml configs, merged left to right; command-line options win')

    if ret_parser:
        return parser

    args = parser.parse_args()
    adjust_config(parser, args)
    args = add_adjust_common_dependent(args)

    return args


if __name__ == '__main__':
    args = parse_train_args()
    print(args)
