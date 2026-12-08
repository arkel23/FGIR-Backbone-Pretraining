import torch.utils.data as data

from .datasets import get_set
from .build_transform import build_transform


def build_dataloaders(args):
    train_loader = get_loader(args, 'train')
    val_loader = get_loader(args, 'val')
    test_loader = get_loader(args, 'test')
    return train_loader, val_loader, test_loader


def get_loader(args, split):
    transform = build_transform(args=args, split=split)
    ds = get_set(args, split, transform)

    if split == 'train':
        shuffle = True
        drop_last = True
    elif args.shuffle_test:
        shuffle = True
        drop_last = False
    else:
        shuffle = False
        drop_last = False

    data_loader = data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.cpu_workers,
        drop_last=drop_last, pin_memory=args.pin_memory)
    return data_loader
