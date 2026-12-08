from torchvision import transforms
from torchvision.transforms import InterpolationMode
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


BICUBIC = InterpolationMode.BICUBIC


def standard_transform(args, is_train):
    image_size = args.image_size
    resize_size = args.resize_size
    test_resize_size = args.test_resize_size

    t = []

    if is_train:
        t.append(transforms.Resize(
            (resize_size, resize_size),
            interpolation=BICUBIC))
        t.append(transforms.RandomCrop(image_size))

        if args.horizontal_flip:
            t.append(transforms.RandomHorizontalFlip())
    else:
        t.append(transforms.Resize(
            (test_resize_size, test_resize_size),
            interpolation=BICUBIC))
        t.append(transforms.CenterCrop(image_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD))

    transform = transforms.Compose(t)
    print(transform)
    return transform


def build_transform(args, split):
    is_train = True if split == 'train' else False

    transform = standard_transform(args, is_train)

    return transform
