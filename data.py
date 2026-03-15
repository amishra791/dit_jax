import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import numpy as np

def normalize_img(img_batch):
    """
    normalizes from [0, 1] -> [-1, 1]
    
    :param img_batch: Batch of images
    """
    return 2 * img_batch - 1

def denormalize_img(img_batch):
    """
    (de)-normalizes from [-1, 1] -> [0, 1]
    
    :param img_batch: Batch of images
    """
    return (img_batch + 1) / 2


class PermuteChannels:
    def __init__(self, permutation: tuple):
        self.permutation = permutation

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.permute(tensor, self.permutation)


def get_dataset(dataset: str, num_samples: int | None = None) -> torch.utils.data.Dataset:
    transform_pipeline = transforms.Compose([
        transforms.ToTensor(),
        # Channel last
        PermuteChannels((1, 2, 0))
    ])
    if dataset == 'mnist':
        d = torchvision.datasets.MNIST('./datasets', train=True, download=True, transform=transform_pipeline)
    elif dataset == 'cifar10':
        d = torchvision.datasets.CIFAR10('./datasets', train=True, download=True, transform=transform_pipeline)
    elif dataset == 'celeba':
        transform_pipeline = transforms.Compose([
            transforms.ToTensor(),
            # need to resize to 256x256 from 218x178 to support diffusion on VAE latents
            transforms.Resize((256, 256)),
            # Channel last
            PermuteChannels((1, 2, 0))
        ])
        d = torchvision.datasets.CelebA('./datasets', split='train', download=True, transform=transform_pipeline)
    elif dataset == 'imagenet':
        transform_pipeline = transforms.Compose([
            transforms.ToTensor(),
            # need to resize to 256x256 from 218x178 to support diffusion on VAE latents
            transforms.Resize((256, 256)),
            # Channel last
            PermuteChannels((1, 2, 0))
        ])
        d = ImageFolder(
            root="~/gcs/ILSVRC/Data/CLS-LOC/train",
            transform=transform_pipeline
        )
    else:
        raise NotImplementedError(f"Dataset {dataset} not implemented.") 
    
    if num_samples is None: 
        return d
    
    assert 0 <= num_samples <= len(d)

    indices = np.random.choice(len(d), num_samples, replace=False)
    return torch.utils.data.Subset(d, indices)

def get_dataloader(dataset: str, batch_size: int, 
                   num_samples: int | None = None,
                   shuffle: bool = True) -> torch.utils.data.DataLoader:
    data = get_dataset(dataset, num_samples)
    return torch.utils.data.DataLoader(data, 
                                       batch_size=batch_size, 
                                       shuffle=shuffle)