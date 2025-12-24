"""
Data loading utilities for ImageNette dataset.
"""

import os
import urllib.request
import tarfile
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms


def download_imagenette(data_dir='./imagenette2-320', rank=0):
    """
    Download ImageNette dataset if not already present.
    
    Args:
        data_dir (str): Directory to download/store dataset
        rank (int): Process rank (only rank 0 downloads in distributed setting)
    
    Returns:
        str: Path to dataset directory
    """
    if rank == 0:
        if os.path.exists(data_dir):
            print(f"ImageNette dataset already exists at {data_dir}")
            return data_dir
        
        print("Downloading ImageNette dataset...")
        url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
        filename = "imagenette2-320.tgz"
        
        # Download
        urllib.request.urlretrieve(url, filename)
        print("Download complete. Extracting...")
        
        # Extract
        with tarfile.open(filename, 'r:gz') as tar:
            tar.extractall('.')
        
        # Clean up
        os.remove(filename)
        print(f"ImageNette dataset ready at {data_dir}")
    
    return data_dir


def get_transforms(train=True, augmentation_strength='medium'):
    """
    Get data transforms for training or validation.
    
    Args:
        train (bool): Whether to get training transforms (with augmentation)
        augmentation_strength (str): 'light', 'medium', or 'heavy'
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    if train:
        # Augmentation parameters based on strength
        aug_params = {
            'light': {'brightness': 0.05, 'contrast': 0.05, 'saturation': 0.05},
            'medium': {'brightness': 0.1, 'contrast': 0.1, 'saturation': 0.1},
            'heavy': {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.1}
        }
        params = aug_params.get(augmentation_strength, aug_params['medium'])
        
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(**params),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    return transform


def get_dataloaders(data_dir, batch_size, num_workers=4, 
                   augmentation_strength='medium', distributed=False,
                   world_size=1, rank=0):
    """
    Create training and validation data loaders.
    
    Args:
        data_dir (str): Path to dataset directory
        batch_size (int): Batch size per GPU/process
        num_workers (int): Number of data loading workers
        augmentation_strength (str): Augmentation strength for training
        distributed (bool): Whether to use distributed sampling
        world_size (int): Number of distributed processes
        rank (int): Current process rank
    
    Returns:
        tuple: (train_loader, val_loader, train_sampler)
    """
    # Get transforms
    train_transform = get_transforms(train=True, augmentation_strength=augmentation_strength)
    val_transform = get_transforms(train=False)
    
    # Load datasets
    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'train'),
        transform=train_transform
    )
    
    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'val'),
        transform=val_transform
    )
    
    # Create samplers for distributed training
    train_sampler = None
    val_sampler = None
    
    if distributed and world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # For stable batch norm
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_sampler
