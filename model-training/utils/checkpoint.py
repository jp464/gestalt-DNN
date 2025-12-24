"""
Checkpoint saving and loading utilities.
"""

import os
import torch


def save_checkpoint(state, filename='checkpoint.pth', save_dir='./checkpoints'):
    """
    Save checkpoint to disk.
    
    Args:
        state (dict): State dictionary containing model, optimizer, etc.
        filename (str): Filename for the checkpoint
        save_dir (str): Directory to save checkpoint
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    torch.save(state, filepath)
    return filepath


def load_checkpoint(filepath, model, optimizer=None, device='cpu'):
    """
    Load checkpoint from disk.
    
    Args:
        filepath (str): Path to checkpoint file
        model (nn.Module): Model to load state into
        optimizer (torch.optim.Optimizer, optional): Optimizer to load state into
        device (str or torch.device): Device to load checkpoint to
    
    Returns:
        dict: Checkpoint state dictionary
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found at {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def get_model_state_dict(model):
    """
    Get model state dict, handling DDP wrapper if present.
    
    Args:
        model (nn.Module): Model (possibly wrapped in DDP)
    
    Returns:
        dict: Model state dictionary
    """
    if hasattr(model, 'module'):
        # Model is wrapped in DataParallel or DistributedDataParallel
        return model.module.state_dict()
    else:
        return model.state_dict()


def create_checkpoint(model, optimizer, epoch, best_acc, val_acc=None, **kwargs):
    """
    Create a checkpoint dictionary.
    
    Args:
        model (nn.Module): Model
        optimizer (torch.optim.Optimizer): Optimizer
        epoch (int): Current epoch
        best_acc (float): Best validation accuracy so far
        val_acc (float, optional): Current validation accuracy
        **kwargs: Additional items to save in checkpoint
    
    Returns:
        dict: Checkpoint dictionary
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': get_model_state_dict(model),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
    }
    
    if val_acc is not None:
        checkpoint['val_acc'] = val_acc
    
    # Add any additional items
    checkpoint.update(kwargs)
    
    return checkpoint
