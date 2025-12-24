"""
Distributed training utilities.
"""

import os
import torch
import torch.distributed as dist


def setup_distributed(backend='nccl', init_method='env://'):
    """
    Initialize distributed training.
    
    Args:
        backend (str): Distributed backend ('nccl', 'gloo', 'mpi')
        init_method (str): Initialization method
    
    Returns:
        tuple: (rank, world_size, local_rank)
    """
    if 'WORLD_SIZE' in os.environ:
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ.get('RANK', 0))
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            world_size=world_size,
            rank=rank
        )
        
        return rank, world_size, local_rank
    else:
        # Not running in distributed mode
        return 0, 1, 0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank=None):
    """
    Check if this is the main process (rank 0).
    
    Args:
        rank (int, optional): Process rank. If None, checks RANK env var.
    
    Returns:
        bool: True if main process
    """
    if rank is None:
        rank = int(os.environ.get('RANK', 0))
    return rank == 0


def barrier():
    """Synchronization barrier for distributed training."""
    if dist.is_initialized():
        dist.barrier()


def get_device(local_rank=None, use_cuda=True):
    """
    Get the appropriate device for training.
    
    Args:
        local_rank (int, optional): Local rank for distributed training
        use_cuda (bool): Whether to use CUDA if available
    
    Returns:
        torch.device: Device to use
    """
    if use_cuda and torch.cuda.is_available():
        if local_rank is not None:
            torch.cuda.set_device(local_rank)
            device = torch.device(f'cuda:{local_rank}')
        else:
            device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    return device
