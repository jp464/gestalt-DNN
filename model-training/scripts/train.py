#!/usr/bin/env python
"""
Main training script for AlexNet on ImageNette.

Example usage:
    # Single GPU
    python train.py
    
    # With custom config
    python train.py --batch-size 128 --epochs 100
    
    # Transfer learning
    python train.py --pretrained --freeze-mode features
    
    # Train only first layer
    python train.py --freeze-mode first_layer_only
"""

import sys
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import download_imagenette, get_dataloaders
from models import (
    create_alexnet, 
    get_trainable_parameters, 
    print_model_structure,
    freeze_features,
    freeze_all_except_first_conv,
    freeze_all_except_classifier
)
from training import Trainer, LRScheduler
from utils import (
    save_checkpoint, 
    create_checkpoint,
    Logger, 
    print_config,
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_device
)
from configs import get_default_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train AlexNet on ImageNette')
    
    # Data
    parser.add_argument('--data-dir', type=str, default='./imagenette2-320',
                       help='Path to ImageNette dataset')
    parser.add_argument('--num-classes', type=int, default=10,
                       help='Number of classes')
    
    # Training
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size per GPU')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Optimizer
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                       help='Weight decay')
    
    # Model
    parser.add_argument('--pretrained', action='store_true',
                       help='Use pretrained weights')
    parser.add_argument('--freeze-mode', type=str, default=None,
                       choices=['features', 'classifier', 'first_layer_only'],
                       help='Which layers to freeze')
    
    # Logging
    parser.add_argument('--print-freq', type=int, default=20,
                       help='Print frequency')
    parser.add_argument('--log-dir', type=str, default='./logs',
                       help='Directory for logs')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory for checkpoints')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Name for this experiment')
    
    # Distributed
    parser.add_argument('--distributed', action='store_true',
                       help='Use distributed training')
    parser.add_argument('--dist-backend', type=str, default='nccl',
                       help='Distributed backend')
    
    return parser.parse_args()


def apply_freeze_mode(model, freeze_mode):
    """
    Apply freezing mode to model.
    
    Args:
        model (nn.Module): Model to freeze
        freeze_mode (str): Freezing mode
    
    Returns:
        nn.Module: Model with freezing applied
    """
    if freeze_mode == 'features':
        freeze_features(model)
    elif freeze_mode == 'classifier':
        freeze_all_except_classifier(model)
    elif freeze_mode == 'first_layer_only':
        freeze_all_except_first_conv(model)
    
    return model


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup distributed training if requested
    rank, world_size, local_rank = 0, 1, 0
    if args.distributed:
        rank, world_size, local_rank = setup_distributed(backend=args.dist_backend)
    
    # Get device
    device = get_device(local_rank if args.distributed else None)
    
    # Only print from main process
    is_main = is_main_process(rank)
    
    if is_main:
        print_config(vars(args), "Training Configuration")
        print(f"Using device: {device}")
        print(f"World size: {world_size}\n")
    
    # Download dataset
    data_dir = download_imagenette(args.data_dir, rank=rank)
    
    # Create data loaders
    if is_main:
        print("Loading ImageNette dataset...")
    
    train_loader, val_loader, train_sampler = get_dataloaders(
        data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=args.distributed,
        world_size=world_size,
        rank=rank
    )
    
    if is_main:
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Effective batch size: {args.batch_size * world_size}\n")
    
    # Create model
    if is_main:
        print("Creating AlexNet model...")
    
    model = create_alexnet(num_classes=args.num_classes, pretrained=args.pretrained)
    
    # Apply freezing if requested
    if args.freeze_mode:
        model = apply_freeze_mode(model, args.freeze_mode)
    
    # Print model structure
    if is_main:
        print_model_structure(model, verbose=True)
    
    # Move model to device
    model = model.to(device)
    
    # Wrap with DDP if distributed
    if args.distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if device.type == 'cuda' else None)
    
    # Create optimizer (only for trainable parameters)
    trainable_params = get_trainable_parameters(model)
    optimizer = optim.SGD(
        trainable_params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        print_freq=args.print_freq,
        rank=rank,
        distributed=args.distributed
    )
    
    # Create LR scheduler
    lr_scheduler = LRScheduler(
        optimizer=optimizer,
        milestones=[20, 35, 45],
        gamma=0.1,
        rank=rank
    )
    
    # Create logger
    logger = None
    if is_main:
        logger = Logger(log_dir=args.log_dir, experiment_name=args.experiment_name)
        logger.log("Starting training...")
    
    # Training loop
    if is_main:
        print("\nStarting training...\n")
    
    for epoch in range(1, args.epochs + 1):
        # Set epoch for distributed sampler
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        # Update learning rate
        lr_scheduler.step(epoch)
        
        # Train
        train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
        
        # Validate
        val_loss, val_acc, val_top5_acc = trainer.validate(val_loader)
        
        # Log metrics
        if is_main and logger:
            logger.log_metrics(epoch, {
                'train_loss': train_loss,
                'train_acc': train_acc.item() if torch.is_tensor(train_acc) else train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc.item() if torch.is_tensor(val_acc) else val_acc,
                'val_top5_acc': val_top5_acc.item() if torch.is_tensor(val_top5_acc) else val_top5_acc,
                'lr': lr_scheduler.get_lr()
            })
        
        # Save checkpoints (only main process)
        if is_main:
            # Create checkpoint
            checkpoint = create_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_acc=trainer.best_acc,
                val_acc=val_acc
            )
            
            # Save latest checkpoint
            save_checkpoint(checkpoint, 'latest.pth', args.checkpoint_dir)
            
            # Save best checkpoint
            if trainer.update_best_acc(val_acc):
                save_checkpoint(checkpoint, 'best.pth', args.checkpoint_dir)
                print(f'Saved best model with accuracy: {trainer.best_acc:.4f}\n')
    
    # Final summary
    if is_main:
        print(f"\nTraining complete!")
        print(f"Best validation accuracy: {trainer.best_acc:.4f}")
        logger.log(f"Training complete! Best validation accuracy: {trainer.best_acc:.4f}")
    
    # Cleanup distributed
    if args.distributed:
        cleanup_distributed()


if __name__ == '__main__':
    main()
