"""
Training and validation utilities.
"""

import time
import torch
import torch.nn as nn
import torch.distributed as dist


class Trainer:
    """
    Handles training and validation of models.
    """
    
    def __init__(self, model, criterion, optimizer, device, 
                 print_freq=20, rank=0, distributed=False):
        """
        Initialize Trainer.
        
        Args:
            model (nn.Module): Model to train
            criterion (nn.Module): Loss function
            optimizer (torch.optim.Optimizer): Optimizer
            device (torch.device): Device to train on
            print_freq (int): How often to print training stats
            rank (int): Process rank (for distributed training)
            distributed (bool): Whether using distributed training
        """
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.print_freq = print_freq
        self.rank = rank
        self.distributed = distributed
        
        self.best_acc = 0.0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_top5_acc': []
        }
    
    def train_epoch(self, train_loader, epoch):
        """
        Train for one epoch.
        
        Args:
            train_loader (DataLoader): Training data loader
            epoch (int): Current epoch number
        
        Returns:
            tuple: (epoch_loss, epoch_accuracy)
        """
        self.model.train()
        running_loss = 0.0
        running_corrects = 0
        
        start_time = time.time()
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            # Print progress
            if self.rank == 0 and i % self.print_freq == 0:
                print(f'Epoch [{epoch}][{i}/{len(train_loader)}]\t'
                      f'Loss: {loss.item():.4f}')
        
        # Calculate epoch statistics
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        epoch_time = time.time() - start_time
        
        if self.rank == 0:
            print(f'Train Epoch {epoch}: Loss: {epoch_loss:.4f}, '
                  f'Acc: {epoch_acc:.4f}, Time: {epoch_time:.2f}s')
        
        # Store in history
        self.history['train_loss'].append(epoch_loss)
        self.history['train_acc'].append(epoch_acc.item())
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        """
        Validate the model.
        
        Args:
            val_loader (DataLoader): Validation data loader
        
        Returns:
            tuple: (val_loss, val_acc, val_top5_acc)
        """
        self.model.eval()
        running_loss = 0.0
        running_corrects = 0
        running_top5_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                # Top-1 accuracy
                _, preds = torch.max(outputs, 1)
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Top-5 accuracy
                _, top5_preds = outputs.topk(5, 1, True, True)
                top5_preds = top5_preds.t()
                correct = top5_preds.eq(labels.view(1, -1).expand_as(top5_preds))
                running_top5_corrects += correct[:5].reshape(-1).float().sum(0)
        
        # Aggregate results across GPUs if distributed
        if self.distributed and dist.is_initialized():
            metrics = torch.tensor([running_loss, running_corrects, running_top5_corrects], 
                                  device=self.device)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            running_loss, running_corrects, running_top5_corrects = metrics.cpu().numpy()
        
        # Calculate metrics
        total_samples = len(val_loader.dataset)
        val_loss = running_loss / total_samples
        val_acc = running_corrects / total_samples
        val_top5_acc = running_top5_corrects / total_samples
        
        if self.rank == 0:
            print(f'Validation: Loss: {val_loss:.4f}, '
                  f'Top-1 Acc: {val_acc:.4f}, Top-5 Acc: {val_top5_acc:.4f}')
        
        # Store in history
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc if isinstance(val_acc, float) else val_acc.item())
        self.history['val_top5_acc'].append(val_top5_acc if isinstance(val_top5_acc, float) else val_top5_acc.item())
        
        return val_loss, val_acc, val_top5_acc
    
    def update_best_acc(self, val_acc):
        """
        Update best validation accuracy.
        
        Args:
            val_acc (float): Current validation accuracy
        
        Returns:
            bool: Whether this is a new best accuracy
        """
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            return True
        return False
    
    def get_history(self):
        """
        Get training history.
        
        Returns:
            dict: Training history
        """
        return self.history


class LRScheduler:
    """
    Learning rate scheduler with step decay.
    """
    
    def __init__(self, optimizer, milestones, gamma=0.1, rank=0):
        """
        Initialize LR scheduler.
        
        Args:
            optimizer (torch.optim.Optimizer): Optimizer
            milestones (list): Epochs at which to decay learning rate
            gamma (float): Multiplicative factor for LR decay
            rank (int): Process rank (for distributed training)
        """
        self.optimizer = optimizer
        self.milestones = milestones
        self.gamma = gamma
        self.rank = rank
    
    def step(self, epoch):
        """
        Update learning rate if at a milestone.
        
        Args:
            epoch (int): Current epoch
        """
        if epoch in self.milestones:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.gamma
                if self.rank == 0:
                    print(f'Learning rate decayed to {param_group["lr"]:.6f}')
    
    def get_lr(self):
        """
        Get current learning rate.
        
        Returns:
            float: Current learning rate
        """
        return self.optimizer.param_groups[0]['lr']
