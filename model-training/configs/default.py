"""
Default configuration for AlexNet training on ImageNette.
"""


def get_default_config():
    """
    Get default training configuration.
    
    Returns:
        dict: Configuration dictionary
    """
    config = {
        # Data
        'data_dir': './imagenette2-320',
        'num_classes': 10,
        'augmentation_strength': 'medium',  # 'light', 'medium', 'heavy'
        
        # Training
        'batch_size': 64,
        'epochs': 50,
        'num_workers': 4,
        
        # Optimizer
        'optimizer': 'sgd',
        'learning_rate': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        
        # Learning rate schedule
        'lr_schedule': [20, 35, 45],  # Epochs to decay LR
        'lr_decay': 0.1,  # Multiplicative factor
        
        # Model
        'pretrained': False,
        'freeze_mode': None,  # None, 'features', 'classifier', 'first_layer_only'
        
        # Logging
        'print_freq': 20,
        'log_dir': './logs',
        'checkpoint_dir': './checkpoints',
        'experiment_name': None,  # Auto-generated if None
        
        # Distributed training
        'distributed': False,
        'dist_backend': 'nccl',
        
        # Device
        'device': 'cuda',  # 'cuda' or 'cpu'
    }
    
    return config


def get_cluster_config():
    """
    Get configuration optimized for cluster training with 8 GPUs.
    
    Returns:
        dict: Configuration dictionary
    """
    config = get_default_config()
    
    # Adjust for multi-GPU training
    config.update({
        'batch_size': 256,  # Per GPU
        'num_workers': 8,
        'distributed': True,
        'dist_backend': 'nccl',
    })
    
    return config


def get_transfer_learning_config():
    """
    Get configuration for transfer learning (freeze features, train classifier).
    
    Returns:
        dict: Configuration dictionary
    """
    config = get_default_config()
    
    config.update({
        'pretrained': True,
        'freeze_mode': 'features',
        'learning_rate': 0.001,  # Lower LR for fine-tuning
        'epochs': 30,  # Fewer epochs needed
    })
    
    return config


def get_first_layer_config():
    """
    Get configuration for training only the first convolutional layer.
    
    Returns:
        dict: Configuration dictionary
    """
    config = get_default_config()
    
    config.update({
        'freeze_mode': 'first_layer_only',
        'learning_rate': 0.01,
        'epochs': 50,
    })
    
    return config
