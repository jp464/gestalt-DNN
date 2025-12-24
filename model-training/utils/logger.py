"""
Logging and monitoring utilities.
"""

import os
import json
from datetime import datetime


class Logger:
    """
    Simple logger for training metrics.
    """
    
    def __init__(self, log_dir='./logs', experiment_name=None):
        """
        Initialize logger.
        
        Args:
            log_dir (str): Directory to save logs
            experiment_name (str, optional): Name of experiment
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        if experiment_name is None:
            experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        self.experiment_name = experiment_name
        self.log_file = os.path.join(log_dir, f'{experiment_name}.log')
        self.metrics_file = os.path.join(log_dir, f'{experiment_name}_metrics.json')
        
        self.metrics = []
    
    def log(self, message, print_msg=True):
        """
        Log a message.
        
        Args:
            message (str): Message to log
            print_msg (bool): Whether to print to console
        """
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f'[{timestamp}] {message}'
        
        if print_msg:
            print(log_entry)
        
        with open(self.log_file, 'a') as f:
            f.write(log_entry + '\n')
    
    def log_metrics(self, epoch, metrics_dict):
        """
        Log metrics for an epoch.
        
        Args:
            epoch (int): Epoch number
            metrics_dict (dict): Dictionary of metrics
        """
        entry = {'epoch': epoch, **metrics_dict}
        self.metrics.append(entry)
        
        # Save to JSON file
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def get_metrics(self):
        """
        Get all logged metrics.
        
        Returns:
            list: List of metric dictionaries
        """
        return self.metrics


def print_config(config, title="Configuration"):
    """
    Print configuration in a formatted way.
    
    Args:
        config (dict): Configuration dictionary
        title (str): Title for the configuration
    """
    print("\n" + "="*70)
    print(title)
    print("="*70)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("="*70 + "\n")


def format_time(seconds):
    """
    Format seconds into human-readable time.
    
    Args:
        seconds (float): Time in seconds
    
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"
