"""Configuration presets for different training scenarios."""

from .default import (
    get_default_config,
    get_cluster_config,
    get_transfer_learning_config,
    get_first_layer_config
)

__all__ = [
    'get_default_config',
    'get_cluster_config',
    'get_transfer_learning_config',
    'get_first_layer_config'
]
