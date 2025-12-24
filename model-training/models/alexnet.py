"""
Model creation and manipulation utilities.
"""

import torch.nn as nn
from torchvision import models


def create_alexnet(num_classes=10, pretrained=False):
    """
    Create AlexNet model.
    
    Args:
        num_classes (int): Number of output classes
        pretrained (bool): Whether to load pretrained weights
    
    Returns:
        nn.Module: AlexNet model
    """
    model = models.alexnet(pretrained=pretrained, num_classes=num_classes)
    return model


def freeze_all_layers(model):
    """
    Freeze all parameters in the model.
    
    Args:
        model (nn.Module): Model to freeze
    
    Returns:
        nn.Module: Model with all parameters frozen
    """
    for param in model.parameters():
        param.requires_grad = False
    return model


def unfreeze_all_layers(model):
    """
    Unfreeze all parameters in the model.
    
    Args:
        model (nn.Module): Model to unfreeze
    
    Returns:
        nn.Module: Model with all parameters unfrozen
    """
    for param in model.parameters():
        param.requires_grad = True
    return model


def freeze_layer(model, layer_name):
    """
    Freeze a specific layer or module.
    
    Args:
        model (nn.Module): Model containing the layer
        layer_name (str): Name of layer to freeze (e.g., 'features.0', 'classifier')
    
    Returns:
        nn.Module: Model with specified layer frozen
    """
    # Navigate to the layer
    layer = model
    for attr in layer_name.split('.'):
        layer = getattr(layer, attr)
    
    # Freeze parameters
    for param in layer.parameters():
        param.requires_grad = False
    
    return model


def unfreeze_layer(model, layer_name):
    """
    Unfreeze a specific layer or module.
    
    Args:
        model (nn.Module): Model containing the layer
        layer_name (str): Name of layer to unfreeze
    
    Returns:
        nn.Module: Model with specified layer unfrozen
    """
    # Navigate to the layer
    layer = model
    for attr in layer_name.split('.'):
        layer = getattr(layer, attr)
    
    # Unfreeze parameters
    for param in layer.parameters():
        param.requires_grad = True
    
    return model


def freeze_features(model):
    """
    Freeze all convolutional feature layers.
    
    Args:
        model (nn.Module): AlexNet model
    
    Returns:
        nn.Module: Model with features frozen
    """
    for param in model.features.parameters():
        param.requires_grad = False
    return model


def freeze_classifier(model):
    """
    Freeze the classifier (fully connected) layers.
    
    Args:
        model (nn.Module): AlexNet model
    
    Returns:
        nn.Module: Model with classifier frozen
    """
    for param in model.classifier.parameters():
        param.requires_grad = False
    return model


def freeze_all_except_first_conv(model):
    """
    Freeze all layers except the first convolutional layer.
    
    Args:
        model (nn.Module): AlexNet model
    
    Returns:
        nn.Module: Model with only first conv layer trainable
    """
    # Freeze everything
    freeze_all_layers(model)
    
    # Unfreeze only first conv layer (features[0])
    for param in model.features[0].parameters():
        param.requires_grad = True
    
    return model


def freeze_all_except_classifier(model):
    """
    Freeze all layers except the classifier (for transfer learning).
    
    Args:
        model (nn.Module): AlexNet model
    
    Returns:
        nn.Module: Model with only classifier trainable
    """
    # Freeze features
    freeze_features(model)
    
    # Classifier is already unfrozen by default
    return model


def get_trainable_parameters(model):
    """
    Get list of parameters that require gradients.
    
    Args:
        model (nn.Module): Model to check
    
    Returns:
        list: List of parameters that require gradients
    """
    return [p for p in model.parameters() if p.requires_grad]


def print_model_structure(model, verbose=True):
    """
    Print model structure with trainable/frozen status.
    
    Args:
        model (nn.Module): Model to analyze
        verbose (bool): Whether to print detailed information
    
    Returns:
        dict: Statistics about trainable/frozen parameters
    """
    trainable_params = 0
    frozen_params = 0
    
    print("\n" + "="*70)
    print("MODEL STRUCTURE AND FREEZING STATUS")
    print("="*70)
    
    if verbose:
        print("\nFEATURES (Convolutional Layers):")
        for idx, layer in enumerate(model.features):
            if isinstance(layer, nn.Conv2d):
                status = "TRAINABLE ✓" if list(layer.parameters())[0].requires_grad else "FROZEN ✗"
                num_params = sum(p.numel() for p in layer.parameters())
                print(f"  features[{idx}] {layer.__class__.__name__}: {status} ({num_params:,} params)")
                
                if list(layer.parameters())[0].requires_grad:
                    trainable_params += num_params
                else:
                    frozen_params += num_params
        
        print("\nCLASSIFIER (Fully Connected Layers):")
        for idx, layer in enumerate(model.classifier):
            if isinstance(layer, nn.Linear):
                status = "TRAINABLE ✓" if list(layer.parameters())[0].requires_grad else "FROZEN ✗"
                num_params = sum(p.numel() for p in layer.parameters())
                print(f"  classifier[{idx}] {layer.__class__.__name__}: {status} ({num_params:,} params)")
                
                if list(layer.parameters())[0].requires_grad:
                    trainable_params += num_params
                else:
                    frozen_params += num_params
    else:
        # Just count parameters
        for param in model.parameters():
            num = param.numel()
            if param.requires_grad:
                trainable_params += num
            else:
                frozen_params += num
    
    total_params = trainable_params + frozen_params
    
    print("\n" + "="*70)
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")
    print(f"Total parameters: {total_params:,}")
    if total_params > 0:
        print(f"Percentage trainable: {100 * trainable_params / total_params:.2f}%")
    print("="*70 + "\n")
    
    return {
        'trainable': trainable_params,
        'frozen': frozen_params,
        'total': total_params,
        'percentage_trainable': 100 * trainable_params / total_params if total_params > 0 else 0
    }
