"""
run_experiments.py

Main entry point to run gradient flow experiments
"""
import argparse
import os
import traceback
# Configure WANDB_DIR to save logs in results/ instead of current dir
# This prevents the 'wandb' folder from shadowing the library import
os.environ['WANDB_DIR'] = os.path.abspath('./results')
os.makedirs(os.environ['WANDB_DIR'], exist_ok=True)

import torch
import yaml
from pathlib import Path
from src.models.preact_resnet import PreActResNet
from src.models.plain_cnn import PlainCNN
from src.train.trainer import train_model

def parse_alpha_value(alpha_str):
    """
    Parse alpha value from string suffix.
    
    Rules:
    1. If string contains '.', parse as float.
    2. If integer, divide by 100.0 (Standard Fixed Point 2 format).
       e.g., '125' -> 1.25, '010' -> 0.10
    """
    if '.' in alpha_str:
        return float(alpha_str)
    
    return int(alpha_str) / 100.0

def get_model(arch, num_blocks, skip_weight, skip_weight_schedule=None):
    """
    Factory function to create model
    
    Args:
        arch: 'plain' or 'resnet'
        num_blocks: total number of residual blocks
        skip_weight: uniform skip weight value (or 'learned' for LayerScale)
        skip_weight_schedule: optional function(block_idx, num_blocks) -> alpha
    """
    # Map total blocks to block_counts
    # ResNet-20: 9 blocks -> [3, 3, 3]
    # ResNet-32: 15 blocks -> [5, 5, 5]
    # ResNet-56: 27 blocks -> [9, 9, 9]
    # ResNet-110: 54 blocks -> [18, 18, 18]
    # General: [L/3, L/3, L/3]
    
    n = num_blocks // 3
    block_counts = [n, n, n]
    
    if arch == 'plain':
        return PlainCNN(block_counts=block_counts, num_classes=10)
    elif arch == 'resnet':
        return PreActResNet(
            block_counts=block_counts, 
            skip_weight=skip_weight, 
            skip_weight_schedule=skip_weight_schedule,
            num_classes=10
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")

def get_experiment_config(exp_id):
    """
    Map experiment ID to configuration
    """
    config = {
        'name': exp_id,
        'epochs': 200,
        'batch_size': 128,
        'lr': 0.1,
        'momentum': 0.9,
        'weight_decay': 5e-4
    }
    
    # Parse ID
    # Patterns:
    # P-20: Plain, ResNet-20 (9 blocks)
    # R-20-1: ResNet, ResNet-20, alpha=1.0
    # E27-010: Sweep, 27 blocks, alpha=0.1
    # V-21: Validation, 21 blocks, ... (need manual mapping)
    
    if exp_id.startswith('P-'):
        # Plain Network
        # P-20 -> 20 layers -> 9 blocks
        # Mapping: 20->9, 32->15, 56->27, 110->54
        layer_map = {'20': 9, '32': 15, '56': 27, '110': 54}
        parts = exp_id.split('-')
        layers = parts[1]
        blocks = layer_map.get(layers)
        
        if blocks is None:
             raise ValueError(f"Unknown plain network: {exp_id}")
             
        config['architecture'] = 'plain'
        config['num_blocks'] = blocks
        config['skip_weight'] = 0.0 # Irrelevant for plain but good for logging
        
    elif exp_id.startswith('R-'):
        # Standard ResNet
        # R-20-1
        parts = exp_id.split('-')
        layers = parts[1]
        alpha = float(parts[2])
        
        layer_map = {'20': 9, '32': 15, '56': 27, '110': 54}
        blocks = layer_map.get(layers)
        
        config['architecture'] = 'resnet'
        config['num_blocks'] = blocks
        config['skip_weight'] = alpha
        
    elif exp_id.startswith('E'):
        # Sweep
        # E27-010 -> blocks=27, alpha=0.10
        # E9-125 -> blocks=9, alpha=1.25
        # Format: E{blocks}-{alpha*100}
        
        # Extract blocks
        rest = exp_id[1:] # 27-010
        parts = rest.split('-')
        blocks = int(parts[0])
        alpha_str = parts[1]
        
        # Convert alpha (010 -> 0.1, 125 -> 1.25, 050 -> 0.5)
        # Convert alpha (010 -> 0.1, 125 -> 1.25, 050 -> 0.5)
        # Consistent rule: integer / 100.0
        alpha = parse_alpha_value(alpha_str)
        
        config['architecture'] = 'resnet'
        config['num_blocks'] = blocks
        config['skip_weight'] = alpha
        
    elif exp_id.startswith('V-'):
        # Validation: V-21, V-42
        # Expected formats: V-21-0.16, V-21-0.218 OR V-21-16 (0.16), V-21-22 (0.22)
        
        parts = exp_id.split('-')
        if len(parts) >= 3:
            blocks = int(parts[1])
            alpha_str = parts[2]
            
            # Use unified parsing logic
            alpha = parse_alpha_value(alpha_str)
            
            config['architecture'] = 'resnet'
            config['num_blocks'] = blocks
            config['skip_weight'] = alpha
        else:
             raise ValueError(f"For validation phase, please specify alpha: e.g., V-21-0.218")

    elif exp_id.startswith('B') or exp_id.startswith('S'):
        # Phase 4: Schedules
        # Format: S1-27, B3-54
        parts = exp_id.split('-')
        config_type = parts[0] # S1, B3
        blocks = int(parts[1])
        
        config['architecture'] = 'resnet'
        config['num_blocks'] = blocks
        
        # B1: Uniform optimal (1/sqrt(L))
        if config_type == 'B1':
            config['skip_weight'] = 1.0 / (blocks ** 0.5)
            
        # B2: Standard (1.0)
        elif config_type == 'B2':
            config['skip_weight'] = 1.0
            
        # B3: Learned (LayerScale)
        elif config_type == 'B3':
            config['skip_weight'] = 'learned'
            
        # S1: Linear increase
        elif config_type == 'S1':
            config['skip_weight_schedule'] = 'linear_increase'
            config['skip_weight'] = 0.0 # Placeholder
            
        # S2: Linear decrease
        elif config_type == 'S2':
            config['skip_weight_schedule'] = 'linear_decrease'
            config['skip_weight'] = 0.0
            
        # S3: U-shaped
        elif config_type == 'S3':
            config['skip_weight_schedule'] = 'u_shaped'
            config['skip_weight'] = 0.0
            
        # S4: Exponential decay
        elif config_type == 'S4':
            config['skip_weight_schedule'] = 'exponential_decay'
            config['skip_weight'] = 0.0
            
        # S5: Inverse depth scaling
        elif config_type == 'S5':
            config['skip_weight_schedule'] = 'inverse_depth'
            config['skip_weight'] = 0.0
            
    else:
        raise ValueError(f"Unknown experiment ID format: {exp_id}")
        
    return config

def get_schedule_function(schedule_name):
    """
    Return a schedule function: f(block_idx, num_blocks) -> alpha
    """
    if not schedule_name:
        return None
        
    if schedule_name == 'linear_increase':
        # 0.1 to 2.0
        return lambda i, L: 0.1 + (2.0 - 0.1) * (i / max(1, L-1))
        
    elif schedule_name == 'linear_decrease':
        # 2.0 to 0.1
        return lambda i, L: 2.0 - (2.0 - 0.1) * (i / max(1, L-1))
        
    elif schedule_name == 'u_shaped':
        # High at ends, low in middle
        def u_shape(i, L):
            x = i / max(1, L-1) # 0 to 1
            # Parabola centered at 0.5
            return 2.0 * (2*(x - 0.5))**2 + 0.1
        return u_shape
        
    elif schedule_name == 'exponential_decay':
        # 2.0 * exp(-kx)
        return lambda i, L: 2.0 * (0.1/2.0)**(i / max(1, L-1))
        
    elif schedule_name == 'inverse_depth':
        # 1 / sqrt(L - i)
        return lambda i, L: 1.0 / ((L - i)**0.5)
        
    else:
        raise ValueError(f"Unknown schedule: {schedule_name}")

def run_experiment(exp_id, device='cuda', epochs=None):
    print(f"Running experiment: {exp_id}")
    
    try:
        config = get_experiment_config(exp_id)
        
        if epochs:
            config['epochs'] = int(epochs)
            print(f"Overriding epochs to {epochs}")
        
        print(f"Configuration: {config}")
        
        # Resolve schedule if present
        schedule_fn = None
        # Note: configs/schedules.yaml logic is handled in run_experiments_from_config
        # But for consistency, if 'skip_weight_schedule' was ever in config from get_experiment_config
        
        # Create model
        skip_val = config['skip_weight']
        
        schedule_fn = None
        # If we had schedule logic here:
        # if 'schedule' in config...
        
        model = get_model(
            config['architecture'], 
            config['num_blocks'], 
            skip_val,
            skip_weight_schedule=schedule_fn
        )
        
        model = model.to(device)
        
        # Train
        train_model(
            model, 
            config, 
            device=device,
            save_dir='./results'
        )

    except Exception as e:
        print(f"Error parse/train {exp_id}: {e}")
        traceback.print_exc()
        return

def load_config_from_yaml(config_path):
    """
    Load experiment configuration from YAML file
    
    Args:
        config_path: path to YAML config file
        
    Returns:
        dict with 'common' settings and 'experiments' list
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def run_experiments_from_config(config_path, device='cuda', epochs_override=None, list_only=False):
    """
    Run all experiments defined in a YAML config file
    
    Args:
        config_path: path to YAML config file
        device: device to run on
        epochs_override: override epochs from config
        list_only: if True, only list experiments without running
    """
    config = load_config_from_yaml(config_path)
    
    common = config.get('common', {})
    experiments = config.get('experiments', [])
    
    print(f"=" * 70)
    print(f"Config: {config_path}")
    print(f"Total experiments: {len(experiments)}")
    print(f"=" * 70)
    
    if list_only:
        print("\nExperiments to run:")
        for i, exp in enumerate(experiments, 1):
            exp_id = exp.get('id', f'experiment_{i}')
            desc = exp.get('description', 'No description')
            print(f"  {i:2d}. {exp_id:15s} - {desc}")
        print()
        return
    
    # Run each experiment
    for i, exp in enumerate(experiments, 1):
        exp_id = exp.get('id')
        if not exp_id:
            print(f"Skipping experiment {i}: no ID provided")
            continue
        
        print(f"\n{'=' * 70}")
        print(f"Experiment {i}/{len(experiments)}: {exp_id}")
        print(f"{'=' * 70}\n")
        
        # Merge common and experiment-specific settings
        exp_config = {**common, **exp}
        exp_config['name'] = exp_id
        
        # Handle special skip_weight values
        skip_weight = exp_config.get('skip_weight')
        if skip_weight == 'optimal':
            num_blocks = exp_config.get('num_blocks')
            exp_config['skip_weight'] = 1.0 / (num_blocks ** 0.5)
        
        # Override epochs if specified
        if epochs_override:
            exp_config['epochs'] = epochs_override
        
        # Get architecture
        arch = exp_config.get('architecture', 'resnet')
        num_blocks = exp_config.get('num_blocks')
        
        if not num_blocks:
            print(f"Skipping {exp_id}: num_blocks not specified")
            continue
        
        # Get skip weight and schedule
        skip_val = exp_config.get('skip_weight', 1.0)
        schedule_name = exp_config.get('skip_weight_schedule')
        schedule_fn = get_schedule_function(schedule_name) if schedule_name else None
        
        # Create model
        try:
            model = get_model(arch, num_blocks, skip_val, skip_weight_schedule=schedule_fn)
            model = model.to(device)
        except Exception as e:
            print(f"Error creating model for {exp_id}: {e}")
            continue
        
        # Train
        try:
            train_model(
                model,
                exp_config,
                device=device,
                save_dir='./results'
            )
        except Exception as e:
            print(f"Error training {exp_id}: {e}")
            traceback.print_exc()
            continue


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gradient Flow Experiments')
    parser.add_argument('--exp_id', type=str, help='Experiment ID (e.g., P-20, E27-050)')
    parser.add_argument('--config', type=str, help='YAML config file (e.g., configs/baseline.yaml)')
    parser.add_argument('--list', action='store_true', help='List experiments in config without running')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=None, help='Override number of epochs')
    
    args = parser.parse_args()
    
    # Run from config file or single experiment
    if args.config:
        run_experiments_from_config(
            args.config, 
            device=args.device, 
            epochs_override=args.epochs,
            list_only=args.list
        )
    elif args.exp_id:
        run_experiment(args.exp_id, args.device, args.epochs)
    else:
        parser.error("Either --exp_id or --config must be provided")
