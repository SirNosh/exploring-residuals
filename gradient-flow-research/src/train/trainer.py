"""
code/train/trainer.py

Training loop with gradient flow monitoring
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import time
import json
import os
import logging
import sys
from pathlib import Path
import numpy as np


def convert_for_json(obj, _seen=None):
    """
    Recursively convert objects to JSON-serializable types.
    
    Handles:
    - numpy arrays and scalars
    - PyTorch tensors
    - Nested dicts and lists
    - Skips non-serializable objects (class instances, functions, etc.)
    """
    # Track seen objects to avoid circular references
    if _seen is None:
        _seen = set()
    
    # Check for circular reference
    obj_id = id(obj)
    if obj_id in _seen:
        return None  # Skip circular references
    
    # Handle basic JSON types directly
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    
    # Handle numpy types
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    
    # Handle PyTorch tensors
    if hasattr(obj, 'detach') and hasattr(obj, 'cpu'):  # Duck-type tensor check
        try:
            return obj.detach().cpu().numpy().tolist()
        except:
            return None
    
    # Handle dictionaries recursively
    if isinstance(obj, dict):
        _seen.add(obj_id)
        result = {}
        for k, v in obj.items():
            # Skip keys that are likely non-serializable objects (like 'monitor')
            if k == 'monitor':
                continue
            converted = convert_for_json(v, _seen)
            if converted is not None or isinstance(v, (type(None), bool, int, float, str)):
                result[k] = converted
        return result
    
    # Handle lists/tuples recursively
    if isinstance(obj, (list, tuple)):
        _seen.add(obj_id)
        return [convert_for_json(item, _seen) for item in obj]
    
    # Skip non-serializable objects (class instances, modules, etc.)
    return None


try:
    import wandb
    if not hasattr(wandb, 'init'):
        raise ImportError("wandb shadowed by directory")
    WANDB_AVAILABLE = True
except (ImportError, AttributeError):
    WANDB_AVAILABLE = False
    print("wandb not available, logging locally only")
    
# WandB is available if import succeeded


def get_cifar10_loaders(batch_size=128, num_workers=4):
    """Get CIFAR-10 dataloaders with standard augmentation"""
    
    # Training transforms
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])
    
    # Test transforms
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])
    
    # Load datasets
    # Note: Assuming ./data directory is writable/accessible
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    
    # Create dataloaders
    trainloader = DataLoader(
        trainset, batch_size=batch_size, 
        shuffle=True, num_workers=num_workers, pin_memory=True
    )
    
    testloader = DataLoader(
        testset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )
    
    return trainloader, testloader


def train_epoch(model, trainloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    
    model.train()
    
    train_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    avg_loss = train_loss / len(trainloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def test(model, testloader, criterion, device):
    """Evaluate on test set"""
    
    model.eval()
    
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = test_loss / len(testloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def train_model(
    model,
    exp_config,
    device='cuda',
    save_dir='./experiments',
    use_wandb=True
):
    """
    Complete training loop with gradient flow monitoring
    
    Args:
        model: PyTorch model
        exp_config: Dictionary with experiment configuration
        device: Device to train on
        save_dir: Directory to save results
        use_wandb: Whether to log to Weights & Biases
    """
    
    # Extract config
    exp_name = exp_config['name']
    epochs = exp_config.get('epochs', 200)
    batch_size = exp_config.get('batch_size', 128)
    lr = exp_config.get('lr', 0.1)
    momentum = exp_config.get('momentum', 0.9)
    weight_decay = exp_config.get('weight_decay', 5e-4)
    
    # DEBUG: Check types
    print(f"DEBUG: Config Types:")
    print(f"  epochs: {type(epochs)} = {epochs}")
    print(f"  lr: {type(lr)} = {lr}")
    if 'lr_milestones' in exp_config:
        ms = exp_config['lr_milestones']
        print(f"  lr_milestones: {type(ms)} = {ms}")
        if isinstance(ms, list) and len(ms) > 0:
            print(f"  lr_milestones[0]: {type(ms[0])} = {ms[0]}")

    
    # Create save directory
    save_path = Path(save_dir) / exp_name
    save_path.mkdir(parents=True, exist_ok=True)

    # Setup local file logging
    log_file = save_path / 'training.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ],
        force=True # Force reconfiguration to ensure we capture everything
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Starting experiment: {exp_name}")
    logger.info(f"Config: {exp_config}")
    
    # Debug types again to be sure (logged to file now)
    logger.info(f"Checking Types: epochs={type(epochs)}, lr={type(lr)}")
    
    # Initialize wandb
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project='gradient-flow-research',
            name=exp_name,
            config=exp_config,
            reinit=True
        )
    
    # Get dataloaders
    trainloader, testloader = get_cifar10_loaders(batch_size)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[100, 150],
        gamma=0.1
    )
    
    # Measure initial gradient flow
    from src.measure.gradient_flow import measure_initial_gradient_flow
    
    logger.info("Measuring initial gradient flow...")
    initial_measurements = measure_initial_gradient_flow(
        model, trainloader, device, criterion
    )
    
    # Save initial measurements
    with open(save_path / 'initial_gradient_flow.json', 'w') as f:
        # Exclude 'monitor' from saved JSON
        measurements_to_save = initial_measurements.copy()
        if 'monitor' in measurements_to_save:
            del measurements_to_save['monitor']

        try:
            # Pre-process the entire structure to ensure JSON serializable
            serializable_data = convert_for_json(measurements_to_save)
            json.dump(serializable_data, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save initial measurements to JSON: {e}")
            
    # Log initial measurements
    if use_wandb and WANDB_AVAILABLE:
        wandb.log({
            'initial_gradient_snr_train': initial_measurements['train_mode']['gradient_snr'],
            'initial_gradient_uniformity_train': initial_measurements['train_mode']['gradient_uniformity'],
            'initial_decay_type': initial_measurements['train_mode']['decay_fit']['best_fit'],
            'initial_decay_r2': initial_measurements['train_mode']['decay_fit']['r_squared'],
        })
        
    # Measure true initialization (Iteration 0)
    logger.info("measuring gradient flow at Iteration 0 (true initialization)...")
    monitor = initial_measurements['monitor'] # Reuse monitor from initial measurement
    iter0_measurement = monitor.measure_at_iteration(
         trainloader, criterion, iteration=0, 
         num_batches=10, mode='train'
    )
    
    # Training loop
    logger.info(f"Starting training for {epochs} epochs...")
    
    # Initialize total iterations counter
    total_iterations = 0
    
    best_acc = 0
    # Create a copy of initial_measurements without the monitor for JSON serialization
    initial_measurements_serializable = {k: v for k, v in initial_measurements.items() if k != 'monitor'}
    
    results = {
        'config': exp_config,
        'initial_measurements': initial_measurements_serializable,
        'iter0_measurement': iter0_measurement,
        'periodic_measurements': {},
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'lr': [],
        'epoch_times': []
    }
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # Train
        # train_loss, train_acc = train_epoch(
        #     model, trainloader, criterion, optimizer, device, epoch
        # )
        
        # We need to unroll train_epoch to access iterations
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Update total iterations
            total_iterations += 1
            
            # Periodic Iteration Measurements (500, 1000)
            if total_iterations in [500, 1000]:
                logger.info(f"Measuring gradient flow at iteration {total_iterations}...")
                current_measurement = monitor.measure_at_iteration(
                    trainloader, criterion, iteration=total_iterations,
                    num_batches=10, mode='train'
                )
                
                # Log to wandb
                if use_wandb and WANDB_AVAILABLE:
                    wandb.log({
                        f'iter{total_iterations}_gradient_snr': current_measurement['gradient_snr'],
                        f'iter{total_iterations}_gradient_uniformity': current_measurement['gradient_uniformity'],
                    })
                
                # Store in results
                if 'periodic_measurements' not in results:
                    results['periodic_measurements'] = {}
                results['periodic_measurements'][f'iter_{total_iterations}'] = current_measurement
            
            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        avg_train_loss = train_loss / len(trainloader)
        train_acc = 100. * correct / total
        
        # Test
        test_loss, test_acc = test(
            model, testloader, criterion, device
        )
        
        # Step scheduler
        scheduler.step()
        
        # Timing
        epoch_time = time.time() - start_time
        
        # Store results
        results['train_loss'].append(avg_train_loss)
        results['train_acc'].append(train_acc)
        results['test_loss'].append(test_loss)
        results['test_acc'].append(test_acc)
        results['lr'].append(optimizer.param_groups[0]['lr'])
        results['epoch_times'].append(epoch_time)
        
        # Periodic Epoch Measurements (50, 100, 150, 200)
        current_epoch = epoch + 1
        if current_epoch in [50, 100, 150, 200]:
            logger.info(f"Measuring gradient flow at epoch {current_epoch}...")
            current_measurement = monitor.measure_at_iteration(
                trainloader, criterion, iteration=total_iterations,
                num_batches=10, mode='train'
            )
            
            # Log to wandb
            if use_wandb and WANDB_AVAILABLE:
                wandb.log({
                    f'epoch{current_epoch}_gradient_snr': current_measurement['gradient_snr'],
                    f'epoch{current_epoch}_gradient_uniformity': current_measurement['gradient_uniformity'],
                })
            
            # Store in results
            if 'periodic_measurements' not in results:
                results['periodic_measurements'] = {}
            results['periodic_measurements'][f'epoch_{current_epoch}'] = current_measurement
        
        # Update best accuracy
        if test_acc > best_acc:
            best_acc = test_acc
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, save_path / 'best_model.pth')
        
        # Log to wandb
        if use_wandb and WANDB_AVAILABLE:
            wandb.log({
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'train_acc': train_acc,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'best_acc': best_acc,
                'lr': optimizer.param_groups[0]['lr'],
                'epoch_time': epoch_time
            })
        
        # Print progress
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info(f'Epoch {epoch:3d}: Train Acc: {train_acc:6.2f}% | '
                  f'Test Acc: {test_acc:6.2f}% | Best: {best_acc:6.2f}% | '
                  f'Time: {epoch_time:.1f}s')
    
    # Final results
    results['best_test_acc'] = best_acc
    results['final_test_acc'] = test_acc
    
    # Find convergence epoch (epoch when reached 90% of final accuracy)
    if results['test_acc']:
        target_acc = 0.9 * test_acc
        convergence_epoch = epochs
        for i, acc in enumerate(results['test_acc']):
            if acc >= target_acc:
                convergence_epoch = i
                break
        results['convergence_epoch'] = convergence_epoch
    else:
        results['convergence_epoch'] = 0
        
    # Periodic Epoch Measurements (50, 100, 150, 200)
    # Note: performed at end of epoch loop but we need to check inside loop
    pass 
    
    # Correction: Inserting epoch measurements inside the epoch loop
    # This requires finding where the loop ends. 
    # Let's cancel this chunk and do it properly in the main loop logic above.

    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'results': results
    }, save_path / 'final_model.pth')
    
    try:
        with open(save_path / 'results.json', 'w') as f:
            # Pre-process the entire structure to ensure JSON serializable
            serializable_results = convert_for_json(results)
            json.dump(serializable_results, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save results to JSON: {e}")
        try:
             # Try simple save
             simple_results = {k: v for k, v in results.items() if k in ['config', 'train_loss', 'train_acc']}
             with open(save_path / 'results_simple.json', 'w') as f:
                 json.dump(simple_results, f, indent=2)
        except:
             pass
    
    # Close wandb
    if use_wandb and WANDB_AVAILABLE:
        try:
            wandb.finish()
        except:
            pass
    
    logger.info(f"\nTraining complete!")
    logger.info(f"Best test accuracy: {best_acc:.2f}%")
    logger.info(f"Results saved to: {save_path}")
    
    return results
