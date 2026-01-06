"""
code/measure/gradient_flow.py

Comprehensive gradient flow measurement toolkit
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import curve_fit
from collections import defaultdict

class GradientFlowMonitor:
    """
    Monitor gradient flow during training
    
    Measures:
    - Gradient magnitude per layer
    - Gradient variance per layer
    - Gradient SNR (Signal-to-Noise Ratio)
    - Decay law fitting (exponential vs power law)
    """
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.measurements = defaultdict(list)
        self.hooks = []
        
    def measure_at_iteration(self, dataloader, criterion, iteration, 
                            num_batches=10, mode='train'):
        """
        Measure gradient flow at a specific iteration
        
        Args:
            dataloader: DataLoader for input data
            criterion: Loss function
            iteration: Current iteration number
            num_batches: Number of batches to average over
            mode: 'train' or 'eval' (BN statistics)
        """
        
        if mode == 'train':
            self.model.train()
        else:
            self.model.eval()
            torch.set_grad_enabled(True)
        
        # Collect gradients over multiple batches
        all_grad_mags = []
        all_grad_vars = []
        all_grad_snrs = []
        
        data_iter = iter(dataloader)
        
        for i in range(num_batches):
            try:
                inputs, targets = next(data_iter)
            except StopIteration:
                break
            
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Zero gradients
            self.model.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Extract gradient statistics
            grad_mags, grad_vars = self._extract_gradients()
            grad_snr = self._compute_gradient_snr()
            
            all_grad_mags.append(grad_mags)
            all_grad_vars.append(grad_vars)
            all_grad_snrs.append(grad_snr)
        
        if not all_grad_mags:
            return None
            
        # Average over batches
        grad_mags_mean = np.mean(all_grad_mags, axis=0)
        grad_vars_mean = np.mean(all_grad_vars, axis=0)
        grad_snr_mean = np.mean(all_grad_snrs)
        
        # Fit decay laws
        decay_fit = self._fit_decay_laws(grad_mags_mean)
        
        # Compute uniformity
        uniformity = self._compute_uniformity(grad_mags_mean)
        
        # Extract skip vs residual path gradients
        if hasattr(self.model, 'get_gradient_flow_stats'):
            path_stats = self.model.get_gradient_flow_stats()
        else:
            path_stats = None
        
        # Compile measurement
        measurement = {
            'iteration': iteration,
            'mode': mode,
            'gradient_magnitudes': grad_mags_mean.tolist(),
            'gradient_variances': grad_vars_mean.tolist(),
            'gradient_snr': grad_snr_mean,
            'gradient_mean': np.mean(grad_mags_mean),
            'gradient_std': np.std(grad_mags_mean),
            'gradient_uniformity': uniformity,
            'decay_fit': decay_fit,
            'path_stats': path_stats
        }
        
        self.measurements[iteration].append(measurement)
        
        return measurement
    
    def _extract_gradients(self):
        """Extract gradient statistics from all weight parameters"""
        
        grad_mags = []
        grad_vars = []
        
        for name, param in self.model.named_parameters():
            if param.grad is not None and 'weight' in name:
                grad = param.grad
                grad_mags.append(grad.abs().mean().item())
                grad_vars.append(grad.var().item())
        
        return np.array(grad_mags), np.array(grad_vars)
    
    def _compute_gradient_snr(self):
        """
        Compute Signal-to-Noise Ratio of gradients
        
        SNR = mean(|gradients|) / std(gradients)
        """
        
        all_grads = []
        
        for param in self.model.parameters():
            if param.grad is not None:
                all_grads.append(param.grad.flatten().cpu().numpy())
        
        if len(all_grads) == 0:
            return 0.0
        
        all_grads = np.concatenate(all_grads)
        
        signal = np.mean(np.abs(all_grads))
        noise = np.std(all_grads)
        
        if noise == 0:
            return float('inf')
        
        snr = signal / noise
        
        return snr
    
    def _compute_uniformity(self, grad_mags):
        """
        Compute gradient uniformity
        
        Uniformity = 1 - CoV (Coefficient of Variation)
        where CoV = std / mean
        
        Higher is better (more uniform gradients across layers)
        """
        
        if len(grad_mags) == 0:
            return 0.0
        
        mean = np.mean(grad_mags)
        std = np.std(grad_mags)
        
        if mean == 0:
            return 0.0
        
        cov = std / mean
        uniformity = 1.0 - min(cov, 1.0)  # Clip to [0, 1]
        
        return uniformity
    
    def _fit_decay_laws(self, grad_mags):
        """
        Fit exponential and power law decay laws
        
        Exponential: y = a * exp(-k * x)
        Power law: y = a * x^(-α)
        
        Returns best fit based on R²
        """
        
        if len(grad_mags) < 3:
            return {'best_fit': 'none', 'r_squared': 0.0}
        
        x = np.arange(len(grad_mags))
        y = grad_mags
        
        # Remove zeros/nans
        valid = (y > 0) & (~np.isnan(y)) & (~np.isinf(y))
        x = x[valid]
        y = y[valid]
        
        if len(x) < 3:
            return {'best_fit': 'none', 'r_squared': 0.0}
        
        # Fit exponential: y = a * exp(-k * x)
        def exponential(x, a, k):
            return a * np.exp(-k * x)
        
        try:
            exp_params, _ = curve_fit(
                exponential, x, y, 
                p0=[y[0], 0.05],
                bounds=([0, 0], [np.inf, 1.0]),
                maxfev=5000
            )
            exp_fit = exponential(x, *exp_params)
            exp_r2 = 1 - np.sum((y - exp_fit)**2) / np.sum((y - np.mean(y))**2)
            exp_k = exp_params[1]
        except:
            exp_r2 = -1
            exp_k = None
        
        # Fit power law: y = a * (x+1)^(-α)
        def power_law(x, a, alpha):
            return a * (x + 1) ** (-alpha)
        
        try:
            pow_params, _ = curve_fit(
                power_law, x, y,
                p0=[y[0], 0.5],
                bounds=([0, 0], [np.inf, 2.0]),
                maxfev=5000
            )
            pow_fit = power_law(x, *pow_params)
            pow_r2 = 1 - np.sum((y - pow_fit)**2) / np.sum((y - np.mean(y))**2)
            pow_alpha = pow_params[1]
        except:
            pow_r2 = -1
            pow_alpha = None
        
        # Determine best fit
        threshold_r2 = 0.80  # Minimum R² to be considered valid
        
        if exp_r2 > pow_r2 and exp_r2 > threshold_r2:
            best_fit = 'exponential'
            decay_constant = exp_k
            best_r2 = exp_r2
        elif pow_r2 > threshold_r2:
            best_fit = 'power_law'
            decay_constant = pow_alpha
            best_r2 = pow_r2
        else:
            best_fit = 'neither'
            decay_constant = None
            best_r2 = max(exp_r2, pow_r2)
        
        return {
            'best_fit': best_fit,
            'r_squared': best_r2,
            'decay_constant': decay_constant,
            'exponential_r2': exp_r2,
            'exponential_k': exp_k,
            'power_law_r2': pow_r2,
            'power_law_alpha': pow_alpha
        }
    
    def get_summary(self, iteration):
        """Get measurement summary for a specific iteration"""
        if iteration not in self.measurements:
            return None
        
        # Average over different modes if multiple measurements
        measurements = self.measurements[iteration]
        
        if len(measurements) == 1:
            return measurements[0]
        
        # Average numerical values
        summary = {
            'iteration': iteration,
            'gradient_mean': np.mean([m['gradient_mean'] for m in measurements]),
            'gradient_std': np.mean([m['gradient_std'] for m in measurements]),
            'gradient_snr': np.mean([m['gradient_snr'] for m in measurements]),
            'gradient_uniformity': np.mean([m['gradient_uniformity'] for m in measurements]),
        }
        
        # Use train mode for decay fit
        train_measurement = [m for m in measurements if m['mode'] == 'train']
        if train_measurement:
            summary['decay_fit'] = train_measurement[0]['decay_fit']
        
        return summary


def measure_initial_gradient_flow(model, dataloader, device, criterion=None):
    """
    Convenience function to measure gradient flow at initialization
    
    Performs BN warm-up then measures at iteration 100
    """
    
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    monitor = GradientFlowMonitor(model, device)
    
    # Warm up Batch Norm (50 iterations)
    print("Warming up Batch Norm...")
    model.train()
    with torch.no_grad():
        data_iter = iter(dataloader)
        for i in range(50):
            try:
                inputs, _ = next(data_iter)
                inputs = inputs.to(device)
                _ = model(inputs)
            except StopIteration:
                break
    
    # Measure at iteration 100
    print("Measuring gradient flow at iteration 100...")
    measurement_train = monitor.measure_at_iteration(
        dataloader, criterion, iteration=100, 
        num_batches=10, mode='train'
    )
    
    measurement_eval = monitor.measure_at_iteration(
        dataloader, criterion, iteration=100,
        num_batches=10, mode='eval'
    )
    
    return {
        'train_mode': measurement_train,
        'eval_mode': measurement_eval,
        'monitor': monitor
    }

# Standalone measurement functions (Section 4.1)

def warmup_batchnorm(model, dataloader, device, iterations=50):
    """
    Stabilize Batch Norm running statistics
    
    Critical: Run forward passes WITHOUT gradients to update running stats
    """
    model.train()
    
    data_iter = iter(dataloader)
    
    with torch.no_grad():
        for i in range(iterations):
            try:
                inputs, _ = next(data_iter)
                inputs = inputs.to(device)
                _ = model(inputs)
            except StopIteration:
                data_iter = iter(dataloader)
                inputs, _ = next(data_iter)
                inputs = inputs.to(device)
                _ = model(inputs)
    
    print(f"✓ Batch Norm warmed up for {iterations} iterations")

def measure_train_mode(model, dataloader, device, criterion, num_batches=10):
    """
    Measure gradients using batch statistics
    
    This captures actual training dynamics
    """
    model.train()
    
    gradient_data = {
        'magnitudes_per_layer': [],
        'variances_per_layer': [],
        'skip_path_grads': [],
        'residual_path_grads': []
    }
    
    data_iter = iter(dataloader)
    
    for batch_idx in range(num_batches):
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            break
        
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        # Zero gradients
        model.zero_grad()
        
        # Forward + Backward
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        
        # Extract gradients per layer
        layer_grads_mag = []
        layer_grads_var = []
        
        for name, param in model.named_parameters():
            if 'weight' in name and param.grad is not None:
                grad = param.grad
                layer_grads_mag.append(grad.abs().mean().item())
                layer_grads_var.append(grad.var().item())
        
        gradient_data['magnitudes_per_layer'].append(layer_grads_mag)
        gradient_data['variances_per_layer'].append(layer_grads_var)
        
        # Extract skip vs residual path gradients
        if hasattr(model, 'all_blocks'):
            skip_grads = []
            residual_grads = []
            for block in model.all_blocks:
                skip_grads.append(block.skip_grad_magnitude)
                residual_grads.append(block.residual_grad_magnitude)
            
            gradient_data['skip_path_grads'].append(skip_grads)
            gradient_data['residual_path_grads'].append(residual_grads)
    
    # Average over batches
    if not gradient_data['magnitudes_per_layer']:
         return None

    avg_mags = np.mean(gradient_data['magnitudes_per_layer'], axis=0)
    avg_vars = np.mean(gradient_data['variances_per_layer'], axis=0)
    
    if gradient_data['skip_path_grads']:
        avg_skip = np.mean(gradient_data['skip_path_grads'], axis=0)
        avg_residual = np.mean(gradient_data['residual_path_grads'], axis=0)
    else:
        avg_skip = None
        avg_residual = None
    
    return {
        'gradient_magnitudes': avg_mags,
        'gradient_variances': avg_vars,
        'skip_path_gradients': avg_skip,
        'residual_path_gradients': avg_residual
    }

def measure_eval_mode(model, dataloader, device, criterion, num_batches=10):
    """
    Measure gradients using running statistics
    
    This is what theory predicts (population statistics)
    """
    model.eval()
    
    gradient_data = {
        'magnitudes_per_layer': [],
        'variances_per_layer': []
    }
    
    data_iter = iter(dataloader)
    
    # Enable gradient computation in eval mode
    with torch.set_grad_enabled(True):
        for batch_idx in range(num_batches):
            try:
                inputs, targets = next(data_iter)
            except StopIteration:
                break
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Zero gradients
            model.zero_grad()
            
            # Forward + Backward
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Extract gradients per layer
            layer_grads_mag = []
            layer_grads_var = []
            
            for name, param in model.named_parameters():
                if 'weight' in name and param.grad is not None:
                    grad = param.grad
                    layer_grads_mag.append(grad.abs().mean().item())
                    layer_grads_var.append(grad.var().item())
            
            gradient_data['magnitudes_per_layer'].append(layer_grads_mag)
            gradient_data['variances_per_layer'].append(layer_grads_var)
    
    if not gradient_data['magnitudes_per_layer']:
        return None

    # Average over batches
    avg_mags = np.mean(gradient_data['magnitudes_per_layer'], axis=0)
    avg_vars = np.mean(gradient_data['variances_per_layer'], axis=0)
    
    return {
        'gradient_magnitudes': avg_mags,
        'gradient_variances': avg_vars
    }

def fit_decay_laws_standalone(grad_mags):
    """
    Fit exponential and power law to gradient magnitudes
    
    Returns best fit and parameters
    """
    if len(grad_mags) < 3:
        return {
            'decay_type': 'insufficient_data',
            'decay_r_squared': 0.0,
            'decay_constant': None
        }
    
    # Layer indices (depth from output)
    x = np.arange(len(grad_mags))
    y = grad_mags
    
    # Remove invalid values
    valid = (y > 0) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    
    if len(x) < 3:
        return {
            'decay_type': 'insufficient_data',
            'decay_r_squared': 0.0,
            'decay_constant': None
        }
    
    # FIT 1: Exponential decay y = a * exp(-k * x)
    def exponential(x, a, k):
        return a * np.exp(-k * x)
    
    try:
        exp_params, _ = curve_fit(
            exponential, x, y,
            p0=[y[0], 0.05],
            bounds=([0, 0], [np.inf, 1.0]),
            maxfev=10000
        )
        y_exp_fit = exponential(x, *exp_params)
        ss_res = np.sum((y - y_exp_fit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        exp_r2 = 1 - (ss_res / ss_tot)
        exp_k = exp_params[1]
    except:
        exp_r2 = -1
        exp_k = None
    
    # FIT 2: Power law y = a * (x+1)^(-alpha)
    def power_law(x, a, alpha):
        return a * (x + 1) ** (-alpha)
    
    try:
        pow_params, _ = curve_fit(
            power_law, x, y,
            p0=[y[0], 0.5],
            bounds=([0, 0], [np.inf, 2.0]),
            maxfev=10000
        )
        y_pow_fit = power_law(x, *pow_params)
        ss_res = np.sum((y - y_pow_fit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        pow_r2 = 1 - (ss_res / ss_tot)
        pow_alpha = pow_params[1]
    except:
        pow_r2 = -1
        pow_alpha = None
    
    # Determine best fit
    MIN_R2 = 0.80  # Minimum R² to be considered valid
    
    if exp_r2 > pow_r2 and exp_r2 > MIN_R2:
        return {
            'decay_type': 'exponential',
            'decay_r_squared': exp_r2,
            'decay_constant': exp_k,
            'exponential_r2': exp_r2,
            'exponential_k': exp_k,
            'power_law_r2': pow_r2,
            'power_law_alpha': pow_alpha
        }
    elif pow_r2 > MIN_R2:
        return {
            'decay_type': 'power_law',
            'decay_r_squared': pow_r2,
            'decay_constant': pow_alpha,
            'exponential_r2': exp_r2,
            'exponential_k': exp_k,
            'power_law_r2': pow_r2,
            'power_law_alpha': pow_alpha
        }
    else:
        # Neither fits well
        return {
            'decay_type': 'neither',
            'decay_r_squared': max(exp_r2, pow_r2),
            'decay_constant': None,
            'exponential_r2': exp_r2,
            'exponential_k': exp_k,
            'power_law_r2': pow_r2,
            'power_law_alpha': pow_alpha
        }

def compute_derived_metrics(measurements):
    """
    Compute all derived metrics from raw measurements
    """
    if measurements is None:
        return {}

    grad_mags = measurements['gradient_magnitudes']
    
    metrics = {}
    
    # 1. Gradient uniformity
    mean_grad = np.mean(grad_mags)
    std_grad = np.std(grad_mags)
    cov = std_grad / mean_grad if mean_grad > 0 else 0
    metrics['gradient_uniformity'] = max(0, 1.0 - cov)
    
    # 2. Gradient SNR (overall)
    all_grads = grad_mags.flatten()
    signal = np.mean(np.abs(all_grads))
    noise = np.std(all_grads)
    metrics['gradient_snr'] = signal / noise if noise > 0 else float('inf')
    
    # 3. SNR per layer
    metrics['snr_per_layer'] = []
    for i in range(len(grad_mags)):
        layer_signal = grad_mags[i]
        layer_noise = measurements['gradient_variances'][i] ** 0.5
        layer_snr = layer_signal / layer_noise if layer_noise > 0 else float('inf')
        metrics['snr_per_layer'].append(layer_snr)
    
    # 4. Skip path dominance ratio
    if measurements.get('skip_path_gradients') is not None:
        skip_grads = measurements['skip_path_gradients']
        residual_grads = measurements['residual_path_gradients']
        
        dominance_ratios = []
        for skip, residual in zip(skip_grads, residual_grads):
            total = skip + residual
            ratio = skip / total if total > 0 else 0.5
            dominance_ratios.append(ratio)
        
        metrics['skip_dominance_ratio'] = np.mean(dominance_ratios)
        metrics['skip_dominance_per_block'] = dominance_ratios
    
    # 5. Gradient decay type (exponential vs power law)
    decay_fit = fit_decay_laws_standalone(grad_mags)
    metrics.update(decay_fit)
    
    return metrics

def complete_gradient_measurement(model, dataloader, device, 
                                 warmup_iters=50, measure_batches=10):
    """
    Complete gradient flow measurement protocol
    
    Returns comprehensive measurements for analysis
    """
    criterion = nn.CrossEntropyLoss()
    
    print("=" * 60)
    print("GRADIENT FLOW MEASUREMENT")
    print("=" * 60)
    
    # Step 1: Warm up Batch Norm
    print("\\n[1/4] Warming up Batch Norm...")
    warmup_batchnorm(model, dataloader, device, warmup_iters)
    
    # Step 2: Measure in train mode
    print("[2/4] Measuring in train mode (batch statistics)...")
    train_measurements = measure_train_mode(model, dataloader, device, 
                                          criterion, measure_batches)
    
    # Step 3: Measure in eval mode
    print("[3/4] Measuring in eval mode (running statistics)...")
    eval_measurements = measure_eval_mode(model, dataloader, device,
                                        criterion, measure_batches)
    
    # Step 4: Compute derived metrics
    print("[4/4] Computing derived metrics...")
    train_metrics = compute_derived_metrics(train_measurements)
    eval_metrics = compute_derived_metrics(eval_measurements)
    
    # Combine results
    results = {
        'train_mode': {
            'measurements': train_measurements,
            'metrics': train_metrics
        },
        'eval_mode': {
            'measurements': eval_measurements,
            'metrics': eval_metrics
        }
    }
    
    # Print summary
    print("\\n" + "=" * 60)
    print("MEASUREMENT SUMMARY")
    print("=" * 60)
    print(f"Train Mode:")
    if train_metrics:
        print(f"  Gradient uniformity: {train_metrics.get('gradient_uniformity', 0):.4f}")
        print(f"  Gradient SNR: {train_metrics.get('gradient_snr', 0):.4f}")
        print(f"  Decay type: {train_metrics.get('decay_type', 'N/A')}")
        print(f"  Decay R²: {train_metrics.get('decay_r_squared', 0):.4f}")
        
        if 'skip_dominance_ratio' in train_metrics:
            print(f"  Skip path dominance: {train_metrics['skip_dominance_ratio']:.4f}")
    
    print(f"\\nEval Mode:")
    if eval_metrics:
        print(f"  Gradient uniformity: {eval_metrics.get('gradient_uniformity', 0):.4f}")
        print(f"  Gradient SNR: {eval_metrics.get('gradient_snr', 0):.4f}")
        print(f"  Decay type: {eval_metrics.get('decay_type', 'N/A')}")
        print(f"  Decay R²: {eval_metrics.get('decay_r_squared', 0):.4f}")
    print("=" * 60)
    
    return results

