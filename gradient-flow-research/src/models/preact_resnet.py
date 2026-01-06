"""
code/models/preact_resnet.py

CRITICAL: This implementation includes all corrections from technical feedback
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PreActResidualBlock(nn.Module):
    """
    Pre-Activation Residual Block (ResNet-v2)
    
    Formula: y = x + α · F(x)
    where F(x) = Conv(ReLU(BN(Conv(ReLU(BN(x))))))
    
    CRITICAL: Skip weight α scales the RESIDUAL BRANCH F(x), NOT the identity x
    """
    
    def __init__(self, in_channels, out_channels, stride=1, skip_weight=1.0):
        super().__init__()
        
        self.skip_weight = skip_weight
        
        if self.skip_weight == 'learned':
            # LayerScale-style learnable skip weight
            # Initialize to small value (e.g. 0.1) or 1.0. 
            # Touvron et al. 2021 use 1e-5 or similar, but for ResNet context 0.1 is safer start.
            self.skip_weight_param = nn.Parameter(torch.ones(1) * 0.1)
        else:
            self.skip_weight_param = None
        
        # Pre-activation: BN → ReLU → Conv
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=False)  # inplace=False for gradient measurement
        self.conv1 = nn.Conv2d(in_channels, out_channels, 
                               kernel_size=3, stride=stride, padding=1, bias=False)
        
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 
                               kernel_size=3, stride=1, padding=1, bias=False)
        
        # Shortcut connection (for dimension matching)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            # 1×1 convolution to match dimensions
            self.shortcut = nn.Conv2d(in_channels, out_channels, 
                                     kernel_size=1, stride=stride, bias=False)
        
        # For gradient flow measurement
        self.skip_grad_magnitude = 0.0
        self.residual_grad_magnitude = 0.0
        
    def forward(self, x):
        """
        Forward pass with CORRECT skip weight scaling
        
        CRITICAL: y = identity + α · residual_branch
        """
        # Identity path (possibly with projection)
        identity = self.shortcut(x)
        
        # Residual branch F(x)
        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        
        # CRITICAL: Scale the residual branch F(x), not the identity
        # This is the NF-Net/Mean Field Theory formulation
        
        if self.skip_weight_param is not None:
            # Learned
            alpha = self.skip_weight_param
        else:
            # Fixed
            alpha = self.skip_weight
            
        output = identity + alpha * out
        
        # Register hooks for gradient measurement (if training)
        if self.training and identity.requires_grad:
            self._register_gradient_hooks(identity, out)
        
        return output
    
    def _register_gradient_hooks(self, identity, residual):
        """Register hooks to measure gradient flow through each path"""
        
        def hook_identity(grad):
            self.skip_grad_magnitude = grad.abs().mean().item()
            return grad
        
        def hook_residual(grad):
            self.residual_grad_magnitude = grad.abs().mean().item()
            return grad
        
        identity.register_hook(hook_identity)
        residual.register_hook(hook_residual)


class PreActResNet(nn.Module):
    """
    Pre-Activation ResNet for CIFAR-10
    
    Architecture:
    - Initial conv: 3 → 16 channels
    - Stage 1: 16 channels, stride 1
    - Stage 2: 32 channels, stride 2
    - Stage 3: 64 channels, stride 2
    - Global average pooling
    - Fully connected: 64 → num_classes
    """
    
    def __init__(self, block_counts=[3, 3, 3], num_classes=10, 
                 skip_weight=1.0, skip_weight_schedule=None):
        """
        Args:
            block_counts: Number of blocks per stage [n1, n2, n3]
            num_classes: Number of output classes
            skip_weight: Uniform skip weight (if schedule is None)
            skip_weight_schedule: Function(block_idx, total_blocks) → α
        """
        super().__init__()
        
        self.block_counts = block_counts
        self.num_blocks = sum(block_counts)  # This is L in the theory
        self.skip_weight = skip_weight
        self.skip_weight_schedule = skip_weight_schedule
        
        # Compute theoretical optimal
        self.theoretical_optimal = 1.0 / np.sqrt(self.num_blocks)
        
        # Initial convolution (not counted as residual block)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, 
                              padding=1, bias=False)
        
        # Build stages
        self.stage1 = self._make_stage(16, 16, block_counts[0], stride=1, stage_idx=0)
        self.stage2 = self._make_stage(16, 32, block_counts[1], stride=2, stage_idx=1)
        self.stage3 = self._make_stage(32, 64, block_counts[2], stride=2, stage_idx=2)
        
        # Final batch norm
        self.bn_final = nn.BatchNorm2d(64)
        self.relu_final = nn.ReLU(inplace=True)
        
        # Global average pooling + classifier
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)
        
        # Store all blocks for analysis
        self.all_blocks = []
        for stage in [self.stage1, self.stage2, self.stage3]:
            for block in stage:
                if isinstance(block, PreActResidualBlock):
                    self.all_blocks.append(block)
        
        # Initialize weights
        self._init_weights()
        
    def _make_stage(self, in_channels, out_channels, num_blocks, stride, stage_idx):
        """Build a stage with multiple residual blocks"""
        
        layers = []
        
        # First block (may have stride=2 for downsampling)
        block_idx = sum(self.block_counts[:stage_idx])
        alpha = self._get_skip_weight(block_idx)
        
        layers.append(
            PreActResidualBlock(in_channels, out_channels, 
                              stride=stride, skip_weight=alpha)
        )
        
        # Remaining blocks
        for i in range(1, num_blocks):
            block_idx = sum(self.block_counts[:stage_idx]) + i
            alpha = self._get_skip_weight(block_idx)
            
            layers.append(
                PreActResidualBlock(out_channels, out_channels, 
                                  stride=1, skip_weight=alpha)
            )
        
        return nn.Sequential(*layers)
    
    def _get_skip_weight(self, block_idx):
        """Get skip weight for block at given index"""
        if self.skip_weight_schedule is not None:
            return self.skip_weight_schedule(block_idx, self.num_blocks)
        else:
            return self.skip_weight
    
    def _init_weights(self):
        """Initialize weights using Kaiming/He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', 
                                      nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass"""
        
        # Initial conv
        out = self.conv1(x)
        
        # Residual stages
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        
        # Final BN + ReLU
        out = self.bn_final(out)
        out = self.relu_final(out)
        
        # Global average pooling
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        
        # Classifier
        out = self.fc(out)
        
        return out
    
    def get_skip_weights(self):
        """Return list of skip weights for all blocks"""
        return [block.skip_weight for block in self.all_blocks]
    
    def get_gradient_flow_stats(self):
        """Extract gradient flow statistics from all blocks"""
        stats = {
            'skip_grads': [],
            'residual_grads': [],
            'skip_ratios': []
        }
        
        for block in self.all_blocks:
            stats['skip_grads'].append(block.skip_grad_magnitude)
            stats['residual_grads'].append(block.residual_grad_magnitude)
            
            total = block.skip_grad_magnitude + block.residual_grad_magnitude
            if total > 0:
                ratio = block.skip_grad_magnitude / total
            else:
                ratio = 0
            stats['skip_ratios'].append(ratio)
        
        return stats


def preact_resnet20(skip_weight=1.0, **kwargs):
    """ResNet-20 (9 residual blocks)"""
    return PreActResNet(block_counts=[3, 3, 3], skip_weight=skip_weight, **kwargs)

def preact_resnet32(skip_weight=1.0, **kwargs):
    """ResNet-32 (15 residual blocks)"""
    return PreActResNet(block_counts=[5, 5, 5], skip_weight=skip_weight, **kwargs)

def preact_resnet56(skip_weight=1.0, **kwargs):
    """ResNet-56 (27 residual blocks)"""
    return PreActResNet(block_counts=[9, 9, 9], skip_weight=skip_weight, **kwargs)

def preact_resnet110(skip_weight=1.0, **kwargs):
    """ResNet-110 (54 residual blocks)"""
    return PreActResNet(block_counts=[18, 18, 18], skip_weight=skip_weight, **kwargs)


# Verification function
def verify_skip_weight_direction():
    """
    Verify that skip weight scaling is in the correct direction
    
    Expected: variance should increase with α
    """
    print("Verifying skip weight direction...")
    
    model_small = preact_resnet20(skip_weight=0.1)
    model_standard = preact_resnet20(skip_weight=1.0)
    model_large = preact_resnet20(skip_weight=2.0)
    
    models = [
        ('α=0.1', model_small),
        ('α=1.0', model_standard),
        ('α=2.0', model_large)
    ]
    
    x = torch.randn(8, 3, 32, 32)
    
    print(f"Input variance: {x.var().item():.4f}")
    
    variances = []
    for name, model in models:
        model.eval()
        with torch.no_grad():
            y = model(x)
        var = y.var().item()
        variances.append(var)
        print(f"  {name}: output variance = {var:.4f}")
    
    # Check monotonicity
    assert variances[0] < variances[1] < variances[2], \
        "ERROR: Skip weight scaling is in wrong direction!"
    
    print("✓ Skip weight direction is CORRECT")
    print("✓ Variance increases with α as expected")
    
    return True


if __name__ == '__main__':
    # Run verification
    try:
        verify_skip_weight_direction()
        
        # Print model info
        model = preact_resnet56(skip_weight=1.0)
        print(f"\nModel: ResNet-56")
        print(f"Number of residual blocks (L): {model.num_blocks}")
        print(f"Theoretical optimal α: {model.theoretical_optimal:.4f}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    except ImportError:
        pass
