"""
code/models/plain_cnn.py
Plain CNN baseline (no residual connections)
"""
import torch
import torch.nn as nn
from .preact_resnet import PreActResidualBlock, PreActResNet

class PlainBlock(PreActResidualBlock):
    """
    Plain block without residual connection
    y = F(x)
    """
    def forward(self, x):
        # F(x) computation
        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        
        return out

class PlainCNN(PreActResNet):
    """
    Plain CNN with equivalent depth to ResNet
    """
    def _make_stage(self, in_channels, out_channels, num_blocks, stride, stage_idx):
        layers = []
        
        # First block
        layers.append(
            PlainBlock(in_channels, out_channels, stride=stride)
        )
        
        # Remaining blocks
        for i in range(1, num_blocks):
            layers.append(
                PlainBlock(out_channels, out_channels, stride=1)
            )
        
        return nn.Sequential(*layers)

def plain_cnn20(**kwargs):
    """Plain CNN-20"""
    return PlainCNN(block_counts=[3, 3, 3], **kwargs)

def plain_cnn32(**kwargs):
    """Plain CNN-32"""
    return PlainCNN(block_counts=[5, 5, 5], **kwargs)

def plain_cnn56(**kwargs):
    """Plain CNN-56"""
    return PlainCNN(block_counts=[9, 9, 9], **kwargs)

def plain_cnn110(**kwargs):
    """Plain CNN-110"""
    return PlainCNN(block_counts=[18, 18, 18], **kwargs)
