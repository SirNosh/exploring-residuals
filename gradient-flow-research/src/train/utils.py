"""
code/train/utils.py

Training utilities for gradient flow experiments
"""

import numpy as np


class AverageMeter:
    """
    Computes and stores the average and current value
    
    Useful for tracking loss, accuracy, etc. during training
    """
    
    def __init__(self, name='', fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def compute_training_stability(loss_history, window=10):
    """
    Compute training stability from loss history
    
    Stability = 1 / (1 + CoV)
    where CoV = coefficient of variation over last window epochs
    
    Higher is better (more stable)
    
    Args:
        loss_history: list of loss values per epoch
        window: number of epochs to consider
        
    Returns:
        stability: float in range (0, 1]
    """
    if len(loss_history) < window:
        return 1.0
    
    recent_losses = loss_history[-window:]
    mean_loss = np.mean(recent_losses)
    std_loss = np.std(recent_losses)
    
    if mean_loss == 0:
        return 1.0
    
    cov = std_loss / mean_loss
    stability = 1.0 / (1.0 + cov)
    
    return stability


def get_lr(optimizer):
    """Get current learning rate from optimizer"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def adjust_learning_rate(optimizer, epoch, initial_lr, schedule_type='step', 
                         milestones=[100, 150], gamma=0.1):
    """
    Adjust learning rate based on epoch
    
    Args:
        optimizer: PyTorch optimizer
        epoch: current epoch
        initial_lr: initial learning rate
        schedule_type: 'step' or 'cosine'
        milestones: epochs to reduce lr (for step schedule)
        gamma: lr reduction factor (for step schedule)
    """
    if schedule_type == 'step':
        lr = initial_lr
        for milestone in milestones:
            if epoch >= milestone:
                lr *= gamma
    elif schedule_type == 'cosine':
        import math
        lr = initial_lr * 0.5 * (1 + math.cos(math.pi * epoch / 200))
    else:
        lr = initial_lr
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr


def accuracy(output, target, topk=(1,)):
    """
    Computes the accuracy over the k top predictions
    
    Args:
        output: model output logits
        target: ground truth labels
        topk: tuple of k values to compute accuracy for
        
    Returns:
        list of accuracy values for each k
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def save_checkpoint(state, is_best, save_dir, filename='checkpoint.pth'):
    """
    Save training checkpoint
    
    Args:
        state: dict containing model state, optimizer state, epoch, etc.
        is_best: whether this is the best model so far
        save_dir: directory to save to
        filename: checkpoint filename
    """
    import os
    import torch
    
    filepath = os.path.join(save_dir, filename)
    torch.save(state, filepath)
    
    if is_best:
        import shutil
        best_path = os.path.join(save_dir, 'best_model.pth')
        shutil.copyfile(filepath, best_path)


def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed):
    """Set random seeds for reproducibility"""
    import random
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Import torch for functions that need it
try:
    import torch
except ImportError:
    pass
