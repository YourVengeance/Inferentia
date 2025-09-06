import torch
import numpy as np
import os
from datetime import datetime

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
    
    def __call__(self, val_loss, model):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
    
    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def save_checkpoint(state, filename):
    """Save checkpoint"""
    torch.save(state, filename)

def load_checkpoint(filename, model, optimizer=None, scheduler=None):
    """Load checkpoint"""
    if os.path.isfile(filename):
        checkpoint = torch.load(filename)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded checkpoint '{filename}' (epoch {checkpoint.get('epoch', 'unknown')})")
        return checkpoint
    else:
        print(f"No checkpoint found at '{filename}'")
        return None

def count_parameters(model):
    """Count the number of trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def calculate_model_size(model):
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb

def setup_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        './data/side_view/',
        './data/back_view/',
        './data/udder/',
        './models/',
        './results/',
        './logs/'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Directories setup completed")

class MetricsCalculator:
    """Calculate various metrics for model evaluation"""
    
    @staticmethod
    def mean_absolute_error(predictions, targets):
        return torch.mean(torch.abs(predictions - targets))
    
    @staticmethod
    def mean_squared_error(predictions, targets):
        return torch.mean((predictions - targets) ** 2)
    
    @staticmethod
    def root_mean_squared_error(predictions, targets):
        return torch.sqrt(torch.mean((predictions - targets) ** 2))
    
    @staticmethod
    def mean_absolute_percentage_error(predictions, targets):
        return torch.mean(torch.abs((targets - predictions) / targets)) * 100
    
    @staticmethod
    def r2_score(predictions, targets):
        ss_res = torch.sum((targets - predictions) ** 2)
        ss_tot = torch.sum((targets - torch.mean(targets)) ** 2)
        return 1 - (ss_res / ss_tot)

def log_model_info(model):
    """Log model information"""
    num_params = count_parameters(model)
    model_size = calculate_model_size(model)
    
    print("="*50)
    print("MODEL INFORMATION")
    print("="*50)
    print(f"Number of trainable parameters: {num_params:,}")
    print(f"Model size: {model_size:.2f} MB")
    print("="*50)
