import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from datetime import datetime
import pickle
from sklearn.metrics import r2_score, mean_absolute_error

from data_loader import create_data_loaders
from model import MultiViewCNN
from utils import EarlyStopping, save_checkpoint
from config import Config

# Define ImprovedCombinedLoss directly in this file to avoid import issues
class ImprovedCombinedLoss(torch.nn.Module):
    def __init__(self, measurement_weight=0.85, atc_weight=0.15):
        """
        Improved loss function that heavily emphasizes measurement accuracy
        Args:
            measurement_weight: Weight for measurement loss (default: 0.85)
            atc_weight: Weight for ATC score loss (default: 0.15)
        """
        super(ImprovedCombinedLoss, self).__init__()
        self.measurement_weight = measurement_weight
        self.atc_weight = atc_weight
        self.mse_loss = torch.nn.MSELoss()
        self.mae_loss = torch.nn.L1Loss()
        self.huber_loss = torch.nn.SmoothL1Loss()
        
        print(f"💡 Using ImprovedCombinedLoss: {measurement_weight:.1%} measurements, {atc_weight:.1%} ATC")
        
    def forward(self, predictions, targets):
        # Use combination of losses for better measurement prediction
        measurement_mse = self.mse_loss(predictions['measurements'], targets['measurements'])
        measurement_mae = self.mae_loss(predictions['measurements'], targets['measurements'])
        measurement_huber = self.huber_loss(predictions['measurements'], targets['measurements'])
        
        # Combined measurement loss (emphasizes accuracy and robustness)
        measurement_loss = measurement_mse + 0.5 * measurement_mae + 0.3 * measurement_huber
        
        # Simple MSE for ATC scores
        atc_loss = self.mse_loss(predictions['atc_score'], targets['atc_score'])
        
        # Weighted total loss (heavily favor measurements)
        total_loss = (self.measurement_weight * measurement_loss + 
                     self.atc_weight * atc_loss)
        
        return {
            'total_loss': total_loss,
            'measurement_loss': measurement_loss,
            'atc_loss': atc_loss
        }

class ImprovedTrainer:
    def __init__(self):
        self.device = Config.DEVICE
        print(f"🖥️  Using device: {self.device}")
        
        # Create data loaders
        self.train_loader, self.val_loader = create_data_loaders()
        print(f"📊 Training samples: {len(self.train_loader.dataset)}")
        print(f"📊 Validation samples: {len(self.val_loader.dataset)}")
        
        # Initialize model with reduced dropout for better measurement prediction
        self.model = MultiViewCNN(dropout_rate=0.3).to(self.device)
        
        # Use improved loss function with better balance
        self.criterion = ImprovedCombinedLoss(measurement_weight=0.85, atc_weight=0.15)
        
        # Optimizer with better settings
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=Config.LEARNING_RATE, 
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=7, 
            verbose=True,
            min_lr=1e-6
        )
        
        # Early stopping with more patience
        self.early_stopping = EarlyStopping(patience=15, verbose=True)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_measurement_losses = []
        self.val_measurement_losses = []
        self.train_atc_losses = []
        self.val_atc_losses = []
        
        # Metrics tracking
        self.train_metrics = []
        self.val_metrics = []

    def calculate_metrics(self, predictions, targets):
        """Calculate various metrics for evaluation"""
        metrics = {}
        
        # Convert to numpy
        pred_measurements = predictions['measurements'].detach().cpu().numpy()
        true_measurements = targets['measurements'].detach().cpu().numpy()
        pred_atc = predictions['atc_score'].detach().cpu().numpy()
        true_atc = targets['atc_score'].detach().cpu().numpy()
        
        # Measurement metrics
        try:
            metrics['measurement_r2'] = r2_score(true_measurements.flatten(), pred_measurements.flatten())
            metrics['measurement_mae'] = mean_absolute_error(true_measurements.flatten(), pred_measurements.flatten())
        except:
            metrics['measurement_r2'] = 0.0
            metrics['measurement_mae'] = 999.0
        
        # ATC metrics
        try:
            metrics['atc_r2'] = r2_score(true_atc, pred_atc)
            metrics['atc_mae'] = mean_absolute_error(true_atc, pred_atc)
        except:
            metrics['atc_r2'] = 0.0
            metrics['atc_mae'] = 999.0
        
        return metrics

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        running_measurement_loss = 0.0
        running_atc_loss = 0.0
        
        all_predictions = {'measurements': [], 'atc_score': []}
        all_targets = {'measurements': [], 'atc_score': []}
        
        pbar = tqdm(self.train_loader, desc='Training')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            side_img = batch['side'].to(self.device, non_blocking=True)
            back_img = batch['back'].to(self.device, non_blocking=True)
            udder_img = batch['udder'].to(self.device, non_blocking=True)
            measurements = batch['measurements'].to(self.device, non_blocking=True)
            atc_scores = batch['atc_score'].to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(side_img, back_img, udder_img)
            
            # Calculate loss
            targets = {
                'measurements': measurements,
                'atc_score': atc_scores
            }
            
            loss_dict = self.criterion(predictions, targets)
            total_loss = loss_dict['total_loss']
            
            # Backward pass
            total_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Update running losses
            running_loss += total_loss.item()
            running_measurement_loss += loss_dict['measurement_loss'].item()
            running_atc_loss += loss_dict['atc_loss'].item()
            
            # Store predictions for metrics calculation
            all_predictions['measurements'].append(predictions['measurements'])
            all_predictions['atc_score'].append(predictions['atc_score'])
            all_targets['measurements'].append(measurements)
            all_targets['atc_score'].append(atc_scores)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{total_loss.item():.4f}",
                'Meas': f"{loss_dict['measurement_loss'].item():.4f}",
                'ATC': f"{loss_dict['atc_loss'].item():.4f}"
            })
        
        # Calculate epoch metrics
        if all_predictions['measurements']:
            epoch_predictions = {
                'measurements': torch.cat(all_predictions['measurements'], dim=0),
                'atc_score': torch.cat(all_predictions['atc_score'], dim=0)
            }
            epoch_targets = {
                'measurements': torch.cat(all_targets['measurements'], dim=0),
                'atc_score': torch.cat(all_targets['atc_score'], dim=0)
            }
            epoch_metrics = self.calculate_metrics(epoch_predictions, epoch_targets)
        else:
            epoch_metrics = {'measurement_r2': 0.0, 'measurement_mae': 999.0, 'atc_r2': 0.0, 'atc_mae': 999.0}
        
        return (
            running_loss / len(self.train_loader),
            running_measurement_loss / len(self.train_loader),
            running_atc_loss / len(self.train_loader),
            epoch_metrics
        )
    
    def validate_epoch(self):
        self.model.eval()
        running_loss = 0.0
        running_measurement_loss = 0.0
        running_atc_loss = 0.0
        
        all_predictions = {'measurements': [], 'atc_score': []}
        all_targets = {'measurements': [], 'atc_score': []}
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            
            for batch in pbar:
                # Move data to device
                side_img = batch['side'].to(self.device, non_blocking=True)
                back_img = batch['back'].to(self.device, non_blocking=True)
                udder_img = batch['udder'].to(self.device, non_blocking=True)
                measurements = batch['measurements'].to(self.device, non_blocking=True)
                atc_scores = batch['atc_score'].to(self.device, non_blocking=True)
                
                # Forward pass
                predictions = self.model(side_img, back_img, udder_img)
                
                # Calculate loss
                targets = {
                    'measurements': measurements,
                    'atc_score': atc_scores
                }
                
                loss_dict = self.criterion(predictions, targets)
                
                # Update running losses
                running_loss += loss_dict['total_loss'].item()
                running_measurement_loss += loss_dict['measurement_loss'].item()
                running_atc_loss += loss_dict['atc_loss'].item()
                
                # Store predictions for metrics calculation
                all_predictions['measurements'].append(predictions['measurements'])
                all_predictions['atc_score'].append(predictions['atc_score'])
                all_targets['measurements'].append(measurements)
                all_targets['atc_score'].append(atc_scores)
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f"{loss_dict['total_loss'].item():.4f}",
                    'Meas': f"{loss_dict['measurement_loss'].item():.4f}",
                    'ATC': f"{loss_dict['atc_loss'].item():.4f}"
                })
        
        # Calculate epoch metrics
        if all_predictions['measurements']:
            epoch_predictions = {
                'measurements': torch.cat(all_predictions['measurements'], dim=0),
                'atc_score': torch.cat(all_predictions['atc_score'], dim=0)
            }
            epoch_targets = {
                'measurements': torch.cat(all_targets['measurements'], dim=0),
                'atc_score': torch.cat(all_targets['atc_score'], dim=0)
            }
            epoch_metrics = self.calculate_metrics(epoch_predictions, epoch_targets)
        else:
            epoch_metrics = {'measurement_r2': 0.0, 'measurement_mae': 999.0, 'atc_r2': 0.0, 'atc_mae': 999.0}
        
        return (
            running_loss / len(self.val_loader),
            running_measurement_loss / len(self.val_loader),
            running_atc_loss / len(self.val_loader),
            epoch_metrics
        )
    
    def train(self):
        print("🚀 Starting improved training...")
        print("="*60)
        
        best_val_loss = float('inf')
        best_measurement_r2 = -float('inf')
        
        for epoch in range(Config.EPOCHS):
            print(f"\n🔄 Epoch {epoch+1}/{Config.EPOCHS}")
            print("-" * 50)
            
            # Training phase
            train_loss, train_meas_loss, train_atc_loss, train_metrics = self.train_epoch()
            
            # Validation phase
            val_loss, val_meas_loss, val_atc_loss, val_metrics = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Store losses and metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_measurement_losses.append(train_meas_loss)
            self.val_measurement_losses.append(val_meas_loss)
            self.train_atc_losses.append(train_atc_loss)
            self.val_atc_losses.append(val_atc_loss)
            self.train_metrics.append(train_metrics)
            self.val_metrics.append(val_metrics)
            
            # Print epoch results
            print(f"📊 LOSS SUMMARY:")
            print(f"   Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"   Train Meas: {train_meas_loss:.4f} | Val Meas: {val_meas_loss:.4f}")
            print(f"   Train ATC: {train_atc_loss:.4f} | Val ATC: {val_atc_loss:.4f}")
            
            print(f"📈 METRICS SUMMARY:")
            print(f"   Measurement R²: Train {train_metrics['measurement_r2']:.4f} | Val {val_metrics['measurement_r2']:.4f}")
            print(f"   Measurement MAE: Train {train_metrics['measurement_mae']:.2f} | Val {val_metrics['measurement_mae']:.2f}")
            print(f"   ATC R²: Train {train_metrics['atc_r2']:.4f} | Val {val_metrics['atc_r2']:.4f}")
            
            print(f"⚙️  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model based on validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_best_model(epoch + 1, val_loss, val_metrics)
                print(f"🎯 Best model saved with validation loss: {val_loss:.4f}")
            
            # Also save model if measurement R² improved significantly
            if val_metrics['measurement_r2'] > best_measurement_r2 + 0.01:
                best_measurement_r2 = val_metrics['measurement_r2']
                torch.save(self.model.state_dict(), 'best_measurement_model.pth')
                print(f"📊 Best measurement model saved with R²: {val_metrics['measurement_r2']:.4f}")
            
            # Early stopping check
            self.early_stopping(val_loss, self.model)
            if self.early_stopping.early_stop:
                print("⏹️  Early stopping triggered")
                break
        
        # Save final model
        torch.save(self.model.state_dict(), Config.MODEL_PATH)
        
        # Plot training history
        self.plot_training_history()
        
        # Save training history
        self.save_training_history()
        
        print("✅ Training completed!")
        print(f"📈 Best validation R²: {best_measurement_r2:.4f}")
        print(f"📊 Final validation loss: {val_loss:.4f}")
    
    def save_best_model(self, epoch, val_loss, val_metrics):
        """Save the best model with all relevant information"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'val_metrics': val_metrics,
            'train_history': {
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_measurement_losses': self.train_measurement_losses,
                'val_measurement_losses': self.val_measurement_losses,
                'train_atc_losses': self.train_atc_losses,
                'val_atc_losses': self.val_atc_losses,
                'train_metrics': self.train_metrics,
                'val_metrics': self.val_metrics
            }
        }
        
        save_checkpoint(checkpoint, Config.BEST_MODEL_PATH)
    
    def save_training_history(self):
        """Save detailed training history"""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_measurement_losses': self.train_measurement_losses,
            'val_measurement_losses': self.val_measurement_losses,
            'train_atc_losses': self.train_atc_losses,
            'val_atc_losses': self.val_atc_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f'training_history_{timestamp}.pkl', 'wb') as f:
            pickle.dump(history, f)
        
        print(f"📊 Training history saved as training_history_{timestamp}.pkl")
    
    def plot_training_history(self):
        """Create comprehensive training history plots"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Total Loss
        axes[0, 0].plot(self.train_losses, label='Train Loss', color='blue')
        axes[0, 0].plot(self.val_losses, label='Val Loss', color='orange')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Measurement Loss
        axes[0, 1].plot(self.train_measurement_losses, label='Train Measurement', color='blue')
        axes[0, 1].plot(self.val_measurement_losses, label='Val Measurement', color='orange')
        axes[0, 1].set_title('Measurement Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # ATC Loss
        axes[0, 2].plot(self.train_atc_losses, label='Train ATC', color='blue')
        axes[0, 2].plot(self.val_atc_losses, label='Val ATC', color='orange')
        axes[0, 2].set_title('ATC Score Loss')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # Measurement R² (if metrics available)
        if self.train_metrics and self.val_metrics:
            train_measurement_r2 = [m['measurement_r2'] for m in self.train_metrics]
            val_measurement_r2 = [m['measurement_r2'] for m in self.val_metrics]
            axes[1, 0].plot(train_measurement_r2, label='Train R²', color='green')
            axes[1, 0].plot(val_measurement_r2, label='Val R²', color='red')
            axes[1, 0].set_title('Measurement R² Score')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('R² Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Measurement MAE
            train_measurement_mae = [m['measurement_mae'] for m in self.train_metrics]
            val_measurement_mae = [m['measurement_mae'] for m in self.val_metrics]
            axes[1, 1].plot(train_measurement_mae, label='Train MAE', color='green')
            axes[1, 1].plot(val_measurement_mae, label='Val MAE', color='red')
            axes[1, 1].set_title('Measurement MAE')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('MAE')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            # ATC R²
            train_atc_r2 = [m['atc_r2'] for m in self.train_metrics]
            val_atc_r2 = [m['atc_r2'] for m in self.val_metrics]
            axes[1, 2].plot(train_atc_r2, label='Train R²', color='purple')
            axes[1, 2].plot(val_atc_r2, label='Val R²', color='brown')
            axes[1, 2].set_title('ATC Score R²')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylabel('R² Score')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        else:
            # Hide unused subplots if no metrics
            for i in range(3):
                axes[1, i].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'training_history_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Training history plot saved as {filename}")
        plt.show()

if __name__ == "__main__":
    try:
        # Create and run trainer
        trainer = ImprovedTrainer()
        trainer.train()
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("1. Check if all required files exist (data_loader.py, model.py, utils.py, config.py)")
        print("2. Ensure your data directories contain the required images")
        print("3. Verify CUDA is available if using GPU")
        print("4. Check if sufficient disk space is available for model checkpoints")
        raise
