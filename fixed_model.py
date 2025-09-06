import torch
import torch.nn as nn
import torchvision.models as models
from config import Config

class MultiViewCNN(nn.Module):
    def __init__(self, pretrained=True, dropout_rate=0.3):
        super(MultiViewCNN, self).__init__()
        
        # Initialize three separate CNN branches
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
            
        self.side_cnn = models.resnet18(weights=weights)
        self.back_cnn = models.resnet18(weights=weights)
        self.udder_cnn = models.resnet18(weights=weights)

        # Remove final classification layers
        self.side_cnn.fc = nn.Identity()
        self.back_cnn.fc = nn.Identity()
        self.udder_cnn.fc = nn.Identity()
        
        # Feature fusion with better architecture
        self.feature_fusion = nn.Sequential(
            nn.Linear(Config.FEATURE_SIZE * 3, Config.HIDDEN_SIZE * 4),
            nn.LayerNorm(Config.HIDDEN_SIZE * 4),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(Config.HIDDEN_SIZE * 4, Config.HIDDEN_SIZE * 2),
            nn.LayerNorm(Config.HIDDEN_SIZE * 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(Config.HIDDEN_SIZE * 2, Config.HIDDEN_SIZE),
            nn.LayerNorm(Config.HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(dropout_rate/4)
        )
        
        # Separate measurement prediction head (more capacity)
        self.measurement_head = nn.Sequential(
            nn.Linear(Config.HIDDEN_SIZE, Config.HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(dropout_rate/4),
            nn.Linear(Config.HIDDEN_SIZE, Config.HIDDEN_SIZE//2),
            nn.ReLU(),
            nn.Linear(Config.HIDDEN_SIZE//2, Config.OUTPUT_SIZE)
        )
        
        # ATC prediction head
        self.atc_head = nn.Sequential(
            nn.Linear(Config.HIDDEN_SIZE, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate/4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, side_img, back_img, udder_img):
        # Extract features
        side_feat = self.side_cnn(side_img)
        back_feat = self.back_cnn(back_img)
        udder_feat = self.udder_cnn(udder_img)
        
        # Combine features
        concat_feat = torch.cat((side_feat, back_feat, udder_feat), dim=1)
        
        # Process combined features
        fused_features = self.feature_fusion(concat_feat)
        
        # Generate predictions
        measurements = self.measurement_head(fused_features)
        atc_score = self.atc_head(fused_features) * 100  # Scale to 0-100
        
        return {
            'measurements': measurements,
            'atc_score': atc_score.squeeze()
        }

class ImprovedCombinedLoss(nn.Module):
    def __init__(self, measurement_weight=0.9, atc_weight=0.1):  # Higher weight for measurements
        super(ImprovedCombinedLoss, self).__init__()
        self.measurement_weight = measurement_weight
        self.atc_weight = atc_weight
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()  # Also use MAE for measurements
        
    def forward(self, predictions, targets):
        # Use both MSE and MAE for measurements (better for regression)
        measurement_mse = self.mse_loss(predictions['measurements'], targets['measurements'])
        measurement_mae = self.mae_loss(predictions['measurements'], targets['measurements'])
        measurement_loss = measurement_mse + measurement_mae
        
        atc_loss = self.mse_loss(predictions['atc_score'], targets['atc_score'])
        
        total_loss = (self.measurement_weight * measurement_loss + 
                     self.atc_weight * atc_loss)
        
        return {
            'total_loss': total_loss,
            'measurement_loss': measurement_loss,
            'atc_loss': atc_loss
        }
