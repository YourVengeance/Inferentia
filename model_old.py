import torch
import torch.nn as nn
import torchvision.models as models
from config import Config

class MultiViewCNN(nn.Module):
    def __init__(self, pretrained=True, dropout_rate=0.5):
        super(MultiViewCNN, self).__init__()
        
        # Initialize three separate CNN branches for different views
        # Updated to use weights parameter instead of deprecated pretrained
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
            
        self.side_cnn = models.resnet18(weights=weights)
        self.back_cnn = models.resnet18(weights=weights)
        self.udder_cnn = models.resnet18(weights=weights)

        # Remove the final classification layers to get feature extractors
        self.side_cnn.fc = nn.Identity()
        self.back_cnn.fc = nn.Identity()
        self.udder_cnn.fc = nn.Identity()
        
        # Combined feature processing - using LayerNorm instead of BatchNorm to avoid batch size issues
        self.feature_fusion = nn.Sequential(
            nn.Linear(Config.FEATURE_SIZE * 3, Config.HIDDEN_SIZE * 2),
            nn.LayerNorm(Config.HIDDEN_SIZE * 2),  # Changed from BatchNorm1d
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(Config.HIDDEN_SIZE * 2, Config.HIDDEN_SIZE),
            nn.LayerNorm(Config.HIDDEN_SIZE),  # Changed from BatchNorm1d
            nn.ReLU(),
            nn.Dropout(dropout_rate/2)
        )
        
        # Separate heads for different predictions
        self.measurement_head = nn.Sequential(
            nn.Linear(Config.HIDDEN_SIZE, Config.OUTPUT_SIZE),
        )
        
        self.atc_head = nn.Sequential(
            nn.Linear(Config.HIDDEN_SIZE, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate/4),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0 and 1, will be scaled to 0-100
        )

    def forward(self, side_img, back_img, udder_img):
        # Extract features from each view
        side_feat = self.side_cnn(side_img)  # [batch_size, 512]
        back_feat = self.back_cnn(back_img)  # [batch_size, 512]
        udder_feat = self.udder_cnn(udder_img)  # [batch_size, 512]
        
        # Combine features
        concat_feat = torch.cat((side_feat, back_feat, udder_feat), dim=1)  # [batch_size, 3*512]
        
        # Process combined features
        fused_features = self.feature_fusion(concat_feat)
        
        # Generate predictions
        measurements = self.measurement_head(fused_features)
        atc_score = self.atc_head(fused_features) * 100  # Scale to 0-100
        
        return {
            'measurements': measurements,
            'atc_score': atc_score.squeeze()
        }

class CombinedLoss(nn.Module):
    def __init__(self, measurement_weight=0.7, atc_weight=0.3):
        super(CombinedLoss, self).__init__()
        self.measurement_weight = measurement_weight
        self.atc_weight = atc_weight
        self.mse_loss = nn.MSELoss()
        
    def forward(self, predictions, targets):
        measurement_loss = self.mse_loss(predictions['measurements'], targets['measurements'])
        atc_loss = self.mse_loss(predictions['atc_score'], targets['atc_score'])
        
        total_loss = (self.measurement_weight * measurement_loss + 
                     self.atc_weight * atc_loss)
        
        return {
            'total_loss': total_loss,
            'measurement_loss': measurement_loss,
            'atc_loss': atc_loss
        }
