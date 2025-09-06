import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pickle
from datetime import datetime
from fixed_model import MultiViewCNN
from config import Config

class FixedCattleATCPredictor:
    def __init__(self, model_path='best_cattle_model.pth', scaler_path='measurement_scaler.pkl'):
        self.device = Config.DEVICE
        self.model = MultiViewCNN().to(self.device)
        
        # Load trained model
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
            else:
                self.model.load_state_dict(checkpoint)
            print(f"Model loaded from: {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
        
        self.model.eval()
        
        # Load scaler for denormalization
        try:
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print("✅ Scaler loaded successfully")
        except Exception as e:
            print(f"❌ Error loading scaler: {e}")
            print("⚠️  Using model without proper denormalization")
            self.scaler = None
        
        # Transform for inference
        self.transform = transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.measurement_names = [
            'Oblique body length (cm)', 'Withers height(cm)', 
            'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)'
        ]
    
    def load_image(self, img_path):
        """Load and preprocess a single image"""
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0)
            return img_tensor.to(self.device)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return None
    
    def predict_single(self, side_path, back_path, udder_path):
        """Predict ATC score for a single animal with proper denormalization"""
        # Load images
        side_img = self.load_image(side_path)
        back_img = self.load_image(back_path)
        udder_img = self.load_image(udder_path)
        
        if any(img is None for img in [side_img, back_img, udder_img]):
            raise ValueError("Failed to load one or more images")
        
        # Make prediction
        with torch.no_grad():
            predictions = self.model(side_img, back_img, udder_img)
        
        # Extract results
        measurements_raw = predictions['measurements'].cpu().numpy()[0]
        atc_score = predictions['atc_score'].cpu().numpy().item()
        
        # Denormalize measurements if scaler is available
        if self.scaler is not None:
            measurements_denormalized = self.scaler.inverse_transform(measurements_raw.reshape(1, -1))[0]
            measurements = measurements_denormalized
        else:
            measurements = measurements_raw
            print("⚠️  Warning: No scaler available, using raw predictions")
        
        # Create result dictionary
        result = {
            'atc_score': round(atc_score, 2),
            'predicted_measurements': {
                name: round(float(measurements[i]), 2) 
                for i, name in enumerate(self.measurement_names)
            },
            'classification': self._classify_atc_score(atc_score),
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def _classify_atc_score(self, score):
        """Classify ATC score into categories"""
        if score >= 80:
            return {'grade': 'Excellent', 'category': 'Elite'}
        elif score >= 70:
            return {'grade': 'Very Good', 'category': 'Superior'}
        elif score >= 60:
            return {'grade': 'Good', 'category': 'Above Average'}
        elif score >= 50:
            return {'grade': 'Fair', 'category': 'Average'}
        else:
            return {'grade': 'Poor', 'category': 'Below Average'}
