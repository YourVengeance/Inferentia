import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pandas as pd
import json
from datetime import datetime

from model import MultiViewCNN
from config import Config

class CattleATCPredictor:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Config.BEST_MODEL_PATH
            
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
        
        # Transform for inference
        self.transform = transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Load measurement statistics for denormalization if needed
        self.measurement_names = [
            'Oblique body length (cm)', 'Withers height(cm)', 
            'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)'
        ]
    
    def load_image(self, img_path):
        """Load and preprocess a single image"""
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0)  # Add batch dimension
            return img_tensor.to(self.device)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return None
    
    def predict_single(self, side_path, back_path, udder_path):
        """Predict ATC score for a single animal"""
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
        measurements = predictions['measurements'].cpu().numpy()[0]
        atc_score = predictions['atc_score'].cpu().numpy().item()
        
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
    
    def predict_batch(self, image_data_list):
        """Predict ATC scores for multiple animals"""
        results = []
        
        for i, data in enumerate(image_data_list):
            try:
                result = self.predict_single(
                    data['side_path'], 
                    data['back_path'], 
                    data['udder_path']
                )
                result['id'] = data.get('id', i)
                results.append(result)
                print(f"Processed animal {i+1}/{len(image_data_list)}")
            except Exception as e:
                print(f"Error processing animal {i+1}: {e}")
                results.append({
                    'id': data.get('id', i),
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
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
    
    def save_results(self, results, output_path):
        """Save prediction results to file"""
        if output_path.endswith('.json'):
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
        elif output_path.endswith('.csv'):
            # Flatten results for CSV
            flat_results = []
            for result in results:
                if 'error' not in result:
                    flat_result = {
                        'id': result.get('id', ''),
                        'atc_score': result['atc_score'],
                        'grade': result['classification']['grade'],
                        'category': result['classification']['category'],
                        'timestamp': result['timestamp']
                    }
                    # Add measurements
                    flat_result.update(result['predicted_measurements'])
                    flat_results.append(flat_result)
            
            df = pd.DataFrame(flat_results)
            df.to_csv(output_path, index=False)
        
        print(f"Results saved to: {output_path}")

def main():
    """Example usage of the predictor"""
    predictor = CattleATCPredictor()
    
    # Single prediction example
    try:
        result = predictor.predict_single(
            side_path='./data/side_view/1.png',
            back_path='./data/back_view/1.png',
            udder_path='./data/udder/udder_001.png'
        )
        
        print("Single Prediction Result:")
        print(f"ATC Score: {result['atc_score']}")
        print(f"Grade: {result['classification']['grade']}")
        print(f"Category: {result['classification']['category']}")
        print("\nPredicted Measurements:")
        for measurement, value in result['predicted_measurements'].items():
            print(f"  {measurement}: {value}")
    
    except Exception as e:
        print(f"Error in single prediction: {e}")
    
    # Batch prediction example
    image_data_list = [
        {
            'id': 'animal_001',
            'side_path': './data/side_view/1.png',
            'back_path': './data/back_view/1.png',
            'udder_path': './data/udder/udder_001.png'
        },
        {
            'id': 'animal_002',
            'side_path': './data/side_view/2.png',
            'back_path': './data/back_view/2.png',
            'udder_path': './data/udder/udder_002.png'
        }
    ]
    
    try:
        batch_results = predictor.predict_batch(image_data_list)
        predictor.save_results(batch_results, 'atc_predictions.json')
        predictor.save_results(batch_results, 'atc_predictions.csv')
        
        print(f"\nBatch prediction completed for {len(batch_results)} animals")
    
    except Exception as e:
        print(f"Error in batch prediction: {e}")

if __name__ == "__main__":
    main()
