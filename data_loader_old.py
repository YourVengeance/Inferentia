import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random
from sklearn.model_selection import train_test_split
from config import Config

class CattleDataset(Dataset):
    def __init__(self, img_dir_side, img_dir_back, img_dir_udder, excel_file, 
                 indices=None, transform=None, is_training=True):
        self.img_dir_side = img_dir_side
        self.img_dir_back = img_dir_back
        self.img_dir_udder = img_dir_udder
        self.transform = transform
        self.is_training = is_training
        
        # Load data
        self.data = pd.read_excel(excel_file)
        
        # Get available images
        self.side_images = sorted([f for f in os.listdir(img_dir_side) if f.endswith('.png')])
        self.back_images = sorted([f for f in os.listdir(img_dir_back) if f.endswith('.png')])
        
        # Handle udder images - create dummy if empty
        if os.path.exists(img_dir_udder) and os.listdir(img_dir_udder):
            self.udder_images = sorted([f for f in os.listdir(img_dir_udder) if f.endswith('.png')])
        else:
            print("Warning: No udder images found. Creating dummy udder images...")
            self.udder_images = []
            self.create_dummy_udder_images()
        
        # Filter data to only include samples where both side and back images exist
        self.valid_data = self.filter_valid_samples()
        
        # Apply indices filter if provided
        if indices is not None:
            self.valid_data = self.valid_data.iloc[indices].reset_index(drop=True)
        
        print(f"Valid samples after filtering: {len(self.valid_data)}")
        
        # Normalize measurements for better training
        self.measurement_stats = self._calculate_stats()
    
    def create_dummy_udder_images(self):
        """Create dummy udder images if none exist"""
        os.makedirs(self.img_dir_udder, exist_ok=True)
        
        # Create a simple dummy image (white image)
        dummy_img = Image.new('RGB', (224, 224), color='white')
        dummy_path = os.path.join(self.img_dir_udder, 'dummy_udder.png')
        dummy_img.save(dummy_path)
        
        self.udder_images = ['dummy_udder.png']
        print(f"Created dummy udder image: {dummy_path}")
    
    def filter_valid_samples(self):
        """Filter data to only include samples with existing images"""
        valid_samples = []
        
        for _, row in self.data.iterrows():
            num = row['Num']
            side_exists = f'{num}.png' in self.side_images
            back_exists = f'{num}.png' in self.back_images
            
            if side_exists and back_exists:
                valid_samples.append(row)
            else:
                print(f"Skipping sample {num}: side_exists={side_exists}, back_exists={back_exists}")
        
        return pd.DataFrame(valid_samples).reset_index(drop=True)
    
    def _calculate_stats(self):
        measurements = ['Oblique body length (cm)', 'Withers height(cm)', 
                       'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']
        stats = {}
        for measurement in measurements:
            stats[measurement] = {
                'mean': self.valid_data[measurement].mean(),
                'std': self.valid_data[measurement].std()
            }
        return stats
    
    def _normalize_measurements(self, measurements):
        normalized = []
        measurement_names = ['Oblique body length (cm)', 'Withers height(cm)', 
                           'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']
        
        for i, name in enumerate(measurement_names):
            mean = self.measurement_stats[name]['mean']
            std = self.measurement_stats[name]['std']
            normalized.append((measurements[i] - mean) / std)
        
        return np.array(normalized, dtype=np.float32)
    
    def _calculate_atc_score(self, measurements):
        """Calculate ATC score based on measurements"""
        normalized_measurements = self._normalize_measurements(measurements)
        
        # Apply weights to get final ATC score
        weights = list(Config.ATC_WEIGHTS.values())
        atc_score = np.sum(normalized_measurements * weights)
        
        # Scale to 0-100 range
        atc_score = max(0, min(100, (atc_score + 3) * 16.67))
        
        return atc_score

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        try:
            row = self.valid_data.iloc[idx]
            num = row['Num']
            
            # Load side image
            side_img_path = os.path.join(self.img_dir_side, f'{num}.png')
            side_image = Image.open(side_img_path).convert('RGB')

            # Load back image
            back_img_path = os.path.join(self.img_dir_back, f'{num}.png')
            back_image = Image.open(back_img_path).convert('RGB')

            # Load udder image
            if self.udder_images:
                if self.is_training:
                    udder_file = random.choice(self.udder_images)
                else:
                    udder_file = self.udder_images[idx % len(self.udder_images)]
                
                udder_img_path = os.path.join(self.img_dir_udder, udder_file)
                udder_image = Image.open(udder_img_path).convert('RGB')
            else:
                # Create a dummy udder image if none available
                udder_image = Image.new('RGB', (224, 224), color='white')

            # Apply transforms
            if self.transform:
                side_image = self.transform(side_image)
                back_image = self.transform(back_image)
                udder_image = self.transform(udder_image)

            # Get measurements
            measurements = row[['Oblique body length (cm)', 'Withers height(cm)', 
                              'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']].values.astype('float32')
            
            # Calculate ATC score
            atc_score = self._calculate_atc_score(measurements)
            
            return {
                'side': side_image, 
                'back': back_image, 
                'udder': udder_image, 
                'measurements': torch.tensor(measurements),
                'atc_score': torch.tensor(atc_score, dtype=torch.float32),
                'num': num
            }
            
        except Exception as e:
            print(f"Error loading data for index {idx}: {e}")
            # Return a dummy sample
            dummy_img = torch.zeros(3, Config.IMG_SIZE, Config.IMG_SIZE)
            return {
                'side': dummy_img,
                'back': dummy_img,
                'udder': dummy_img,
                'measurements': torch.zeros(5),
                'atc_score': torch.tensor(0.0),
                'num': -1
            }

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    return train_transform, val_transform

def create_data_loaders():
    # Create initial dataset to get valid samples
    temp_dataset = CattleDataset(
        Config.IMG_DIR_SIDE, Config.IMG_DIR_BACK, Config.IMG_DIR_UDDER,
        Config.EXCEL_FILE, transform=None
    )
    
    valid_count = len(temp_dataset)
    print(f"Total valid samples: {valid_count}")
    
    if valid_count < 10:
        raise ValueError(f"Not enough valid samples ({valid_count}). Need at least 10 samples.")
    
    # Create train/val split
    train_indices, val_indices = train_test_split(
        range(valid_count), test_size=max(0.15, 2/valid_count), random_state=42
    )
    
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = CattleDataset(
        Config.IMG_DIR_SIDE, Config.IMG_DIR_BACK, Config.IMG_DIR_UDDER,
        Config.EXCEL_FILE, indices=train_indices, transform=train_transform, is_training=True
    )
    
    val_dataset = CattleDataset(
        Config.IMG_DIR_SIDE, Config.IMG_DIR_BACK, Config.IMG_DIR_UDDER,
        Config.EXCEL_FILE, indices=val_indices, transform=val_transform, is_training=False
    )
    
    # Adjust batch size if needed
    train_batch_size = min(Config.BATCH_SIZE, len(train_dataset))
    val_batch_size = min(Config.BATCH_SIZE, len(val_dataset))
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=train_batch_size, shuffle=True, 
        num_workers=0, pin_memory=True, drop_last=True  # drop_last=True prevents batch size of 1
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=val_batch_size, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=True
    )
    
    return train_loader, val_loader
