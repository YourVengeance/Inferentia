# debug_model_output.py
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pickle
from model import MultiViewCNN
from config import Config

# Load model
device = Config.DEVICE
model = MultiViewCNN().to(device)
checkpoint = torch.load('best_cattle_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load scaler
with open('measurement_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("📊 SCALER STATISTICS:")
print(f"Scaler means: {scaler.mean_}")
print(f"Scaler scales: {scaler.scale_}")

# Load test image
transform = transforms.Compose([
    transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

side_img = Image.open('./data/side_view/33.png').convert('RGB')
back_img = Image.open('./data/back_view/33.png').convert('RGB') 
udder_img = Image.open('./data/udder_imgs/dummy_udder_1.png').convert('RGB')

side_tensor = transform(side_img).unsqueeze(0).to(device)
back_tensor = transform(back_img).unsqueeze(0).to(device)
udder_tensor = transform(udder_img).unsqueeze(0).to(device)

# Get model raw output
with torch.no_grad():
    predictions = model(side_tensor, back_tensor, udder_tensor)
    raw_measurements = predictions['measurements'].cpu().numpy()[0]

print(f"\n🤖 MODEL RAW OUTPUT:")
print(f"Raw measurements: {raw_measurements}")

print(f"\n🔄 DENORMALIZATION STEPS:")
# Step by step denormalization
print(f"1. Raw output: {raw_measurements}")
print(f"2. Reshape for scaler: {raw_measurements.reshape(1, -1)}")

denormalized = scaler.inverse_transform(raw_measurements.reshape(1, -1))[0]
print(f"3. After denormalization: {denormalized}")

# Compare with actual values for animal 33
actual_values = [138, 123, 180, 42, 450]  # From your Excel data
print(f"\n📋 COMPARISON:")
measurement_names = ['Oblique body length (cm)', 'Withers height(cm)', 
                    'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']

for i, name in enumerate(measurement_names):
    print(f"{name}:")
    print(f"  Actual: {actual_values[i]}")
    print(f"  Raw Model Output: {raw_measurements[i]:.6f}")
    print(f"  Denormalized: {denormalized[i]:.2f}")
    print()
