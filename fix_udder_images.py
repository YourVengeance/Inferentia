import os
from PIL import Image

def check_and_create_udder_images():
    """Check udder directory and create dummy images if needed"""
    
    udder_dir = './data/udder_imgs/'
    
    # Create directory if it doesn't exist
    os.makedirs(udder_dir, exist_ok=True)
    
    # Check current contents
    if os.path.exists(udder_dir):
        files = os.listdir(udder_dir)
        print(f"Current files in {udder_dir}: {files}")
    else:
        print(f"Directory {udder_dir} doesn't exist. Creating...")
        
    # Create dummy udder images
    print("Creating dummy udder images...")
    
    for i in range(5):
        # Create different colored dummy images
        colors = [
            (200, 200, 200),  # Light gray
            (180, 180, 180),  # Gray
            (220, 200, 180),  # Beige
            (190, 170, 150),  # Brown-ish
            (210, 190, 170),  # Light brown
        ]
        
        dummy_img = Image.new('RGB', (224, 224), color=colors[i])
        
        # Add some simple patterns to make images slightly different
        # This is just for variety in dummy images
        
        filename = f'dummy_udder_{i+1}.png'
        filepath = os.path.join(udder_dir, filename)
        dummy_img.save(filepath)
        print(f"Created: {filename}")
    
    # List all files after creation
    files = os.listdir(udder_dir)
    print(f"\nFinal files in {udder_dir}: {files}")
    
    return True

if __name__ == "__main__":
    check_and_create_udder_images()
