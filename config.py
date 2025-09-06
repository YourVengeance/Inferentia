import torch

class Config:
    # Data paths
    IMG_DIR_SIDE = './data/side_view/'
    IMG_DIR_BACK = './data/back_view/'
    IMG_DIR_UDDER = './data/udder_imgs/'
    EXCEL_FILE = './data/measurements.xlsx'
    
    # Model parameters
    IMG_SIZE = 224
    BATCH_SIZE = 8
    LEARNING_RATE = 0.001
    EPOCHS = 30
    NUM_WORKERS = 2
    
    # Model architecture
    FEATURE_SIZE = 512  # ResNet18 feature size
    HIDDEN_SIZE = 256
    OUTPUT_SIZE = 5  # Number of measurements
    
    # Training parameters
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.2
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Model save path
    MODEL_PATH = 'multi_view_cattle_model.pth'
    BEST_MODEL_PATH = 'best_cattle_model.pth'
    
    # ATC scoring weights (can be adjusted based on domain knowledge)
    ATC_WEIGHTS = {
        'oblique_body_length': 0.25,
        'withers_height': 0.20,
        'heart_girth': 0.25,
        'hip_length': 0.15,
        'body_weight': 0.15
    }
