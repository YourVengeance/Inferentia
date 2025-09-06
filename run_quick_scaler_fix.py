# run_quick_scaler_fix.py
from data_loader import CattleDataset
from config import Config
import pickle

# Create dataset to generate correct scaler
temp_dataset = CattleDataset(
    Config.IMG_DIR_SIDE, Config.IMG_DIR_BACK, Config.IMG_DIR_UDDER,
    Config.EXCEL_FILE, transform=None
)

print("✅ Correct scaler regenerated and saved to measurement_scaler.pkl")
