# train_yolo.py
from ultralytics import YOLO
import yaml

def main():
    # 1. Load a pre-trained YOLO model (e.g., yolov8n.pt for nano)
    # The library will automatically download it.
    model = YOLO('yolo11n.pt') 

    # 2. Load data configuration
    with open("config_od.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    # 3. Train the model using the built-in trainer
    # The ultralytics trainer is highly optimized!
    results = model.train(
        data='dataset.yaml',  # <-- IMPORTANT: Create this file (see below)
        epochs=50,
        imgsz=cfg['data_params']['image_size'],
        batch=cfg['data_params']['batch_size'],
        name='yolo11n_fruit_detection' # Name for the output folder
    )

if __name__ == '__main__':
    main()