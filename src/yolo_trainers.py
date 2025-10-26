# trainers/yolo_trainer.py
from ultralytics import YOLO

def train_yolo_model(cfg, run_folder_path):
    """
    Trains an object detection model using ultralytics YOLO.
    """
    print("--- Starting YOLO (ultralytics) training ---")

    # 1. Load the YOLO model from config
    model_name = cfg['model_params']['yolo_model_name']
    model = YOLO(model_name)

    # 2. Train the model
    results = model.train(
        data=cfg['data']['yolo_dataset_yaml'],
        epochs=cfg['train_params']['epochs'],
        imgsz=cfg['data_params']['image_size'],
        batch=cfg['data_params']['batch_size'],
        project=cfg['outputs']['base_dir'], # Tell YOLO to save in our base folder
        name=run_folder_path.name,         # Tell YOLO to use our unique run folder name
        exist_ok=True                      # Prevent errors if folder already exists
    )
    print("--- YOLO training complete ---")
    return results