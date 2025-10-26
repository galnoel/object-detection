# download_yolo.py
import argparse
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

def download_model(model_name: str):
    """
    Downloads a specified YOLO model from the ultralytics library.
    
    The library handles caching, so it will only download if the file
    doesn't already exist locally.
    """
    # Ensure the model name ends with .pt
    if not model_name.endswith('.pt'):
        model_name += '.pt'
        
    print(f"\nAttempting to load/download '{model_name}'...")
    
    try:
        # Initializing the YOLO object with the model name triggers the download
        # if the model is not found in the local cache.
        model = YOLO(model_name)
        
        # The model is saved to a cache directory managed by the ultralytics library.
        # This print statement confirms that the process was successful.
        print(f"✅ Success! Model '{model_name}' is available for offline use.")
        # This prints the directory where settings and models are stored
        print(f"Ultralytics settings/cache directory: {SETTINGS}")
        
    except Exception as e:
        print(f"❌ Failed to download or load {model_name}. Error: {e}")
        print("Please ensure you have an internet connection and the model name is correct.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Download a pre-trained YOLO model for offline use.",
        formatter_class=argparse.RawTextHelpFormatter # For better help text formatting
    )
    
    parser.add_argument(
        'model_name', 
        type=str,
        help="""The name of the model to download.
Examples:
- yolov8n (for nano)
- yolov8s (for small)
- yolov8m (for medium)
- yolov8l (for large)
- yolov8x (for extra-large)
You can also specify segmentation or classification models:
- yolov8n-seg
- yolov8n-cls
"""
    )
    
    args = parser.parse_args()
    download_model(args.model_name)