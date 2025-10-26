# src/model_definitions.py
import torchvision.models.detection as detection
from ultralytics import YOLO

# This dictionary is now the single source of truth for all OD models.
AVAILABLE_MODELS = {
    "fasterrcnn_resnet50_fpn_v2": lambda weights: detection.fasterrcnn_resnet50_fpn_v2(weights=weights),
    "retinanet_resnet50_fpn_v2": lambda weights: detection.retinanet_resnet50_fpn_v2(weights=weights),
    "ssd300_vgg16": lambda weights: detection.ssd300_vgg16(weights=weights),
    # Add other models from torchvision.models.detection here
}

def load_yolo_model(model_name: str, weights_path=None):
    """
    Loads a YOLO model from the ultralytics library.
    
    Args:
        model_name (str): The name of the YOLO model (e.g., 'yolov8n.pt').
        weights_path (str, optional): Path to custom trained weights. 
                                      If None, downloads pre-trained weights.
    """
    if weights_path:
        # Load from a local .pt file (after you've trained it)
        model = YOLO(weights_path)
    else:
        # Load a pre-trained model from ultralytics (will auto-download)
        model = YOLO(model_name)
    return model