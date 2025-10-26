# evaluate.py
import torch
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import pandas as pd

from src import data_setup, model_definitions
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# NEW: Import the mAP metric from torchmetrics
from torchmetrics.detection import MeanAveragePrecision

from src import data_setup, model_definitions, utils # <-- Add utils

def main(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Running evaluation on device: {device}")

    # 1. Initialize Model Architecture and Load Trained Weights
    model_path = Path(args.model_path)

    is_yolo = 'yolo' in str(model_path).lower()

    if is_yolo:
        model = model_definitions.load_yolo_model(model_path.name, weights_path=model_path)
        logging.info(f"Loaded trained YOLO model from {model_path}")
    else:
        model_name = cfg['model_params']['name']
        class_names = cfg['data']['class_names']
        num_classes = len(class_names)
        
        model_func = model_definitions.AVAILABLE_MODELS[model_name]
        model = model_func(weights=None) # Load shell

        # Adapt head
        if 'fasterrcnn' in model_name:
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        else:
            raise NotImplementedError(f"Head adaptation for {model_name} not implemented.")

        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device)
        logging.info(f"Loaded trained torchvision model from {model_path}")
    model.eval()
    logging.info(f"Loaded trained model weights from {model_path}")

    vis_dir = model_path.parent / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    logging.info(f"Saving visualization images to: {vis_dir}")

    # 2. Prepare Data
    # We only need the test loader for evaluation
    _, test_loader, class_names_from_data = data_setup.prepare_data(cfg, device) # <-- Capture class names
    vis_count = 0
    max_vis_images = 5 # How many images to save
    # 3. Initialize Metric
    metric = MeanAveragePrecision(box_format='xyxy')

    # 4. Run Evaluation Loop
    with torch.no_grad():
        for i, (images, targets) in enumerate(tqdm(test_loader, desc="Evaluating")):
            if is_yolo:
                # YOLO model expects a list of numpy arrays or file paths
                # We need to denormalize the tensor images from the dataloader
                images_for_yolo = []
                for img_tensor in images:
                    img = img_tensor.permute(1, 2, 0).cpu().numpy()
                    img = (img * 255).astype('uint8')
                    images_for_yolo.append(img)
                
                yolo_preds = model(images_for_yolo, verbose=False)

                # Convert YOLO results to the format torchmetrics expects
                predictions = []
                for res in yolo_preds:
                    predictions.append({
                        'boxes': res.boxes.xyxy.to(device),
                        'scores': res.boxes.conf.to(device),
                        'labels': res.boxes.cls.to(device).int(),
                    })

            else: # Your existing logic for torchvision models
                images_to_device = list(img.to(device) for img in images)
                predictions = model(images_to_device)

            # --- The rest of your script from here is the SAME ---
            targets_to_device = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            
            
            # --- ADD THIS VISUALIZATION BLOCK ---
            if vis_count < max_vis_images:
                # Visualize the first image in the batch
                utils.visualize_predictions(
                    image_tensor=images[0], # The original tensor before moving to device
                    predictions=predictions[0],
                    targets=targets[0],
                    class_names=class_names, # Use class_names from your config
                    save_path=vis_dir / f"result_{i}_batch_0.jpg"
                )
                vis_count += 1
            
            # Format targets for the metric
            # The metric expects boxes in 'xyxy' format and integer labels
            formatted_targets = []
            for t in targets_to_device: # <-- SOLUTION: Use the tensors already on the GPU
                formatted_targets.append({
                    "boxes": t["boxes"],
                    "labels": t["labels"],
                })

            # Update the metric with the predictions and ground truth
            metric.update(predictions, formatted_targets)

    # 5. Compute and process the final results
    results = metric.compute()

    # Create a dictionary to hold processed data
    report_data = {}
    for key, value in results.items():
        # Check if the tensor is a scalar (has only one element)
        if value.numel() == 1:
            report_data[key] = value.item()
        else:
            # If it has multiple elements (like per-class scores), convert to a list
            report_data[key] = value.cpu().tolist()

    # Convert the processed dictionary to a Pandas Series, then to a DataFrame
    # This correctly handles both single numbers and lists in the output
    results_s = pd.Series(report_data, name='value')
    results_df = results_s.to_frame()

    print("\n--- Evaluation Report (mAP) ---")
    print(results_df)

    report_path = model_path.parent / "evaluation_report.txt"
    results_df.to_csv(report_path, header=True)
    logging.info(f"Evaluation report saved to: {report_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained object detection model.")
    parser.add_argument('--model_path', type=str, required=True, help="Path to the trained .pth model file.")
    # --- THIS IS THE CORRECTED LINE ---
    parser.add_argument('--config', type=str, default="config_od.yaml", help="Path to the configuration file.")
    args = parser.parse_args()
    main(args)