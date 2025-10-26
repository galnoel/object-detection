# evaluate_yolo.py
import argparse
from ultralytics import YOLO
import yaml
from pathlib import Path
import pandas as pd
from tqdm import tqdm

def main(args):
    """
    Evaluates a trained YOLO model, calculates performance metrics,
    and generates a Kaggle-formatted submission.csv file.
    """
    model_path = Path(args.model_path)
    data_yaml_path = Path(args.data_yaml)
    
    # 1. Load the trained YOLO model
    print(f"\nLoading trained YOLO model from: {model_path}")
    model = YOLO(model_path)

    # 2. Load dataset configuration to get class names and validation path
    with open(data_yaml_path, 'r') as f:
        data_cfg = yaml.safe_load(f)
    class_names = data_cfg['names']
    validation_images_path = data_cfg['val']

    # Define the output directory (the model's run folder)
    output_dir = model_path.parents[1]
    
    # --- Part 1: Generate Kaggle Submission File ---
    print(f"\nRunning prediction on '{validation_images_path}' to generate submission file...")
    
    # Use model.predict() to get detailed results for each image
    results = model.predict(
        source=validation_images_path,
        stream=True,  # Use stream=True for memory efficiency with many images
        verbose=False # Suppress verbose output for a cleaner log
    )
    
    submission_data = []
    # Loop through prediction results with a progress bar
    for result in tqdm(results, desc="Formatting Predictions"):
        # ImageId is the filename without the extension
        image_id = Path(result.path).stem
        
        prediction_string_parts = []
        
        # Get boxes, scores, and class IDs
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        
        # Format each detection
        for i in range(len(boxes)):
            score = scores[i]
            if score >= args.confidence_threshold:
                class_name = class_names[class_ids[i]]
                xmin, ymin, xmax, ymax = boxes[i]
                
                # Format: class_name confidence x_min y_min x_max y_max
                part = f"{class_name} {score:.4f} {int(xmin)} {int(ymin)} {int(xmax)} {int(ymax)}"
                prediction_string_parts.append(part)
        
        # Join all detections for one image into a single string
        final_prediction_string = " ".join(prediction_string_parts)
        submission_data.append({'ImageId': image_id, 'PredictionString': final_prediction_string})

    # Create and save the submission DataFrame
    submission_df = pd.DataFrame(submission_data)
    submission_path = output_dir / "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    
    print(f"\n✅ Kaggle submission file saved to: {submission_path}")

    # --- Part 2: Run Standard Validation for Metrics ---
    print(f"\nRunning standard validation to calculate mAP metrics...")
    
    metrics = model.val(
        data=str(data_yaml_path),
        split='val',
        batch=args.batch_size
    )
    
    print("\n--- Evaluation Metrics ---")
    print(f"All metric plots have been saved to the model's run folder: {output_dir}")
    print(f"               mAP50-95: {metrics.box.map:.4f}")
    print(f"                  mAP50: {metrics.box.map50:.4f}")
    print(f"                  mAP75: {metrics.box.map75:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model and create a Kaggle submission file.")
    parser.add_argument(
        '--model_path', 
        type=str, 
        required=True, 
        help="Path to the trained .pt model file (e.g., 'runs/detect/exp/weights/best.pt')."
    )
    parser.add_argument(
        '--data_yaml', 
        type=str, 
        default='dataset.yaml', 
        help="Path to the dataset.yaml file."
    )
    parser.add_argument(
        '--confidence_threshold',
        type=float,
        default=0.25,
        help="Confidence threshold for including a detection in the submission file."
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help="Batch size for the validation metrics calculation."
    )
    args = parser.parse_args()
    main(args)