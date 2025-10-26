# predict_yolo.py
import argparse
from ultralytics import YOLO
from pathlib import Path
import cv2

def main(args):
    """
    Runs inference on a single image or a directory of images using a trained YOLO model.
    """
    # 1. Load the trained YOLO model
    print(f"Loading trained model from: {args.model_path}")
    model = YOLO(args.model_path)

    # 2. Define the output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Prediction results will be saved to: {output_dir}")

    # 3. Run prediction
    # The `model.predict()` function is powerful and can handle various sources.
    # We'll use the `save=True` argument to automatically save the results.
    results = model.predict(
        source=args.image_path,
        save=True,
        project=str(output_dir.parent), # The parent directory for the run folder
        name=output_dir.name,           # The name of the run folder itself
        exist_ok=True                   # Overwrite existing results in the folder
    )

    # The results are automatically saved, but you can also iterate through them
    # to get details if you need to perform other actions.
    num_predictions = 0
    for result in results:
        num_predictions += len(result.boxes)
    
    print("\n--- Prediction Complete ---")
    print(f"Processed image(s) from: {args.image_path}")
    print(f"Found a total of {num_predictions} objects.")
    print(f"Results with bounding boxes have been saved in the '{output_dir}' directory.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Make predictions on images using a trained YOLO model.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--model_path', 
        type=str, 
        required=True, 
        help="Path to the trained .pt model file (e.g., 'runs/detect/exp/weights/best.pt')."
    )
    
    parser.add_argument(
        '--image_path', 
        type=str, 
        required=True, 
        help="Path to the input image or a directory of images."
    )

    parser.add_argument(
        '--output_dir', 
        type=str, 
        default='runs/predict/results', 
        help="Directory to save the prediction results."
    )
    
    args = parser.parse_args()
    main(args)