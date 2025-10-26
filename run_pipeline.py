# run_od_pipeline.py
import yaml
import logging
from datetime import datetime
from pathlib import Path
import torch
import time

from src import data_setup, train, utils, model_definitions
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.models.detection.ssd import SSDHead

def setup_logging(log_file):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )

def main():
    start_time = time.time()
    with open("config_od.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    framework = cfg['framework']
    if framework == "torchvision":
        model_name_for_folder = cfg['model_params']['torchvision_model_name']
    elif framework == "ultralytics":
        # Get model base name, e.g., "yolov8n" from "yolov8n.pt"
        model_name_for_folder = Path(cfg['model_params']['yolo_model_name']).stem
    else:
        raise ValueError(f"Framework '{framework}' not supported.")

    # model_name_for_folder = cfg['model_params']['name']
    run_folder_name = f"{model_name_for_folder}_{run_timestamp}"
    base_output_dir = Path(cfg['outputs']['base_dir'])
    run_folder_path = base_output_dir / run_folder_name
    run_folder_path.mkdir(parents=True, exist_ok=True)

    for key, path_template in cfg['outputs'].items():
        if isinstance(path_template, str) and "{run_folder}" in path_template:
            cfg['outputs'][key] = path_template.format(run_folder=run_folder_path)

    setup_logging(cfg['outputs']['log_file'])
    logging.info("Configuration loaded and logging set up.")
    logging.info(f"All outputs for this run will be saved in: {run_folder_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    logging.info("Starting data preparation...")
    train_loader, test_loader, class_names = data_setup.prepare_data(cfg, device)
    logging.info(f"Data preparation complete. Found {len(class_names)} classes.")

    # --- 5. Initialize the Model ---
    model_name_cfg = cfg['model_params']['name']
    num_classes = len(class_names)
    logging.info(f"Initializing model: {model_name_cfg}")

    # Load a model pre-trained on COCO
    model_func = model_definitions.AVAILABLE_MODELS[model_name_cfg]
    model = model_func(weights='DEFAULT')

    # --- Adapt the model head for your number of classes ---
    if 'fasterrcnn' in model_name_cfg:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    elif 'retinanet' in model_name_cfg:
        # Get the number of anchors from the original head
        num_anchors = model.head.classification_head.num_anchors
        # Get the input channels for the classification head
        in_channels = model.head.classification_head.conv[0].in_channels
        # Create a new head
        model.head.classification_head = RetinaNetHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes
    )
    elif 'ssd' in model_name_cfg:
        # Get in_channels from the original head
        in_channels = [c.in_channels for c in model.head.classification_head.module_list]
        # Get num_anchors from the original head
        num_anchors = model.anchor_generator.num_anchors_per_location()
        # Create new head
        model.head.classification_head = SSDHead(in_channels, num_anchors, num_classes)
    # --------------------
    else:
        raise NotImplementedError(f"Head adaptation for {model_name_cfg} is not implemented.")

    model.to(device)
    logging.info(f"Model '{model_name_cfg}' initialized and moved to '{device}'.")

    # --- 6. Initialize Optimizer and Scheduler ---
    optimizer_name = cfg['train_params']['optimizer']
    learning_rate = cfg['train_params']['learning_rate']
    
    # Use model.parameters() to ensure all parameters are passed to the optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    
    if optimizer_name.lower() == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=learning_rate)
    else:
        optimizer = torch.optim.Adam(params, lr=learning_rate)
    logging.info(f"Using {optimizer_name} optimizer with learning rate: {learning_rate}")

    scheduler_cfg = cfg['train_params'].get('scheduler', {})
    scheduler_name = scheduler_cfg.get('name', 'None')
    scheduler = None
    if scheduler_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **scheduler_cfg.get('params', {}))
        logging.info("Using CosineAnnealingLR scheduler.")

    scaler = torch.cuda.amp.GradScaler()
    logging.info("Using mixed precision training with GradScaler.")
    
    # --- 7. Start Training ---
    results = train.train(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        scaler=scaler
    )
    
    # --- 8. Save results ---
    utils.save_report(results, cfg['outputs']['report_path'])
    utils.plot_and_save_loss_curves(results, cfg['outputs']['training_curves_plot_path'])
    
    end_time = time.time()
    duration_seconds = end_time - start_time
    minutes = int(duration_seconds // 60)
    seconds = int(duration_seconds % 60)
    logging.info("="*50)
    logging.info(f"PIPELINE EXECUTION COMPLETE")
    logging.info(f"Total duration: {minutes} minutes and {seconds} seconds.")
    logging.info(f"All artifacts for the run are saved in: {run_folder_path}")
    logging.info("="*50)

if __name__ == '__main__':
    main()