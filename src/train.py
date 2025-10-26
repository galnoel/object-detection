# src/train.py
import torch
import logging
from tqdm import tqdm
from . import engine, utils

def train(cfg, model, train_loader, test_loader, optimizer, scheduler, device, scaler):
    """The main training loop for object detection."""
    results = {"train_loss": [], "test_loss": []}
    epochs = cfg['train_params']['epochs']
    model_path = cfg['outputs']['model_path']
    best_test_loss = float('inf') # Initialize with a high value

    logging.info(f"Starting training for {epochs} epochs...")
    for epoch in tqdm(range(epochs), desc="Epochs"):
        train_loss = engine.train_step(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler
        )
        test_loss = engine.test_step(
            model=model,
            dataloader=test_loader,
            device=device
        )

        if scheduler:
            scheduler.step()

        log_message = (
          f"Epoch: {epoch+1:02d} | "
          f"Train Loss: {train_loss:.4f} | "
          f"Test Loss: {test_loss:.4f}"
        )
        if scheduler:
            log_message += f" | LR: {optimizer.param_groups[0]['lr']:.6f}"
        logging.info(log_message)

        results["train_loss"].append(train_loss)
        results["test_loss"].append(test_loss)

        # Save the best model based on the lowest validation loss
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            utils.save_model(model, model_path)
            logging.info(f"New best model saved to {model_path} (Test Loss: {best_test_loss:.4f})")

    logging.info("Training process finished.")
    return results