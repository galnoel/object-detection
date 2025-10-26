# src/engine.py
import torch
import logging
from torch.cuda.amp import autocast

def train_step(model, dataloader, optimizer, device, scaler):
    """Performs a single training step for object detection."""
    model.train()
    total_loss = 0.0
    
    for images, targets in dataloader:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # The model returns a dictionary of losses in train mode
        with autocast():
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
        
        optimizer.zero_grad()
        scaler.scale(losses).backward()
        # Optional: Clip gradients to prevent them from exploding
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Scaler steps the optimizer
        scaler.step(optimizer)
        # Update the scale for next iteration
        scaler.update()
        
        total_loss += losses.item()
        
    avg_loss = total_loss / len(dataloader)
    return avg_loss

def test_step(model, dataloader, device):
    """Performs a single validation step to calculate loss."""
    model.train() # Set to train to get loss, but no backprop
    total_loss = 0.0

    with torch.no_grad(): # Use no_grad for inference-like part
        for images, targets in dataloader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Get loss dictionary
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            total_loss += losses.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss