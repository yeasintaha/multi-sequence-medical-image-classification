import torch
import torch.nn.functional as F

def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    # Iterate over batches
    for images, labels in loader:
        images = {k: v.to(device) for k, v in images.items()}
        labels = labels.to(device)

        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        with torch.cuda.amp.autocast():
            # Get the output from the model
            birads_pred, uncertainty = model(
                images['d0'], images['d1'], images['d2'], images['d3'], images['d4'], images['d5'],
                images['f1'], images['f2'], images['f3'], images['f4'], images['f5'],
                images['t1'], images['t2'], images['adc'], images['dif']
            )
            # print(birads_pred)
            
            # Compute the loss (using classification loss only)
            loss = criterion(birads_pred, labels)
            
            # Optionally, add a regularization loss for uncertainty (if needed)
            uncertainty_loss = F.mse_loss(uncertainty, torch.zeros_like(uncertainty))  # Regularize uncertainty
            total_loss = loss + 0.1 * uncertainty_loss  # Adjust the weight for uncertainty loss

        # Backward pass with gradient scaling
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Update metrics
        running_loss += total_loss.item() * labels.size(0)
        _, preds = torch.max(birads_pred, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    # Calculate epoch-level metrics
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc
