import torch  
import numpy as np 

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels = []
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for images, labels in loader:
            images = {k: v.to(device) for k, v in images.items()}
            labels = labels.to(device)
            with torch.cuda.amp.autocast():
                output, _ = model(
                    images['d0'], images['d1'], images['d2'], images['d3'], images['d4'], images['d5'],
                    images['f1'], images['f2'], images['f3'], images['f4'], images['f5'],
                    images['t1'], images['t2'], images['adc'], images['dif']
                )
                
                loss = criterion(output, labels)
            running_loss += loss.item() * labels.size(0)
            _, preds = torch.max(output, 1)
            probs = torch.softmax(output, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_labels), np.array(all_preds), np.array(all_probs)