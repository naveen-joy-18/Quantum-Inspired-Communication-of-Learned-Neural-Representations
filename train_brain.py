import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from data_loader import ProteinDataset, collate_fn
from brain_model import BrainTransformer
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import os
import time

# Configuration
HDF5_PATH = r'c:\CIODS\Quantum_brain_AG\training_set.hdf'
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG_DIR = 'logs'
PLOT_DIR = 'plots'
CHECKPOINT_DIR = 'checkpoints'

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def calculate_metrics(y_true, y_pred_prob):
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = 0.5 # Handle case with only one class
        
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'accuracy': acc,
        'auc': auc,
        'precision': precision,
        'recall': recall, # Sensitivity
        'specificity': specificity
    }

def train():
    print(f"Using device: {DEVICE}")
    
    # Data Loading
    full_dataset = ProteinDataset(HDF5_PATH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Model Setup
    model = BrainTransformer().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Logging
    log_file = open(os.path.join(LOG_DIR, 'training_log.txt'), 'w')
    
    history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for features, labels, mask in train_loader:
            features, labels, mask = features.to(DEVICE), labels.to(DEVICE), mask.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(features, src_key_padding_mask=~mask) # Invert mask for Transformer (True=Ignore)
            
            # Flatten for loss calculation, considering only valid positions
            valid_outputs = outputs[mask]
            valid_labels = labels[mask]
            
            loss = criterion(valid_outputs, valid_labels.unsqueeze(1))
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels, mask in val_loader:
                features, labels, mask = features.to(DEVICE), labels.to(DEVICE), mask.to(DEVICE)
                outputs = model(features, src_key_padding_mask=~mask)
                
                valid_outputs = outputs[mask]
                valid_labels = labels[mask]
                
                loss = criterion(valid_outputs, valid_labels.unsqueeze(1))
                val_loss += loss.item()
                
                all_preds.extend(valid_outputs.cpu().numpy())
                all_labels.extend(valid_labels.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Metrics
        y_true = np.array(all_labels)
        y_pred_prob = np.array(all_preds)
        metrics = calculate_metrics(y_true, y_pred_prob)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_auc'].append(metrics['auc'])
        
        log_msg = (f"Epoch {epoch+1}/{EPOCHS} - "
                   f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
                   f"Acc: {metrics['accuracy']:.4f}, AUC: {metrics['auc']:.4f}, "
                   f"Prec: {metrics['precision']:.4f}, Rec: {metrics['recall']:.4f}, "
                   f"Spec: {metrics['specificity']:.4f}")
        
        print(log_msg)
        log_file.write(log_msg + '\n')
        
    total_time = time.time() - start_time
    print(f"Training complete in {total_time:.2f}s")
    log_file.close()
    
    # Save Model
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'brain1_final.pth'))
    
    # Visualizations
    plot_metrics(history)
    plot_roc_pr(y_true, y_pred_prob)

def plot_metrics(history):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss over Epochs')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_auc'], label='Val AUC')
    plt.title('AUC over Epochs')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'training_metrics.svg'))
    plt.close()

def plot_roc_pr(y_true, y_pred_prob):
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_true, y_pred_prob):.2f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(os.path.join(PLOT_DIR, 'roc_curve.svg'))
    plt.close()
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.title('Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.savefig(os.path.join(PLOT_DIR, 'pr_curve.svg'))
    plt.close()

if __name__ == "__main__":
    train()
