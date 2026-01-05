import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data_loader import ProteinDataset, collate_fn
from brain_model import BrainTransformer
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import os

# Configuration
HDF5_PATH = r'c:\CIODS\Quantum_brain_AG\training_set.hdf'
BATCH_SIZE = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = 'checkpoints'
PLOT_DIR = 'plots'
BRAIN2_PATH = os.path.join(CHECKPOINT_DIR, 'brain2_entangled.pth')

def calculate_metrics(y_true, y_pred_prob):
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = 0.5
        
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'accuracy': acc,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }

def verify():
    print(f"Loading Brain2 from {BRAIN2_PATH}...")
    model = BrainTransformer()
    try:
        model.load_state_dict(torch.load(BRAIN2_PATH))
    except FileNotFoundError:
        print("Brain2 model not found. Run quantum_transfer.py first.")
        return

    model.to(DEVICE)
    model.eval()
    
    print("Loading dataset for verification...")
    dataset = ProteinDataset(HDF5_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    all_preds = []
    all_labels = []
    
    print("Running inference...")
    with torch.no_grad():
        for features, labels, mask in loader:
            features, labels, mask = features.to(DEVICE), labels.to(DEVICE), mask.to(DEVICE)
            outputs = model(features, src_key_padding_mask=~mask)
            
            valid_outputs = outputs[mask]
            valid_labels = labels[mask]
            
            all_preds.extend(valid_outputs.cpu().numpy())
            all_labels.extend(valid_labels.cpu().numpy())
            
    y_true = np.array(all_labels)
    y_pred_prob = np.array(all_preds)
    
    metrics = calculate_metrics(y_true, y_pred_prob)
    
    print("\nBrain2 Verification Metrics:")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
        
    # Save metrics
    with open(os.path.join(PLOT_DIR, 'brain2_metrics.txt'), 'w') as f:
        for k, v in metrics.items():
            f.write(f"{k.capitalize()}: {v:.4f}\n")
            
    # Plots
    plot_roc_pr(y_true, y_pred_prob)
    print(f"Plots saved to {PLOT_DIR}")

def plot_roc_pr(y_true, y_pred_prob):
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_true, y_pred_prob):.2f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('Brain2 ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(os.path.join(PLOT_DIR, 'brain2_roc_curve.svg'))
    plt.close()
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.title('Brain2 Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.savefig(os.path.join(PLOT_DIR, 'brain2_pr_curve.svg'))
    plt.close()

if __name__ == "__main__":
    verify()
