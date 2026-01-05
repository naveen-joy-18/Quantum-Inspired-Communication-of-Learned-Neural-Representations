import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from data_loader import ProteinDataset, collate_fn
from brain_model import BrainTransformer
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve, precision_recall_curve, f1_score
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import qutip as qt
import os
import pandas as pd
import seaborn as sns

# Configuration
HDF5_PATH = r'c:\CIODS\Quantum_brain_AG\training_set.hdf'
CHECKPOINT_DIR = 'checkpoints'
UPDATE_DIR = 'update'
BRAIN1_PATH = os.path.join(CHECKPOINT_DIR, 'brain1_final.pth')
BRAIN2_PATH = os.path.join(CHECKPOINT_DIR, 'brain2_entangled.pth')
BATCH_SIZE = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(UPDATE_DIR, exist_ok=True)

def load_data():
    print("Loading data...")
    full_dataset = ProteinDataset(HDF5_PATH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    # Load a subset of training data for visualization/logistic regression to save time
    train_subset, _ = random_split(train_dataset, [min(2000, len(train_dataset)), len(train_dataset) - min(2000, len(train_dataset))])
    train_loader_subset = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    return train_loader_subset, val_loader

def get_model_preds(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_features = [] # For latent space viz
    
    with torch.no_grad():
        for features, labels, mask in loader:
            features, labels, mask = features.to(DEVICE), labels.to(DEVICE), mask.to(DEVICE)
            # Forward pass
            # We need to hook or modify forward to get embeddings if we want them?
            # Or just use the output probability for metrics.
            # For "Trained data pattern", we usually look at the embedding layer output or encoder output.
            
            # Let's get the transformer encoder output manually for viz
            x = model.embedding(features)
            x = model.pos_encoder(x)
            encoded = model.transformer_encoder(x, src_key_padding_mask=~mask)
            # Average pooling for sequence embedding representation
            # Only consider valid tokens
            mask_expanded = mask.unsqueeze(-1).expand_as(encoded)
            encoded_masked = encoded * mask_expanded
            sum_encoded = encoded_masked.sum(dim=1)
            count_encoded = mask_expanded.sum(dim=1)
            avg_encoded = sum_encoded / count_encoded
            
            outputs = model.decoder(encoded)
            probs = model.sigmoid(outputs)
            
            valid_probs = probs[mask]
            valid_labels = labels[mask]
            
            all_preds.extend(valid_probs.cpu().numpy())
            all_labels.extend(valid_labels.cpu().numpy())
            all_features.extend(avg_encoded.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds), np.array(all_features)

def calculate_detailed_metrics(y_true, y_pred_prob, model_name):
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = 0.5
        
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0) # Sensitivity
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'Model': model_name,
        'ROC-AUC': auc,
        'F1 Score': f1,
        'Precision': precision,
        'Recall (Sensitivity)': recall,
        'Specificity': specificity,
        'Accuracy': acc
    }

def plot_two_model_curves(results, name, xlabel, ylabel, path):
    plt.figure(figsize=(8, 6))
    linestyles = ['-', '--', '-.', ':']
    for i, res in enumerate(results):
        ls = linestyles[i % len(linestyles)]
        # Add linewidth adjustment to make the 'under' curve visible if they overlap perfectly
        lw = 2.5 if i == 0 else 1.5
        plt.plot(res['x'], res['y'], label=f"{res['label']} (AUC/AP={res['score']:.2f})", linestyle=ls, linewidth=lw)
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.title(f'{name} Comparison')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(path)
    plt.close()

def plot_decision_boundary(features, labels, model, title, path):
    # Use PCA to reduce to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(features)
    
    # Create a mesh grid
    h = .02
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # We can't easily run the full model on PCA coordinates.
    # So we will approximate the decision boundary by training a lightweight classifier (KNN/SVM)
    # on the PCA components predicted by the model, just for visualization purposes?
    # OR better: this request usually implies visualizing how the model SEPARATES data.
    # So a scatter plot of PCA components colored by Model PREDICTION vs True Label is more accurate.
    
    plt.figure(figsize=(10, 5))
    
    # Plot 1: True Labels
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='coolwarm', alpha=0.6)
    plt.title(f'{title} - True Labels')
    
    # Plot 2: Predicted Clusters
    # To get predictions on this grid is hard without training a surrogate.
    # We will just show the latent space separation which IS the decision landscape.
    # The linear decoder cuts through this space.
    
    # For actual decision boundaries, we need a 2D classifier.
    # Let's train a LogisticRegression on the 2D PCA data to simulate the linear head of the transformer?
    # The transformer head takes d_model=64. PCA reduces 64->2.
    # So the decision boundary is a hyperplane in 64D. In 2D it's a line (if we project).
    
    plt.subplot(1, 2, 2)
    # Predict using the model (we already have predictions for these points)
    preds = (model.predict(features) > 0.5).astype(int) if hasattr(model, 'predict') else labels # Fallback
    
    # Actually, we have the model PREDICTIONS "preds" passed in? No, we have features/labels.
    # We need predictions for these features.
    # Ideally passing predictions array would be better.
    # Let's just assume the "features" are the LATENT representations.
    
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='viridis', alpha=0.6)
    plt.title(f'{title} - Latent Space (PCA)')
    
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_calibration_curve_comparison(y_true, probs_list, labels, path):
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    
    for probs, label in zip(probs_list, labels):
        fraction_of_positives, mean_predicted_value = calibration_curve(y_true, probs, n_bins=10)
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=label)
        
    plt.ylabel("Fraction of positives")
    plt.xlabel("Mean predicted value")
    plt.title('Calibration Plots (Reliability Diagram)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(path)
    plt.close()

def generate_bell_state_viz():
    print("Generating Bell State Visualization...")
    psi = qt.bell_state('00')
    rho = qt.ket2dm(psi)
    
    fig, ax = qt.matrix_histogram(rho)
    plt.title("Density Matrix of Entangled State |Phi+>")
    plt.savefig(os.path.join(UPDATE_DIR, 'bell_state_density_matrix.svg'))
    plt.close()

def plot_individual_metric(df, metric_name, path):
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    
    # Create the bar plot
    ax = sns.barplot(x="Model", y=metric_name, data=df, palette="viridis")
    
    # Add titles and labels
    plt.title(f'Comparative {metric_name}', fontsize=16, pad=20)
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.ylim(0, 1.1) # Assuming metrics are 0-1
    
    # Add value annotations on top of each bar
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.4f}', 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha='center', va='center', 
                   xytext=(0, 9), 
                   textcoords='offset points',
                   fontsize=11,
                   fontweight='bold')
                   
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def main():
    train_loader_subset, val_loader = load_data()
    
    # 1. Load Brain1
    print("Evaluating Brain1...")
    brain1 = BrainTransformer().to(DEVICE)
    brain1.load_state_dict(torch.load(BRAIN1_PATH))
    y_true1, y_pred1, features1 = get_model_preds(brain1, val_loader)
    
    # 2. Load Brain2
    print("Evaluating Brain2...")
    brain2 = BrainTransformer().to(DEVICE)
    brain2.load_state_dict(torch.load(BRAIN2_PATH))
    y_true2, y_pred2, features2 = get_model_preds(brain2, val_loader)
    
    # 3. Logistic Regression Baseline
    print("Training Logistic Regression Baseline...")
    
    X_train_lr = []
    y_train_lr = []
    
    # Collect sample for training LR
    count = 0
    MAX_LR_SAMPLES = 5000 
    for f, l, m in train_loader_subset:
        valid_f = f[m]
        valid_l = l[m]
        X_train_lr.extend(valid_f.numpy())
        y_train_lr.extend(valid_l.numpy())
        count += len(valid_l)
        if count > MAX_LR_SAMPLES: break
        
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_lr, y_train_lr)
    
    # LR Evaluation on Validation (Sampled)
    X_val_lr = []
    y_val_lr = []
    count = 0
    for f, l, m in val_loader:
        valid_f = f[m]
        valid_l = l[m]
        X_val_lr.extend(valid_f.numpy())
        y_val_lr.extend(valid_l.numpy())
        count += len(valid_l)
        if count > MAX_LR_SAMPLES: break
        
    y_pred_lr = lr_model.predict_proba(X_val_lr)[:, 1]
    y_true_lr = np.array(y_val_lr)
    
    # 4. Generate Metrics
    metrics = []
    metrics.append(calculate_detailed_metrics(y_true1, y_pred1, "Brain1"))
    metrics.append(calculate_detailed_metrics(y_true2, y_pred2, "Brain2"))
    metrics.append(calculate_detailed_metrics(y_true_lr, y_pred_lr, "Logistic Regression"))
    
    df_metrics = pd.DataFrame(metrics)
    print("\nMetrics:")
    print(df_metrics)
    df_metrics.to_csv(os.path.join(UPDATE_DIR, 'metrics_comparison.csv'), index=False)
    
    # 5. Generate Figures
    
    # ROC Curves
    fpr1, tpr1, _ = roc_curve(y_true1, y_pred1)
    fpr2, tpr2, _ = roc_curve(y_true2, y_pred2)
    roc_results = [
        {'x': fpr1, 'y': tpr1, 'label': 'Brain1', 'score': metrics[0]['ROC-AUC']},
        {'x': fpr2, 'y': tpr2, 'label': 'Brain2', 'score': metrics[1]['ROC-AUC']}
    ]
    plot_two_model_curves(roc_results, 'ROC Analysis', 'False Positive Rate', 'True Positive Rate', 
                          os.path.join(UPDATE_DIR, 'roc_comparison.svg'))
                          
    # Separate Metric Graphs
    # Metrics to plot: ROC-AUC, F1 Score, Precision, Recall (Sensitivity), Specificity, Accuracy
    metrics_to_plot = ['ROC-AUC', 'F1 Score', 'Precision', 'Recall (Sensitivity)', 'Specificity', 'Accuracy']
    
    for metric in metrics_to_plot:
        safe_name = metric.replace(' ', '_').replace('(', '').replace(')', '')
        plot_individual_metric(df_metrics, metric, os.path.join(UPDATE_DIR, f'metric_{safe_name}.svg'))

    
    # Training and Validation Plots
    try:
        log_content = open(os.path.join('logs', 'training_log.txt')).read()
        import re
        train_losses = [float(x) for x in re.findall(r'Train Loss: ([\d\.]+)', log_content)]
        val_losses = [float(x) for x in re.findall(r'Val Loss: ([\d\.]+)', log_content)]
        val_aucs = [float(x) for x in re.findall(r'AUC: ([\d\.]+)', log_content)]
        epochs = range(1, len(train_losses) + 1)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, train_losses, 'b-', label='Train Loss')
        plt.plot(epochs, val_losses, 'r-', label='Val Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training Dynamics')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, val_aucs, 'g-', label='Validation AUC')
        plt.xlabel('Epochs')
        plt.ylabel('AUC')
        plt.title('Validation AUC')
        
        plt.tight_layout()
        plt.savefig(os.path.join(UPDATE_DIR, 'training_validation_plots.svg'))
        plt.close()
    except Exception as e:
        print(f"Could not generate training plots from log: {e}")
        
    # Trained Data Pattern (Latent Space)
    idx = np.random.choice(len(features1), min(1000, len(features1)), replace=False)
    plot_decision_boundary(features1[idx], y_true1[idx], brain1, "Brain1 Trained Pattern", 
                           os.path.join(UPDATE_DIR, 'brain1_latent_pattern.svg'))
    
    # Confidence Calibration
    plot_calibration_curve_comparison(y_true1, [y_pred1, y_pred2], ["Brain1", "Brain2"], 
                                      os.path.join(UPDATE_DIR, 'confidence_calibration.svg'))
                                      
    # Density Matrix
    generate_bell_state_viz()
    
    print("All tasks complete. Results saved in 'update/' folder.")

if __name__ == "__main__":
    main()
