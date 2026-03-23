import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, auc
from preprocessing import get_dataloaders
from model import DeepLenseNet

def evaluate_model():
    """
    Evaluates the trained DeepLenseNet on the test split.
    Calculates Accuracy, Precision, Recall, F1, and ROC-AUC.
    Generates and saves visual plots mapping the results.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    
    data_dir = "data"
    _, _, test_loader = get_dataloaders(data_dir, batch_size=32)
    
    model = DeepLenseNet().to(device)
    model_path = os.path.join("results", "best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}. Please run src/train.py first.")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    print("Evaluating model on test dataset...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_labels = np.array(all_labels).flatten()
    all_preds = np.array(all_preds).flatten()
    all_probs = np.array(all_probs).flatten()
    
    # --- Calculate Metrics ---
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds)
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    metrics_text = (
        "ML4SCI GSoC 2026 Evaluation Metrics\n"
        "====================================\n"
        f"Accuracy : {acc:.4f}\n"
        f"Precision: {prec:.4f}\n"
        f"Recall   : {rec:.4f}\n"
        f"F1-Score : {f1:.4f}\n"
        f"ROC-AUC  : {roc_auc:.4f}\n"
    )
    
    print(metrics_text)
    
    # --- Save Metrics & Visuals ---
    os.makedirs("results/plots", exist_ok=True)
    with open("results/metrics.txt", "w") as f:
        f.write(metrics_text)
        
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Lens', 'Lens'],
                yticklabels=['No Lens', 'Lens'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix: Lens vs No Lens')
    plt.tight_layout()
    plt.savefig('results/plots/confusion_matrix.png', dpi=300)
    plt.close()
    
    # Plot ROC Curve
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('results/plots/roc_curve.png', dpi=300)
    plt.close()

    print("Evaluation completed. Visualizations saved to results/plots/")

if __name__ == "__main__":
    evaluate_model()
