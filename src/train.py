import os
import torch
import torch.nn as nn
import torch.optim as optim
from preprocessing import generate_synthetic_data, get_dataloaders
from model import DeepLenseNet

def train_model():
    """
    Main training loop for the ML4SCI Evaluation project.
    Trains the DeepLenseNet on synthetic astrophysical images.
    """
    # Model device selection (support for Apple MPS, CUDA, or CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Ensure data exists; relative paths to maintain portability
    data_dir = "data"
    generate_synthetic_data(data_dir, num_train=1000, num_val=200, num_test=200)
    
    # Load loaders
    train_loader, val_loader, _ = get_dataloaders(data_dir, batch_size=32)
    
    model = DeepLenseNet().to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    num_epochs = 10
    best_val_loss = float('inf')
    
    os.makedirs("results", exist_ok=True)
    best_model_path = os.path.join("results", "best_model.pth")
    
    print("Beginning Training Loop...")
    
    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            preds = torch.sigmoid(outputs) >= 0.5
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                preds = torch.sigmoid(outputs) >= 0.5
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs} "
              f"| Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} "
              f"| Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
        
        # --- Save Best Model ---
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  [*] Best model saved (Val Loss: {best_val_loss:.4f})")

    print(f"Training Complete. Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    train_model()
