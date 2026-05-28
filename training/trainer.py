import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_autoencoder(model, dataloader, epochs=50, lr=1e-3, device="cpu", sim_weight=0.5, save_path=None):
    model.to(device)
    mse_criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            batch = batch.to(device)
            
            optimizer.zero_grad()
            decoded, encoded = model(batch)
            
            # 1. Reconstruction Loss (MSE)
            mse_loss = mse_criterion(decoded, batch)
            
            # 2. Pairwise Cosine Similarity Alignment Loss (Batch-independent target)
            batch_norm = nn.functional.normalize(batch, p=2, dim=1)
            encoded_norm = nn.functional.normalize(encoded, p=2, dim=1)
            
            # Target Similarity Matrix (Original Space)
            orig_sim = torch.mm(batch_norm, batch_norm.t())
            
            # Latent Similarity Matrix (Compressed Space)
            latent_sim = torch.mm(encoded_norm, encoded_norm.t())
            
            # Minimize Mean Squared Error between similarity matrices
            angular_penalty = nn.functional.mse_loss(latent_sim, orig_sim)
            
            loss = mse_loss + sim_weight * angular_penalty
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        scheduler.step(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f} (MSE: {mse_loss.item():.4f}, Angular: {angular_penalty.item():.4f}, Temp: {model.temperature.item():.4f})")

    print("Training complete.")
    if save_path:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Model weights saved to: {save_path}")
    return model
