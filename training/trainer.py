import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_autoencoder(model, dataloader, epochs=50, lr=1e-3, device="cpu", sim_weight=0.5):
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
            
            # 2. Hyperspherical Angular Alignment Loss
            batch_norm = nn.functional.normalize(batch, p=2, dim=1)
            encoded_norm = nn.functional.normalize(encoded, p=2, dim=1)
            
            # Target Similarity Matrix (Original Space)
            orig_sim = torch.mm(batch_norm, batch_norm.t())
            
            # Latent Similarity with Temperature Scaling
            # Lower temperature concentrates the distribution on the sphere
            latent_sim = torch.mm(encoded_norm, encoded_norm.t()) / (model.temperature.abs() + 1e-6)
            
            # Minimize KL-divergence between similarity distributions
            # We treat rows of the sim matrix as probability distributions over neighbors
            p_target = nn.functional.softmax(orig_sim, dim=1)
            p_latent = nn.functional.log_softmax(latent_sim, dim=1)
            
            angular_penalty = nn.functional.kl_div(p_latent, p_target, reduction='batchmean')
            
            loss = mse_loss + sim_weight * angular_penalty
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        scheduler.step(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f} (MSE: {mse_loss.item():.4f}, Angular: {angular_penalty.item():.4f}, Temp: {model.temperature.item():.4f})")

    print("Training complete.")
    return model
