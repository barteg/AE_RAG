import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class EmbeddingDataset(Dataset):
    def __init__(self, embeddings):
        """
        Args:
            embeddings (np.ndarray): High-dimensional embeddings.
        """
        self.embeddings = torch.FloatTensor(embeddings)

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx]

def get_dataloader(embeddings, batch_size=64, shuffle=True):
    dataset = EmbeddingDataset(embeddings)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
