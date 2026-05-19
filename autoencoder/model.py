import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_dim, bottleneck_dim, normalize=True):
        super(Encoder, self).__init__()
        self.normalize = normalize
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, bottleneck_dim)
        )

    def forward(self, x):
        x = self.encoder(x)
        if self.normalize:
            x = nn.functional.normalize(x, p=2, dim=1)
        return x

class Decoder(nn.Module):
    def __init__(self, bottleneck_dim, output_dim, normalize=True):
        super(Decoder, self).__init__()
        self.normalize = normalize
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        x = self.decoder(x)
        if self.normalize:
            x = nn.functional.normalize(x, p=2, dim=1)
        return x

class Autoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck_dim, normalize=True):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(input_dim, bottleneck_dim, normalize=normalize)
        self.decoder = Decoder(bottleneck_dim, input_dim, normalize=normalize)
        # Learnable temperature for spherical concentration
        self.temperature = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
