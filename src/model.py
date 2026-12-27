import torch
import torch.nn as nn


# Choose the device once. All other files import it from here.
device = "cuda" if torch.cuda.is_available() else "cpu"


class BikeDemandModel(nn.Module):

    def __init__(self, input_size, hidden_size=48):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    # Trace one batch through the model: 64 records, 12 features
    model = BikeDemandModel(input_size=12)

    x = torch.rand(64, 12)
    print(f"Input shape: {x.shape}")

    for layer in model.network:
        x = layer(x)
        print(f"After {layer}: {x.shape}")

    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total}")