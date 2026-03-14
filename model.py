import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin


class FakeNewsClassifier(
    nn.Module,
    PyTorchModelHubMixin,
):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, x):

        return self.model(x)