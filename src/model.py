import torch
import torch.nn as nn


class NeuralCosmosMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.layer1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()

        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()

        self.output = nn.Linear(64, 10)

    def forward(self, x):

        x = self.flatten(x)

        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))

        x = self.output(x)

        return x