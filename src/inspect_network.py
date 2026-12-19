import torch
from model import NeuralCosmosMLP
model = NeuralCosmosMLP()

for name, parameter in model.named_parameters():

    print(f"\n{name}")
    print("Shape:", parameter.shape)
    print("Number of values:", parameter.numel())
    print("Mean:", parameter.mean().item())
    print("Standard deviation:", parameter.std().item())
    