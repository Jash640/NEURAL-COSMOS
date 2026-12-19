import torch
import numpy as np

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import NeuralCosmosMLP

dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False
)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = NeuralCosmosMLP().to(device)

model.load_state_dict(
    torch.load(
        "models/mnist_mlp.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

activations = {
    "layer1": [],
    "layer2": []
}

all_labels = []

def capture_activation(name):

    def hook(module, inputs, output):
        activations[name].append(
            output.detach().cpu()
        )

    return hook


handles = [
    model.relu1.register_forward_hook(
        capture_activation("layer1")
    ),

    model.relu2.register_forward_hook(
        capture_activation("layer2")
    )
]

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        model(images)

        all_labels.append(labels)

    for handle in handles:
        handle.remove()


    activations["layer1"] = torch.cat(
        activations["layer1"], dim=0
    ).numpy()

    activations["layer2"] = torch.cat(
        activations["layer2"], dim=0
    ).numpy()

    all_labels = torch.cat(all_labels).numpy()


    np.savez_compressed(
        "experiments/mnist_activations.npz",
        layer1=activations["layer1"],
        layer2=activations["layer2"],
        labels=all_labels
    )


    print("Layer 1 shape:", activations["layer1"].shape)
    print("Layer 2 shape:", activations["layer2"].shape)
    print("Labels shape:", all_labels.shape)
    print("Activation dataset saved!")