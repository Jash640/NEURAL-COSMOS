import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from model import NeuralCosmosMLP

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load one unseen MNIST image
dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

image, label = dataset[0]
image = image.unsqueeze(0).to(device)

# Load our trained network
model = NeuralCosmosMLP().to(device)

model.load_state_dict(
    torch.load(
        "models/mnist_mlp.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

# Store activations captured from hidden layers
activations = {}

def capture_activation(name):

    def hook(module, inputs, output):
        activations[name] = output.detach().cpu()

    return hook


# Attach hooks to both hidden layers
model.relu1.register_forward_hook(
    capture_activation("layer1")
)

model.relu2.register_forward_hook(
    capture_activation("layer2")
)

# Run the image through the network
with torch.no_grad():
    outputs = model(image)

# The shared ReLU module runs twice.
# Its hook captures the second call last.
# We will improve this in the next step.

print("Actual digit:", label)
print("Predicted digit:", outputs.argmax(dim=1).item())
print("Output scores:", outputs.cpu())
print("Layer 1:", activations["layer1"].shape)
print("Layer 2:", activations["layer2"].shape)
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(image.cpu().squeeze(), cmap="gray")
plt.title(f"Input digit: {label}")
plt.axis("off")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(activations["layer1"].numpy(), cmap="viridis", aspect="auto")
plt.title("Layer 1 — 128 neurons")

plt.subplot(1, 2, 2)
plt.imshow(activations["layer2"].numpy(), cmap="viridis", aspect="auto")
plt.title("Layer 2 — 64 neurons")

plt.tight_layout()
plt.show()

plt.subplot(1, 3, 3)
plt.bar(range(10), outputs.cpu().squeeze().numpy())
plt.title("Output scores")
plt.xlabel("Digit")
plt.xticks(range(10))

plt.tight_layout()
plt.show()