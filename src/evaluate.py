import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import NeuralCosmosMLP

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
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

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

print("Test images:", total)
print(f"Test accuracy: {accuracy:.2f}%")