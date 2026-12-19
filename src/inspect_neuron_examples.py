import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms


# Load our saved activation dataset
data = np.load("experiments/mnist_activations.npz")

layer1 = data["layer1"]
layer2 = data["layer2"]

# Load the original test images in the same order
dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)


def inspect_neuron(activations, neuron_index, layer_name):

    scores = activations[:, neuron_index]

    # Find the 12 images producing the highest activations
    top_indices = np.argsort(scores)[-12:][::-1]

    print(f"\n{layer_name} — Neuron {neuron_index}")
    print("Top 12 activating images:")

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))

    for axis, image_index in zip(axes.flat, top_indices):

        image, label = dataset[int(image_index)]

        axis.imshow(image.squeeze().numpy(), cmap="gray")

        axis.set_title(
            f"Digit: {label}\nActivation: {scores[image_index]:.2f}"
        )

        axis.axis("off")

        print(
            f"Image {image_index}: "
            f"Digit {label}, "
            f"Activation {scores[image_index]:.4f}"
        )

    fig.suptitle(
        f"{layer_name} — Neuron {neuron_index}",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()


# Investigate three interesting neurons
inspect_neuron(layer1, 36, "Layer 1")
inspect_neuron(layer2, 63, "Layer 2")
inspect_neuron(layer2, 46, "Layer 2")