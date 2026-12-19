
import numpy as np
import matplotlib.pyplot as plt

data = np.load("experiments/all_neuron_analysis.npz")

layers = {
    "Layer 1": data["layer1_means"],
    "Layer 2": data["layer2_means"]
}


def visualize_layer(class_means, layer_name):

    # Identify neurons that actually activate
    active_mask = np.any(class_means > 0, axis=0)

    active_indices = np.where(active_mask)[0]

    active_means = class_means[:, active_mask]

    # Find preferred digit for each active neuron
    preferred_digits = np.argmax(active_means, axis=0)

    print(f"\n{layer_name}")
    print("Active neurons:", len(active_indices))
    print("Inactive neurons:", len(active_mask) - len(active_indices))

    print("\nCorrected preferred digit distribution:")

    for digit in range(10):
        count = np.sum(preferred_digits == digit)
        print(f"Digit {digit}: {count} neurons")

    # Sort neurons by their preferred digit
    order = np.argsort(preferred_digits)

    sorted_means = active_means[:, order].T
    sorted_indices = active_indices[order]
    sorted_digits = preferred_digits[order]

    # Create heatmap
    plt.figure(figsize=(15, 9))

    plt.imshow(
        sorted_means,
        aspect="auto",
        cmap="magma",
        interpolation="nearest"
    )

    plt.colorbar(label="Mean activation")

    plt.xlabel("Handwritten digit")
    plt.ylabel("Neuron (original index)")

    plt.xticks(range(10), range(10))

    plt.yticks(
        range(len(sorted_indices)),
        sorted_indices
    )

    plt.title(f"{layer_name} — Neuron Specialization")

    plt.tight_layout()

    filename = (
        f"experiments/"
        f"{layer_name.lower().replace(' ', '_')}_heatmap.png"
    )

    plt.savefig(filename, dpi=200)
    plt.show()

    print("Heatmap saved:", filename)


for layer_name, class_means in layers.items():

    visualize_layer(class_means, layer_name)
