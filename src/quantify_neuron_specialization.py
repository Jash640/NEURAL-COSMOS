
import numpy as np

data = np.load("experiments/mnist_activations.npz")

layer1 = data["layer1"]
layer2 = data["layer2"]
labels = data["labels"]

print("Layer 1:", layer1.shape)
print("Layer 2:", layer2.shape)
print("Labels:", labels.shape)

def analyze_neuron(activations, labels, neuron_index):

    neuron_values = activations[:, neuron_index]

    print(f"\nNeuron {neuron_index}")

    for digit in range(10):

        digit_values = neuron_values[labels == digit]

        mean_activation = np.mean(digit_values)
        median_activation = np.median(digit_values)

        activation_frequency = np.mean(digit_values > 0) * 100

        print(
            f"Digit {digit} | "
            f"Mean: {mean_activation:.3f} | "
            f"Median: {median_activation:.3f} | "
            f"Active: {activation_frequency:.1f}%"
        )


analyze_neuron(layer1, labels, 36)
analyze_neuron(layer2, labels, 63)
analyze_neuron(layer2, labels, 46)
