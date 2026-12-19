
import numpy as np

data = np.load("experiments/mnist_activations.npz")

labels = data["labels"]

layers = {
    "Layer 1": data["layer1"],
    "Layer 2": data["layer2"]
}


def analyze_layer(activations, labels, layer_name):

    number_of_neurons = activations.shape[1]

    class_means = np.zeros((10, number_of_neurons))
    class_frequencies = np.zeros((10, number_of_neurons))

    # Calculate statistics for every digit and every neuron
    for digit in range(10):

        digit_activations = activations[labels == digit]

        class_means[digit] = digit_activations.mean(axis=0)

        class_frequencies[digit] = (
            (digit_activations > 0).mean(axis=0) * 100
        )

    # Find the two strongest class responses for each neuron
    sorted_means = np.sort(class_means, axis=0)

    strongest = sorted_means[-1]
    second_strongest = sorted_means[-2]

    selectivity = (
        (strongest - second_strongest) /
        (strongest + 1e-8)
    )

    preferred_digits = np.argmax(class_means, axis=0)

    print(f"\n{'=' * 55}")
    print(layer_name)
    print("Total neurons:", number_of_neurons)

    print("\nPreferred digit distribution:")

    for digit in range(10):

        count = np.sum(preferred_digits == digit)

        print(f"Digit {digit}: {count} neurons")

    # Display the 10 most selective neurons
    top_neurons = np.argsort(selectivity)[::-1][:10]

    print("\nTop 10 neurons by selectivity:")

    for neuron in top_neurons:

        digit = preferred_digits[neuron]

        print(
            f"Neuron {neuron:3d} | "
            f"Preferred digit: {digit} | "
            f"Mean: {strongest[neuron]:.3f} | "
            f"Runner-up: {second_strongest[neuron]:.3f} | "
            f"Selectivity: {selectivity[neuron]:.3f} | "
            f"Active: {class_frequencies[digit, neuron]:.1f}%"
        )

    return class_means, class_frequencies, selectivity


results = {}

for layer_name, activations in layers.items():

    results[layer_name] = analyze_layer(
        activations,
        labels,
        layer_name
    )

np.savez_compressed(
    "experiments/all_neuron_analysis.npz",
    layer1_means=results["Layer 1"][0],
    layer1_frequencies=results["Layer 1"][1],
    layer1_selectivity=results["Layer 1"][2],
    layer2_means=results["Layer 2"][0],
    layer2_frequencies=results["Layer 2"][1],
    layer2_selectivity=results["Layer 2"][2]
)

print("\nComplete neuron analysis saved!")

