import numpy as np
import matplotlib.pyplot as plt

data = np.load("experiments/mnist_activations.npz")

layer1 = data["layer1"]
layer2 = data["layer2"]
labels = data["labels"]

digits = np.arange(10)
def calculate_digit_responses(activations, labels):

    responses = []

    for digit in range(10):

        digit_images = activations[labels == digit]

        mean_response = digit_images.mean(axis=0)

        responses.append(mean_response)

    return np.array(responses)


digit_responses1 = calculate_digit_responses(
    layer1, labels
)

digit_responses2 = calculate_digit_responses(
    layer2, labels
)

print("Layer 1:", digit_responses1.shape)
print("Layer 2:", digit_responses2.shape)
def find_responsive_neurons(responses, name):

    print(f"\n{name}")

    for digit in range(10):

        digit_response = responses[digit]

        other_digits = np.delete(
            responses,
            digit,
            axis=0
        )

        selectivity = (
            digit_response - other_digits.mean(axis=0)
        )

        top_neurons = np.argsort(
            selectivity
        )[::-1][:5]

        print(f"\nDigit {digit}:")

        for neuron in top_neurons:

            print(
                f"Neuron {neuron}: "
                f"selectivity = {selectivity[neuron]:.4f}"
            )


find_responsive_neurons(
    digit_responses1,
    "LAYER 1"
)

find_responsive_neurons(
    digit_responses2,
    "LAYER 2"
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(16, 10)
)

im1 = axes[0].imshow(
    digit_responses1,
    aspect="auto",
    cmap="magma"
)

axes[0].set_title("Layer 1 — Average Neuron Response by Digit")
axes[0].set_xlabel("Neuron")
axes[0].set_ylabel("Digit")

fig.colorbar(im1, ax=axes[0], label="Mean activation")

im2 = axes[1].imshow(
    digit_responses2,
    aspect="auto",
    cmap="magma"
)

axes[1].set_title("Layer 2 — Average Neuron Response by Digit")
axes[1].set_xlabel("Neuron")
axes[1].set_ylabel("Digit")

fig.colorbar(im2, ax=axes[1], label="Mean activation")

plt.tight_layout()

plt.savefig(
    "experiments/digit_response_heatmap.png",
    dpi=200
)

plt.show()

np.savez_compressed(
    "experiments/digit_responses.npz",
    layer1=digit_responses1,
    layer2=digit_responses2
)

print("\nDigit response analysis saved!")

