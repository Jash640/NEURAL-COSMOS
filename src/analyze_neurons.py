import numpy as np
import matplotlib.pyplot as plt

data = np.load("experiments/mnist_activations.npz")

layer1 = data["layer1"]
layer2 = data["layer2"]
def inspect_neurons(activations, name):

    standard_deviations = np.std(
        activations,
        axis=0
    )

    dead_neurons = np.where(
        np.all(activations == 0, axis=0)
    )[0]

    constant_neurons = np.where(
        standard_deviations == 0
    )[0]

    print(f"\n{name}")
    print("Total neurons:", activations.shape[1])
    print("Dead neurons:", len(dead_neurons))
    print("Constant neurons:", len(constant_neurons))
    print("Dead neuron indices:", dead_neurons)


inspect_neurons(layer1, "Layer 1")
inspect_neurons(layer2, "Layer 2")
print("Layer 1:", layer1.shape)
print("Layer 2:", layer2.shape)
def calculate_correlations(activations):

    standard_deviations = np.std(
        activations,
        axis=0
    )

    valid_neurons = np.where(
        standard_deviations > 0
    )[0]

    matrix = np.full(
        (activations.shape[1], activations.shape[1]),
        np.nan
    )

    valid_correlations = np.corrcoef(
        activations[:, valid_neurons],
        rowvar=False
    )

    matrix[np.ix_(valid_neurons, valid_neurons)] = (
        valid_correlations
    )

    return matrix


correlation1 = calculate_correlations(layer1)
correlation2 = calculate_correlations(layer2)
def find_top_pairs(matrix, count=10):

    upper = np.triu_indices_from(matrix, k=1)

    correlations = matrix[upper]

    valid = np.isfinite(correlations)

    rows = upper[0][valid]
    cols = upper[1][valid]
    values = correlations[valid]

    order = np.argsort(values)[::-1][:count]

    for index in order:
        print(
            f"Neuron {rows[index]} and "
            f"Neuron {cols[index]}: "
            f"{values[index]:.4f}"
        )


print("\nLayer 1 strongest positive pairs:")
find_top_pairs(correlation1)

print("\nLayer 2 strongest positive pairs:")
find_top_pairs(correlation2)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6),
    constrained_layout=True
)

im1 = axes[0].imshow(
    np.ma.masked_invalid(correlation1),
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

axes[0].set_title("Layer 1 — Neuron Correlations")
axes[0].set_xlabel("Neuron")
axes[0].set_ylabel("Neuron")

im2 = axes[1].imshow(
    np.ma.masked_invalid(correlation2),
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

axes[1].set_title("Layer 2 — Neuron Correlations")
axes[1].set_xlabel("Neuron")
axes[1].set_ylabel("Neuron")

fig.colorbar(
    im2,
    ax=axes,
    label="Pearson correlation"
)

plt.savefig(
    "experiments/neuron_correlations.png",
    dpi=200
)

plt.show()