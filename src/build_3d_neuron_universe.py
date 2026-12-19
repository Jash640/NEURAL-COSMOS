
import numpy as np
import json

activation_data = np.load("experiments/mnist_activations.npz")
analysis_data = np.load("experiments/all_neuron_analysis.npz")

layers = [
    {
        "name": "Layer 1",
        "activations": activation_data["layer1"],
        "means": analysis_data["layer1_means"]
    },
    {
        "name": "Layer 2",
        "activations": activation_data["layer2"],
        "means": analysis_data["layer2_means"]
    }
]

nodes = []

for layer_id, layer in enumerate(layers):

    activations = layer["activations"]
    means = layer["means"]

    correlations = np.corrcoef(
        activations,
        rowvar=False
    )

    for neuron in range(activations.shape[1]):

        preferred_digit = int(np.argmax(means[:, neuron]))

        nodes.append({
            "id": f"L{layer_id + 1}_N{neuron}",
            "layer": layer["name"],
            "neuron": neuron,
            "preferred_digit": preferred_digit,
            "mean_activation": float(means[:, neuron].mean()),
            "max_activation": float(activations[:, neuron].max()),
            "inactive": bool(np.all(activations[:, neuron] == 0))
        })

edges = []

for layer_id, layer in enumerate(layers):

    activations = layer["activations"]

    std = np.std(activations, axis=0)
    valid = np.where(std > 0)[0]

    correlations = np.corrcoef(
        activations[:, valid],
        rowvar=False
    )

    for i, neuron_a in enumerate(valid):

        for j in range(i + 1, len(valid)):

            correlation = correlations[i, j]

            if correlation >= 0.70:

                edges.append({
                    "source": f"L{layer_id + 1}_N{neuron_a}",
                    "target": f"L{layer_id + 1}_N{valid[j]}",
                    "correlation": float(correlation)
                })

universe = {
    "nodes": nodes,
    "edges": edges
}

with open("experiments/neuron_universe.json", "w") as file:

    json.dump(universe, file, indent=2)

print("NEURAL COSMOS — 3D data prepared")
print("Total neurons:", len(nodes))
print("Correlation connections:", len(edges))
print("Saved: experiments/neuron_universe.json")
