import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

data = np.load("experiments/mnist_activations.npz")

layer1 = data["layer1"]
layer2 = data["layer2"]

threshold = 0.70

def build_graph(activations, threshold):

    std = np.std(activations, axis=0)

    valid = np.where(std > 0)[0]

    correlations = np.full(
        (activations.shape[1], activations.shape[1]),
        np.nan
    )

    correlations[np.ix_(valid, valid)] = np.corrcoef(
            activations[:, valid],
            rowvar=False
        )

    graph = nx.Graph()

    number_of_neurons = activations.shape[1]

    graph.add_nodes_from(range(number_of_neurons))

    for i in range(number_of_neurons):

        for j in range(i + 1, number_of_neurons):

            correlation = correlations[i, j]

            if np.isfinite(correlation) and correlation >= threshold:

                graph.add_edge(
                    i,
                    j,
                    weight=float(correlation)
                )

    return graph

graph1 = build_graph(layer1, threshold)
graph2 = build_graph(layer2, threshold)

def analyse_graph(graph, name):

    print(f"\n{name}")

    print("Neurons:", graph.number_of_nodes())
    print("Connections:", graph.number_of_edges())

    degrees = dict(graph.degree())

    most_connected = sorted(
        degrees.items(),
        key=lambda item: item[1],
        reverse=True
    )[:10]

    print("\nMost connected neurons:")

    for neuron, degree in most_connected:
        print(f"Neuron {neuron}: {degree} connections")

    components = list(nx.connected_components(graph))

    components = sorted(
        components,
        key=len,
        reverse=True
    )

    print("\nConnected groups:")

    for index, component in enumerate(components[:10]):
        print(
            f"Group {index + 1}: "
            f"{len(component)} neurons"
        )


analyse_graph(graph1, "LAYER 1")
analyse_graph(graph2, "LAYER 2")

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 8)
)

for graph, axis, title in [
    (graph1, axes[0], "Layer 1"),
    (graph2, axes[1], "Layer 2")
]:

    positions = nx.spring_layout(
        graph,
        seed=42,
        weight="weight"
    )

    nx.draw_networkx(
        graph,
        pos=positions,
        ax=axis,
        with_labels=True,
        node_size=350,
        font_size=7,
        width=0.8
    )

    axis.set_title(title)
    axis.axis("off")

plt.tight_layout()

plt.savefig(
    "experiments/neuron_graphs.png",
    dpi=200
)

plt.show()