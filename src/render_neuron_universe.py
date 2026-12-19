
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

# Load experimental data
activation_data = np.load("experiments/mnist_activations.npz")
analysis_data = np.load("experiments/all_neuron_analysis.npz")

layer1 = activation_data["layer1"]
layer2 = activation_data["layer2"]

means1 = analysis_data["layer1_means"]
means2 = analysis_data["layer2_means"]

# Combine neuron activation profiles.
# Rows = neurons, columns = test images.
profiles = np.concatenate(
    [layer1.T, layer2.T],
    axis=0
)

# Standardize each neuron's response profile.
std = profiles.std(axis=1, keepdims=True)
valid = std[:, 0] > 0

standardized = np.zeros_like(profiles, dtype=np.float32)

standardized[valid] = (
    profiles[valid] - profiles[valid].mean(axis=1, keepdims=True)
) / std[valid]

# Project 10,000-dimensional profiles into 3D.
pca = PCA(n_components=3, svd_solver="randomized", random_state=42)

coordinates = pca.fit_transform(standardized)

print("PCA explained variance:", pca.explained_variance_ratio_)
print("Total variance retained:", pca.explained_variance_ratio_.sum())

# Build node metadata
nodes = []

for layer_id, (means, activations) in enumerate([
    (means1, layer1),
    (means2, layer2)
]):

    for neuron in range(activations.shape[1]):

        global_id = neuron if layer_id == 0 else 128 + neuron

        inactive = not valid[global_id]

        preferred_digit = (
            int(np.argmax(means[:, neuron]))
            if not inactive else -1
        )

        nodes.append({
            "id": f"L{layer_id + 1}_N{neuron}",
            "layer": f"Layer {layer_id + 1}",
            "neuron": neuron,
            "digit": preferred_digit,
            "inactive": inactive,
            "x": float(coordinates[global_id, 0]),
            "y": float(coordinates[global_id, 1]),
            "z": float(coordinates[global_id, 2]),
            "mean_activation": float(activations[:, neuron].mean())
        })

# Build correlation edges, excluding zero-variance neurons
edges = []

for layer_id, activations in enumerate([layer1, layer2]):

    std_layer = activations.std(axis=0)
    valid_indices = np.where(std_layer > 0)[0]

    valid_activations = activations[:, valid_indices]

    correlations = np.corrcoef(
        valid_activations,
        rowvar=False
    )

    for i in range(len(valid_indices)):
        for j in range(i + 1, len(valid_indices)):

            correlation = correlations[i, j]

            if correlation >= 0.70:

                a = valid_indices[i] + (0 if layer_id == 0 else 128)
                b = valid_indices[j] + (0 if layer_id == 0 else 128)

                edges.append((a, b))

# Draw correlation connections
edge_x, edge_y, edge_z = [], [], []

for a, b in edges:

    edge_x.extend([nodes[a]["x"], nodes[b]["x"], None])
    edge_y.extend([nodes[a]["y"], nodes[b]["y"], None])
    edge_z.extend([nodes[a]["z"], nodes[b]["z"], None])

edge_trace = go.Scatter3d(
    x=edge_x,
    y=edge_y,
    z=edge_z,
    mode="lines",
    line=dict(color="rgba(150,150,170,0.25)", width=2),
    hoverinfo="none",
    name="Correlated neurons"
)

# Separate traces for each layer and preferred digit
colors = [
    "#FF6B6B", "#FFD166", "#06D6A0", "#4CC9F0",
    "#4895EF", "#9B5DE5", "#F15BB5", "#FEE440",
    "#00BBF9", "#FB8500"
]

traces = [edge_trace]

for layer_name in ["Layer 1", "Layer 2"]:

    for digit in range(10):

        selected = [
            node for node in nodes
            if node["layer"] == layer_name
            and node["digit"] == digit
            and not node["inactive"]
        ]

        if not selected:
            continue

        traces.append(go.Scatter3d(
            x=[n["x"] for n in selected],
            y=[n["y"] for n in selected],
            z=[n["z"] for n in selected],
            mode="markers",
            name=f"{layer_name} — Digit {digit}",
            marker=dict(
                size=6,
                color=colors[digit],
                opacity=0.9
            ),
            text=[
                f"{n['id']}<br>Preferred digit: {n['digit']}"
                f"<br>Mean activation: {n['mean_activation']:.3f}"
                for n in selected
            ],
            hovertemplate="%{text}<extra></extra>"
        ))

# Show inactive neurons separately
inactive_nodes = [n for n in nodes if n["inactive"]]

traces.append(go.Scatter3d(
    x=[n["x"] for n in inactive_nodes],
    y=[n["y"] for n in inactive_nodes],
    z=[n["z"] for n in inactive_nodes],
    mode="markers",
    name="Inactive neurons",
    marker=dict(size=5, color="gray", symbol="x"),
    text=[n["id"] for n in inactive_nodes],
    hovertemplate="%{text}<extra></extra>"
))

fig = go.Figure(data=traces)

fig.update_layout(
    title="NEURAL COSMOS — Neuron Universe",
    template="plotly_dark",
    scene=dict(
        xaxis_title="PCA 1",
        yaxis_title="PCA 2",
        zaxis_title="PCA 3",
        bgcolor="#080B16",
        aspectmode="data"
    ),
    paper_bgcolor="#080B16",
    font=dict(color="white"),
    legend=dict(itemsizing="constant"),
    margin=dict(l=0, r=0, t=60, b=0)
)

fig.write_html(
    "experiments/neuron_universe_3d.html",
    include_plotlyjs=True
)

print("\n3D neuron universe created!")
print("Neurons:", len(nodes))
print("Correlation edges:", len(edges))
print("Output: experiments/neuron_universe_3d.html")

