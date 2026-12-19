
import json
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent

activation_data = np.load(ROOT / "experiments/mnist_activations.npz")
universe_path = ROOT / "experiments/neuron_universe.json"

layer1 = activation_data["layer1"]
layer2 = activation_data["layer2"]

# Each column represents one neuron's responses to 10,000 images.
profiles = np.concatenate([layer1.T, layer2.T], axis=0)

# Standardize each neuron's activation profile.
means = profiles.mean(axis=1, keepdims=True)
stds = profiles.std(axis=1, keepdims=True)

standardized = np.divide(
    profiles - means,
    stds,
    out=np.zeros_like(profiles, dtype=np.float64),
    where=stds > 1e-8
)

# Reduce 10,000-dimensional response profiles to 3D.
pca = PCA(n_components=3, random_state=42)
coordinates = pca.fit_transform(standardized)

# Keep the two hidden layers visually distinguishable.
coordinates[:128, 0] -= 2.5
coordinates[128:, 0] += 2.5

with open(universe_path) as file:
    universe = json.load(file)

for node in universe["nodes"]:
    index = node["neuron"]

    if node["layer"] == "Layer 1":
        index = index
    else:
        index += 128

    x, y, z = coordinates[index]

    node["position"] = {
        "x": float(x),
        "y": float(y),
        "z": float(z)
    }

with open(universe_path, "w") as file:
    json.dump(universe, file, indent=2)

print("3D positions exported!")
print("Neurons:", len(universe["nodes"]))
print("Explained variance:", pca.explained_variance_ratio_)
print("Total variance:", pca.explained_variance_ratio_.sum())

