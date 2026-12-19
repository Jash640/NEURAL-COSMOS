# NEURAL COSMOS

### Exploring the hidden representations of a neural network in 3D.

NEURAL COSMOS is an experimental machine learning visualization project that explores how neurons in a trained neural network respond to handwritten digits.

It combines a PyTorch-based MNIST classifier with activation analysis, neuron selectivity measurements, correlation-based graph construction, PCA-based dimensionality reduction, and an interactive 3D visualization built using React and Three.js.

The goal is to make internal neural-network representations easier to inspect and explore.

---

## Overview

The project trains a Multi-Layer Perceptron (MLP) on the MNIST handwritten digit dataset and analyzes the activations of its two hidden layers.

Each hidden neuron is represented as a node in a 3D environment. The visualization includes information derived from the neuron's responses to the MNIST test images.

### Neural network architecture

| Layer | Dimensions | Activation |
|---|---:|---|
| Input | 784 | Flatten |
| Hidden Layer 1 | 784 → 128 | ReLU |
| Hidden Layer 2 | 128 → 64 | ReLU |
| Output | 64 → 10 | Logits |

- Total trainable parameters: 109,386
- Loss function: Cross Entropy
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 5
- Batch size: 64
- Compute device: Apple Silicon MPS when available, otherwise CPU

---

## How It Works

### 1. Model Training

The MNIST dataset is used to train a two-hidden-layer MLP using PyTorch.

The trained model weights are saved to:

`models/mnist_mlp.pth`

### 2. Activation Collection

Forward hooks are registered on the ReLU activation layers to capture the hidden-layer outputs.

Activations are collected for the 10,000 images in the MNIST test split.

Resulting activation dimensions:

- Layer 1: 10,000 × 128
- Layer 2: 10,000 × 64

The activation data and corresponding labels are saved in:

`experiments/mnist_activations.npz`

### 3. Neuron Analysis

Each neuron is analyzed using its responses across the ten digit classes.

The analysis calculates:

- Mean activation for each digit class.
- Percentage of samples that activate each neuron.
- Preferred digit, based on the highest class-wise mean activation.
- Selectivity score, comparing the strongest and second-strongest class mean responses.

The results are saved in:

`experiments/all_neuron_analysis.npz`

### 4. Correlation Graph Construction

A graph is constructed using the activation profiles of the hidden neurons.

- Each neuron is represented as a node.
- Pearson correlation is calculated between neuron activation profiles within each hidden layer.
- An edge is created when the correlation is at least 0.70.
- Neurons with constant activation profiles are excluded from correlation calculations.

These edges represent similarity in activation patterns, not actual synaptic connections.

The graph data is exported to:

`experiments/neuron_universe.json`

### 5. 3D Position Generation

Each neuron's activation profile across the test dataset is standardized.

Principal Component Analysis (PCA) reduces these high-dimensional profiles to three dimensions.

The resulting coordinates are used to position the neurons in 3D space. An additional horizontal offset separates the two hidden layers visually.

### 6. Interactive Visualization

The frontend uses React, React Three Fiber, Three.js and Drei to render the neuron universe.

Features include:

- Interactive 3D neuron visualization.
- Neuron selection.
- Neuron information on hover and selection.
- Layer-based visual distinction.
- Activation-dependent neuron sizing.
- Correlation-based connections.
- Camera rotation and zoom controls.

---

## Tech Stack

### Machine Learning and Analysis

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- NetworkX
- Matplotlib
- Plotly

### Frontend and Visualization

- React
- Vite
- Three.js
- React Three Fiber
- Drei
- React Three Postprocessing

### Dataset

- MNIST handwritten digit dataset

---

## Project Structure

```text
NEURAL-COSMOS/
│
├── experiments/
│   ├── all_neuron_analysis.npz
│   ├── digit_responses.npz
│   ├── mnist_activations.npz
│   ├── neuron_universe.json
│   ├── neuron_universe_3d.html
│   └── visualizations
│
├── frontend/
│   ├── public/
│   │   └── data/
│   │       └── neuron_universe.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── NeuralUniverse.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── package-lock.json
│
├── models/
│   └── mnist_mlp.pth
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── collect_activations.py
│   ├── analyze_all_neurons.py
│   ├── build_3d_neuron_universe.py
│   ├── export_3d_positions.py
│   └── additional analysis and visualization scripts
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Jash640/NEURAL-COSMOS.git
cd NEURAL-COSMOS
```

### 2. Set up the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Train the model

```bash
python src/train.py
```

The MNIST training dataset is downloaded automatically if it is not already present.

### 4. Evaluate the model

```bash
python src/evaluate.py
```

### 5. Collect hidden-layer activations

```bash
python src/collect_activations.py
```

### 6. Analyze neuron responses

```bash
python src/analyze_all_neurons.py
```

### 7. Construct the neuron graph

```bash
python src/build_3d_neuron_universe.py
```

### 8. Generate 3D neuron coordinates

```bash
python src/export_3d_positions.py
```

### 9. Update frontend visualization data

```bash
cp experiments/neuron_universe.json frontend/public/data/neuron_universe.json
```

### 10. Launch the frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite in your browser.

---

## Existing Experiment Artifacts

The repository includes saved outputs from the experiments, including:

- Trained model checkpoint.
- Hidden-layer activation arrays.
- Neuron analysis results.
- Digit response data.
- Correlation graph data.
- 3D neuron coordinates.
- Generated analysis visualizations.

The MNIST dataset, Python virtual environment, and frontend dependencies are excluded from version control.

---

## Project Objective

NEURAL COSMOS is an exploration of neural-network interpretability through interactive visualization.

Rather than treating a trained model as a black box, the project examines the activation patterns of individual hidden neurons, compares their responses across input classes, and maps similarities between their response profiles into an interactive 3D environment.

