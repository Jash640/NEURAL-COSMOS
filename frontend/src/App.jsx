
import { useState } from "react";
import NeuralUniverse from "./NeuralUniverse";
import "./App.css";

function App() {
  const [selectedNeuron, setSelectedNeuron] = useState(null);

  return (
    <main className="cosmos">

      <header className="minimal-header">
        <div className="wordmark">NEURAL COSMOS</div>
        <div className="experiment-label">EXPERIMENT 001 / MNIST</div>
      </header>

      <section className="universe">
        <NeuralUniverse onNeuronSelect={setSelectedNeuron} />
      </section>

      <div className="minimal-info">
        {selectedNeuron ? (
          <>
            <span>{selectedNeuron.id}</span>
            <span>{selectedNeuron.layer}</span>
            <span>
              ACTIVATION {selectedNeuron.mean_activation.toFixed(3)}
            </span>
          </>
        ) : (
          <span>192 NEURONS · EXPLORE THE NETWORK</span>
        )}
      </div>

      <div className="minimal-controls">
        DRAG TO EXPLORE · SCROLL TO ZOOM · CLICK TO INSPECT
      </div>

    </main>
  );
}

export default App;
