
import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import {
  Line,
  OrbitControls,
  Html,
  Stars,
} from "@react-three/drei";
import {
  EffectComposer,
  Bloom,
  Vignette,
} from "@react-three/postprocessing";

// ------------------------------------------
// NEURON COMPONENT
// ------------------------------------------

function Neuron({ node, selected, onSelect }) {
  const [hovered, setHovered] = useState(false);

  const position = [
    node.position.x * 0.065,
    node.position.y * 0.065,
    node.position.z * 0.065,
  ];

  const isLayerOne = node.layer === "Layer 1";

  const color = node.inactive
    ? "#526070"
    : isLayerOne
      ? "#55eaff"
      : "#a78bfa";

  const radius = node.inactive
    ? 0.045
    : 0.045 + Math.min(
        0.07,
        Math.sqrt(node.mean_activation) * 0.018
      );

  return (
    <group position={position}>

      {/* Outer luminous halo */}
      {!node.inactive && (
        <mesh>
          <sphereGeometry args={[radius * 2.5, 16, 16]} />
          <meshBasicMaterial
            color={color}
            transparent
            opacity={selected ? 0.22 : hovered ? 0.15 : 0.07}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Main neuron body */}
      <mesh
        onClick={(event) => {
          event.stopPropagation();
          onSelect(node);
        }}
        onPointerOver={(event) => {
          event.stopPropagation();
          setHovered(true);
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          setHovered(false);
          document.body.style.cursor = "auto";
        }}
      >
        <icosahedronGeometry args={[radius, 2]} />

        <meshStandardMaterial
          color={selected ? "#ffffff" : color}
          metalness={0.3}
          roughness={0.16}
          emissive={node.inactive ? "#111820" : color}
          emissiveIntensity={
            selected ? 4 : hovered ? 2.8 : 1.5
          }
        />
      </mesh>

      {/* Selection ring */}
      {selected && (
        <mesh>
          <torusGeometry
            args={[radius * 2.2, 0.012, 12, 48]}
          />
          <meshBasicMaterial color="#ffffff" />
        </mesh>
      )}

      {/* Hover information */}
      {hovered && (
        <Html distanceFactor={11}>
          <div className="neuron-tooltip">
            <strong>{node.id}</strong>
            <span>{node.layer}</span>
            <span>
              Preferred digit:{" "}
              {node.inactive ? "None" : node.preferred_digit}
            </span>
            <span>
              Mean activation: {node.mean_activation.toFixed(3)}
            </span>
          </div>
        </Html>
      )}

    </group>
  );
}


// ------------------------------------------
// CORRELATION CONNECTIONS
// ------------------------------------------

function NeuralConnections({ edges, nodeMap, selectedId }) {
  return (
    <>
      {edges.map((edge, index) => {
        const source = nodeMap.get(edge.source);
        const target = nodeMap.get(edge.target);

        if (!source || !target) return null;

        const start = [
          source.position.x * 0.065,
          source.position.y * 0.065,
          source.position.z * 0.065,
        ];

        const end = [
          target.position.x * 0.065,
          target.position.y * 0.065,
          target.position.z * 0.065,
        ];

        const connectedToSelected =
          selectedId === edge.source ||
          selectedId === edge.target;

        const layerOne = source.layer === "Layer 1";

        const color = connectedToSelected
          ? "#ffffff"
          : layerOne
            ? "#29dfff"
            : "#9670ff";

        return (
          <Line
            key={`${edge.source}-${edge.target}-${index}`}
            points={[start, end]}
            color={color}
            transparent
            opacity={
              connectedToSelected
                ? 0.95
                : 0.3 + edge.correlation * 0.35
            }
            lineWidth={connectedToSelected ? 2 : 1}
          />
        );
      })}
    </>
  );
}


// ------------------------------------------
// THREE.JS SCENE
// ------------------------------------------

function NeuralScene({ data, selectedNeuron, onSelect }) {
  const nodeMap = useMemo(
    () => new Map(
      data.nodes.map((node) => [node.id, node])
    ),
    [data]
  );

  return (
    <>
      {/* Environment */}
      <color attach="background" args={["#000000"]} />

      <ambientLight intensity={0.35} />

      {/* Cyan illumination */}
      <pointLight
        position={[0, 5, 8]}
        intensity={65}
        color="#00d9ff"
      />

      {/* Violet illumination */}
      <pointLight
        position={[-7, -4, -5]}
        intensity={45}
        color="#754cff"
      />

      {/* Blue illumination */}
      <pointLight
        position={[7, 3, -4]}
        intensity={35}
        color="#397dff"
      />

      {/* Background stars */}
      <Stars
        radius={70}
        depth={45}
        count={1000}
        factor={2}
        saturation={0}
        fade
        speed={0.3}
      />

      {/* Actual measured correlation relationships */}
      <NeuralConnections
        edges={data.edges}
        nodeMap={nodeMap}
        selectedId={selectedNeuron?.id}
      />

      {/* Actual trained network neurons */}
      {data.nodes.map((node) => (
        <Neuron
          key={node.id}
          node={node}
          selected={selectedNeuron?.id === node.id}
          onSelect={onSelect}
        />
      ))}

      {/* Camera controls */}
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.06}
        rotateSpeed={0.7}
        zoomSpeed={0.8}
        minDistance={5}
        maxDistance={25}
      />

      {/* Cinematic post-processing */}
      <EffectComposer>
        <Bloom
          luminanceThreshold={0.15}
          luminanceSmoothing={0.25}
          intensity={1.5}
          mipmapBlur
        />

        <Vignette
          eskil={false}
          offset={0.15}
          darkness={0.65}
        />
      </EffectComposer>
    </>
  );
}


// ------------------------------------------
// MAIN NEURAL UNIVERSE
// ------------------------------------------

export default function NeuralUniverse({ onNeuronSelect }) {
  const [data, setData] = useState(null);
  const [selectedNeuron, setSelectedNeuron] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;

    fetch("/data/neuron_universe.json")
      .then((response) => {
        if (!response.ok) {
          throw new Error(
            `Neural data request failed: ${response.status}`
          );
        }

        return response.json();
      })
      .then((json) => {
        if (cancelled) return;

        if (!json.nodes || !json.edges) {
          throw new Error("Invalid neural universe data.");
        }

        setData(json);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err.message);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  function handleSelect(node) {
    setSelectedNeuron(node);
    onNeuronSelect?.(node);
  }

  if (error) {
    return (
      <div className="scene-message">
        Neural universe error: {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="scene-message">
        Initializing neural universe...
      </div>
    );
  }

  return (
    <div className="neural-scene">

      <div className="scene-label layer-one-label">
        LAYER 01 · 128 NEURONS
      </div>

      <div className="scene-label layer-two-label">
        LAYER 02 · 64 NEURONS
      </div>

      <Canvas
        camera={{
          position: [0, 0, 14],
          fov: 48,
        }}
        dpr={[1, 1.5]}
        gl={{
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
        toneMapping: 3,
        }}
      >
        <NeuralScene
          data={data}
          selectedNeuron={selectedNeuron}
          onSelect={handleSelect}
        />
      </Canvas>

      <div className="scene-controls">
        DRAG TO ROTATE
        <span>·</span>
        SCROLL TO ZOOM
        <span>·</span>
        CLICK TO INSPECT
      </div>

    </div>
  );
}
