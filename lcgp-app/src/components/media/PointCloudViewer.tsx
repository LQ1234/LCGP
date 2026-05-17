"use client";

import { useEffect, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { fileURL } from "@/lib/api";

interface Props {
  path: string;
}

function PointCloudMesh({ url }: { url: string }) {
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);

  useEffect(() => {
    let cancelled = false;
    const loader = new PLYLoader();

    fetch(url)
      .then((res) => res.arrayBuffer())
      .then((buffer) => {
        if (cancelled) return;
        const geo = loader.parse(buffer);
        geo.computeBoundingSphere();
        if (!cancelled) setGeometry(geo);
      })
      .catch((err) => console.error("Failed to load PLY:", err));

    return () => {
      cancelled = true;
    };
  }, [url]);

  if (!geometry) return null;

  return (
    <points geometry={geometry}>
      <pointsMaterial
        vertexColors
        size={0.3}
        sizeAttenuation
      />
    </points>
  );
}

function AutoCenter() {
  const { scene, camera } = useThree();
  useEffect(() => {
    // Wait a frame for the points to be added
    const timer = setTimeout(() => {
      const box = new THREE.Box3().setFromObject(scene);
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z);
      if (maxDim > 0) {
        camera.position.set(
          center.x + maxDim * 0.8,
          center.y + maxDim * 0.8,
          center.z + maxDim * 0.8
        );
        camera.lookAt(center);
      }
    }, 100);
    return () => clearTimeout(timer);
  }, [scene, camera]);
  return null;
}

export default function PointCloudViewer({ path }: Props) {
  const url = fileURL(path);

  return (
    <div className="w-full h-full bg-black">
      <Canvas camera={{ fov: 60, near: 0.1, far: 10000, up: [0, 0, 1] }}>
        <ambientLight intensity={0.5} />
        <PointCloudMesh url={url} />
        <OrbitControls />
        <AutoCenter />
        {/* Rotate helpers to match Z-up world coordinates */}
        <group rotation={[-Math.PI / 2, 0, 0]}>
          <axesHelper args={[10]} />
          <gridHelper args={[100, 50, "#333", "#222"]} />
        </group>
      </Canvas>
    </div>
  );
}
