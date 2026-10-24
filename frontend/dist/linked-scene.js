import * as THREE from './vendor/three.module.min.js';
import { CELL_EDGES, CELL_FACES, TRIANGLES_PER_CELL } from './linked-volume.js';

function facePositions(cell) {
  const out = [];
  for (const face of CELL_FACES) {
    for (let i = 1; i < face.length - 1; i++) for (const vertex of [face[0], face[i], face[i+1]]) out.push(...cell.corners[vertex]);
  }
  return out;
}

function edgePositions(cell) {
  const out = [];
  for (const [a,b] of CELL_EDGES) out.push(...cell.corners[a], ...cell.corners[b]);
  return out;
}

function geometry(positions, colors) {
  const result = new THREE.BufferGeometry();
  result.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  if (colors) result.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  result.computeVertexNormals();
  return result;
}

export function createLinkedScene(volume, clip) {
  const group = new THREE.Group();
  const faces = [], colors = [], edges = [];
  for (const cell of volume.cells) {
    const face = facePositions(cell), edge = edgePositions(cell);
    faces.push(...face); edges.push(...edge);
    const color = new THREE.Color().setHSL(.37 + ((cell.id * 47) % 83) / 1000, .28 + ((cell.id * 13) % 17) / 100, .29 + ((cell.id * 11) % 23) / 100);
    for (let i = 0; i < face.length / 3; i++) colors.push(color.r, color.g, color.b);
  }
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .76, metalness: .02, flatShading: true, side: THREE.DoubleSide, clippingPlanes: [clip] });
  const mesh = new THREE.Mesh(geometry(faces, colors), material);
  group.add(mesh);
  const edgeMaterial = new THREE.LineBasicMaterial({ color: 0x95c2a6, transparent: true, opacity: .38, depthWrite: false, clippingPlanes: [clip] });
  const lineMesh = new THREE.LineSegments(geometry(edges), edgeMaterial);
  group.add(lineMesh);

  const selectedFill = new THREE.Mesh(geometry([]), new THREE.MeshBasicMaterial({ color: 0xffe5a0, transparent: true, opacity: .45, side: THREE.DoubleSide, depthTest: false, depthWrite: false }));
  selectedFill.renderOrder = 8; selectedFill.visible = false; group.add(selectedFill);
  const selectedEdges = new THREE.LineSegments(geometry([]), new THREE.LineBasicMaterial({ color: 0xffeda8, depthTest: false, depthWrite: false }));
  selectedEdges.renderOrder = 9; selectedEdges.visible = false; group.add(selectedEdges);

  return {
    group, mesh, material, edgeMaterial,
    cellFromFace(faceIndex) { return volume.cells[Math.floor(faceIndex / TRIANGLES_PER_CELL)] ?? null; },
    select(cell) {
      selectedFill.geometry.dispose(); selectedEdges.geometry.dispose();
      selectedFill.geometry = geometry(facePositions(cell));
      selectedEdges.geometry = geometry(edgePositions(cell));
      selectedFill.visible = selectedEdges.visible = true;
    },
    clear() { selectedFill.visible = selectedEdges.visible = false; },
    setCut(enabled) {
      material.clippingPlanes = edgeMaterial.clippingPlanes = enabled ? [clip] : [];
      material.needsUpdate = edgeMaterial.needsUpdate = true;
    },
  };
}
