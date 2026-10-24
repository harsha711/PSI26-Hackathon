import * as THREE from './vendor/three.module.min.js';

export async function loadRealMesh(id) {
  const [meta, buffer] = await Promise.all([
    fetch(`./assets/mesh/${id}.json`).then(r => { if (!r.ok) throw new Error(`Mesh meta: ${r.status}`); return r.json(); }),
    fetch(`./assets/mesh/${id}.bin`).then(r => { if (!r.ok) throw new Error(`Mesh data: ${r.status}`); return r.arrayBuffer(); }),
  ]);
  const verts = new Float32Array(buffer, 0, meta.n_verts * 3);
  const faces = new Uint32Array(buffer, meta.n_verts * 12, meta.n_faces * 3);
  const faceLabel = new Uint16Array(buffer, meta.n_verts * 12 + meta.n_faces * 12, meta.n_faces);
  const mgxToPng = new Map();
  meta.pngToMgx.forEach((mgx, png) => { if (mgx) mgxToPng.set(mgx, [...(mgxToPng.get(mgx) || []), png]); });
  return { meta, verts, faces, faceLabel, mgxToPng };
}

// Plane coordinates from the export: the cut is z = 0 and the training crop spans [-1, 1] in x and y.
const KEEP_BELOW = [new THREE.Plane(new THREE.Vector3(0, 0, -1), 0)];
const KEEP_ABOVE = [new THREE.Plane(new THREE.Vector3(0, 0, 1), 0)];
const BOX = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([x, y]) => new THREE.Plane(new THREE.Vector3(x, y, 0), 1));

export function createRealMeshView(data, colorForMgx) {
  const { verts, faces, faceLabel } = data;
  const n = faceLabel.length;
  const positions = new Float32Array(n * 9), colors = new Float32Array(n * 9), base = new Float32Array(n * 9);
  const facesOf = new Map();
  for (let f = 0; f < n; f++) {
    const [r, g, b] = colorForMgx(faceLabel[f]);
    for (let k = 0; k < 3; k++) {
      const v = faces[f * 3 + k], o = f * 9 + k * 3;
      positions[o] = verts[v * 3]; positions[o + 1] = verts[v * 3 + 1]; positions[o + 2] = verts[v * 3 + 2];
      base[o] = r; base[o + 1] = g; base[o + 2] = b;
    }
    if (!facesOf.has(faceLabel[f])) facesOf.set(faceLabel[f], []);
    facesOf.get(faceLabel[f]).push(f);
  }
  colors.set(base);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();

  const group = new THREE.Group();
  const worldPlanes = { below: [...KEEP_BELOW, ...BOX].map(p => p.clone()), above: [...KEEP_ABOVE, ...BOX].map(p => p.clone()) };
  const solid = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .8, metalness: .02, flatShading: true, side: THREE.DoubleSide, clippingPlanes: worldPlanes.below }));
  const ghost = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x7fb894, transparent: true, opacity: .035, fog: false, side: THREE.DoubleSide, depthWrite: false, clippingPlanes: worldPlanes.above }));
  const texture = new THREE.CanvasTexture(document.createElement('canvas'));
  texture.colorSpace = THREE.SRGBColorSpace;
  const maskPlane = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity: .93, side: THREE.DoubleSide }));
  maskPlane.position.z = .002;
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(2, 2)), new THREE.LineBasicMaterial({ color: 0xc4f1c0, transparent: true, opacity: .8 }));
  frame.position.z = .003;
  group.add(solid, ghost, maskPlane, frame);
  let selected = 0;

  function paint(mgx, rgb) {
    for (const f of facesOf.get(mgx) || []) for (let k = 0; k < 9; k += 3) colors.set(rgb || base.subarray(f * 9 + k, f * 9 + k + 3), f * 9 + k);
    geometry.attributes.color.needsUpdate = true;
  }
  return {
    group,
    setMask(canvas) { texture.image = canvas; texture.needsUpdate = true; },
    updateClipping() {
      group.updateMatrixWorld(true);
      [...KEEP_BELOW, ...BOX].forEach((p, i) => worldPlanes.below[i].copy(p).applyMatrix4(group.matrixWorld));
      [...KEEP_ABOVE, ...BOX].forEach((p, i) => worldPlanes.above[i].copy(p).applyMatrix4(group.matrixWorld));
    },
    pick(raycaster) {
      const local = new THREE.Vector3();
      for (const hit of raycaster.intersectObjects([maskPlane, solid], false)) {
        group.worldToLocal(local.copy(hit.point));
        if (Math.abs(local.x) > 1.001 || Math.abs(local.y) > 1.001) continue;
        if (hit.object === maskPlane) return { png: [Math.min(511, Math.floor(hit.uv.x * 512)), Math.min(511, Math.floor((1 - hit.uv.y) * 512))] };
        if (local.z <= .005) return { mgx: faceLabel[hit.faceIndex] };
      }
      return null;
    },
    select(mgx) { if (selected) paint(selected); selected = mgx; if (mgx) paint(mgx, [1, .9, .63]); },
    dispose() { geometry.dispose(); solid.material.dispose(); ghost.material.dispose(); texture.dispose(); maskPlane.geometry.dispose(); maskPlane.material.dispose(); frame.geometry.dispose(); frame.material.dispose(); },
  };
}
