import assert from 'node:assert/strict';
import { CELL_FACES, TRIANGLES_PER_CELL, makeLinkedVolume, cutLinkedVolume } from '../dist/linked-volume.js';

const volume = makeLinkedVolume();
assert.equal(volume.planes.length, 6);
assert.equal(CELL_FACES.reduce((sum, face) => sum + face.length - 2, 0), TRIANGLES_PER_CELL);
assert.ok(volume.cells.length > 100);

for (const cell of volume.cells) {
  assert.equal(cell.corners.length, 12);
  assert.ok(cell.id > 0 && cell.id <= 65535);
  assert.ok(cell.layer >= 0 && cell.layer < volume.planes.length);
}

for (let layer = 0; layer < volume.planes.length; layer++) {
  const cut = cutLinkedVolume(volume, layer);
  const cellsHere = volume.cells.filter(cell => cell.layer === layer);
  assert.equal(cut.polygons.length, cellsHere.length);
  assert.equal(cut.overlaps, 0, `overlapping raster labels in cut ${layer + 1}`);
  const ids = new Set(cellsHere.map(cell => cell.id));
  for (const cell of cellsHere) assert.ok(cut.areas[cell.id] > 0, `3D cell ${cell.id} absent from its cut`);
  for (const id of cut.labels) assert.ok(id === 0 || ids.has(id), `unknown ID ${id} in cut ${layer + 1}`);
  console.log(`cut ${layer + 1}: ${cellsHere.length} cells, ${cut.labels.filter(Boolean).length} labeled pixels, no overlaps`);
}
console.log(`Linked geometry verified: ${volume.cells.length} 3D cells across six cuts.`);
