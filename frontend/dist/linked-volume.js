// A small, fully synthetic 3D tissue. Shared grid vertices make neighboring
// cells meet exactly; every displayed 2D label is cut from these same cells.
const NX = 10, NY = 11, NZ = 6;
const R = .25, Z0 = -1.08, DZ = 2.16 / NZ;

function vertex(baseX, baseY, z) {
  // Rounding makes corners shared by adjacent hexagons bit-for-bit identical.
  const x = Math.round(baseX * 1e6) / 1e6, y = Math.round(baseY * 1e6) / 1e6;
  const jitterX = (Math.sin(x * 37.71 + y * 81.53) * 43758.5453) % 1;
  const jitterY = (Math.sin(x * 61.83 - y * 27.19) * 12543.753) % 1;
  const wx = .028 * Math.sin(2.3 * y + .8 * x) + .033 * jitterX;
  const wy = .026 * Math.sin(2.5 * x - .7 * y) + .033 * jitterY;
  return [x + wx + .07 * z, y + wy - .04 * z, z];
}

export const CELL_EDGES = Array.from({ length: 6 }, (_, i) => [i, (i + 1) % 6])
  .concat(Array.from({ length: 6 }, (_, i) => [i + 6, (i + 1) % 6 + 6]), Array.from({ length: 6 }, (_, i) => [i, i + 6]));
export const CELL_FACES = [[0,5,4,3,2,1],[6,7,8,9,10,11], ...Array.from({ length: 6 }, (_, i) => [i,(i+1)%6,(i+1)%6+6,i+6])];
export const TRIANGLES_PER_CELL = 20;

export function makeLinkedVolume() {
  const cells = [];
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const cx = (i - (NX - 1) / 2 + (j % 2) * .5) * Math.sqrt(3) * R;
    const cy = -1.84 + j * 1.5 * R, cz = Z0 + (k + .5) * DZ;
    const head = (cx / 1.55) ** 2 + ((cy - .28) / 1.38) ** 2 + (cz / 1.04) ** 2 < 1;
    const stalk = cy < -.52 && cy > -1.92 && (cx / .57) ** 2 + (cz / .60) ** 2 < 1;
    if (!head && !stalk) continue;
    const ring = Array.from({ length: 6 }, (_, side) => [cx + R * Math.cos(Math.PI / 6 + side * Math.PI / 3), cy + R * Math.sin(Math.PI / 6 + side * Math.PI / 3)]);
    const corners = ring.map(([x,y]) => vertex(x,y,Z0 + k * DZ)).concat(ring.map(([x,y]) => vertex(x,y,Z0 + (k+1) * DZ)));
    cells.push({ id: cells.length + 1, layer: k, corners, center: vertex(cx,cy,cz) });
  }
  const planes = Array.from({ length: NZ }, (_, k) => Z0 + (k + .5) * DZ);
  return { cells, planes };
}

function inside(x, y, poly) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit;
  }
  return hit;
}

export function cutLinkedVolume(volume, layer, size = 512) {
  const z = volume.planes[layer];
  const labels = new Uint16Array(size * size);
  const areas = new Uint32Array(volume.cells.length + 1);
  const polygons = [];
  let overlaps = 0;
  for (const cell of volume.cells) {
    if (cell.layer !== layer) continue;
    const t = (z - cell.corners[0][2]) / (cell.corners[6][2] - cell.corners[0][2]);
    const polygon = [0,1,2,3,4,5].map(a => {
      const lo = cell.corners[a], hi = cell.corners[a+6];
      const x = lo[0] + t * (hi[0] - lo[0]);
      const y = lo[1] + t * (hi[1] - lo[1]);
      return [(x + 2.05) / 4.10 * size, (2.05 - y) / 4.10 * size];
    });
    polygons.push({ id: cell.id, points: polygon });
    const left = Math.max(0, Math.floor(Math.min(...polygon.map(p => p[0]))));
    const right = Math.min(size - 1, Math.ceil(Math.max(...polygon.map(p => p[0]))));
    const top = Math.max(0, Math.floor(Math.min(...polygon.map(p => p[1]))));
    const bottom = Math.min(size - 1, Math.ceil(Math.max(...polygon.map(p => p[1]))));
    for (let py = top; py <= bottom; py++) for (let px = left; px <= right; px++) {
      if (!inside(px + .5, py + .5, polygon)) continue;
      const off = py * size + px;
      if (labels[off] && labels[off] !== cell.id) overlaps++;
      labels[off] = cell.id;
      areas[cell.id]++;
    }
  }
  return { layer, z, labels, areas, polygons, overlaps, size };
}
