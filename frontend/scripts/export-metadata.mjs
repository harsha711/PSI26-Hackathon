import fs from 'node:fs';
import path from 'node:path';

const sourceRoot = process.env.PSI_LOCALWORK || '/home/harsha/Documents/psi/localwork';
const chosen = [
  ['sections', '00013'], ['sections', '00027'], ['sections', '00100'], ['sections', '00150'],
  ['tissue', '00013'], ['tissue', '00027'], ['tissue', '00042'], ['tissue', '00200'],
];
const sectionManifest = JSON.parse(fs.readFileSync(path.join(sourceRoot, 'vm_copy/section_masks/manifest.json'), 'utf8'));
const sections = new Map(sectionManifest.sections.map(entry => [entry.file, entry]));
const manifests = {};
for (const kind of ['sections', 'tissue']) {
  const filename = path.join(sourceRoot, `data/synth_cal_${kind}/manifest.jsonl`);
  manifests[kind] = new Map(fs.readFileSync(filename, 'utf8').trim().split('\n').map(line => {
    const row = JSON.parse(line);
    return [row.id, row];
  }));
}

const samples = chosen.map(([kind, number], index) => {
  const id = `synth_cal_${kind}_${number}`;
  const row = manifests[kind].get(id);
  if (!row) throw new Error(`Missing calibrated sample ${id}`);
  const plane = kind === 'sections' ? sections.get(row.source) : null;
  if (kind === 'sections' && !plane) throw new Error(`Missing section metadata for ${row.source}`);
  const asset = `${kind}-${number}`;
  return {
    id,
    title: kind === 'sections' ? `Section ${String(index + 1).padStart(2, '0')}` : `Tissue ${String(index - 3).padStart(2, '0')}`,
    kind: kind === 'sections' ? 'mesh' : 'procedural',
    source: row.source,
    crop: row.box,
    cellCount: row.n_cells,
    renderer: row.renderer,
    seed: row.seed,
    plane: plane ? {
      origin: plane.origin,
      normal: plane.normal,
      angle: plane.angle,
      pixelSize: plane.pixel_size,
      sourceCells: plane.n_cells,
    } : null,
    assets: {
      polyt: `assets/${asset}-polyt.webp`,
      dapi: `assets/${asset}-dapi.webp`,
      mask: `assets/${asset}-mask.png`,
    },
  };
});

fs.writeFileSync('dist/assets/samples.json', JSON.stringify({ samples }, null, 2) + '\n');
console.log(`Wrote ${samples.length} verified sample references`);
