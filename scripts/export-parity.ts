// Writes the inputs and this port's picks for parity/check_parity.py, which runs
// Borealis's own herding.py and uherding.py on the same inputs.
// Cases: MaxHerding's first 10 picks (no labels yet), then UHerding rounds 2 to 5 of the
// page's run (10, 20, 30, 40 labels in hand, 10 picks each, temperature scaling and
// adaptive radius on).
// Usage: node scripts/export-parity.ts <out folder>
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { adaptiveDelta, findTemperature, gramMatrix, herdingSelect, logitsOf, methodOpts, rbfKernel, runActiveLearning, trainLinear, CLASSES } from '../src/lib/al.ts';
import { loadData } from './load.ts';

const out = process.argv[2];
if (!out) throw new Error('give an out folder');
mkdirSync(out, { recursive: true });
const { pool, test } = loadData();

writeFileSync(join(out, 'feats.f32'), Buffer.from(pool.feats.buffer));
const G = gramMatrix(pool);
const cases: unknown[] = [];

// MaxHerding, empty labelled set, delta 1.0
cases.push({ kind: 'maxherding', lSet: [], delta: 1, picks: herdingSelect(rbfKernel(G, pool.n, 1), pool.n, [], 10, null) });

// UHerding rounds 2 to 5, with the labelled set the page's run had at that point
const run = [...runActiveLearning(pool, test, methodOpts('uherding', 1, 5, 10), G)];
for (let r = 1; r < 5; r++) {
  const prev = run[r - 1];
  const lSet = prev.labelled;
  const delta = adaptiveDelta(pool, lSet);
  const temp = findTemperature(pool.feats, pool.d, lSet, pool.labels);
  const logits = new Float32Array(pool.n * CLASSES);
  const z = new Float64Array(CLASSES);
  for (let i = 0; i < pool.n; i++) { logitsOf(prev.model, pool.feats, i, z); logits.set(z, i * CLASSES); }
  const file = `logits-r${r + 1}.f32`;
  writeFileSync(join(out, file), Buffer.from(logits.buffer));
  const picks = run[r].labelled.slice(lSet.length);
  // the temperature step: the model trained on the first 70%, its logits on the held-out 30%
  const nVal = Math.floor(lSet.length * 0.3);
  const tm = trainLinear(pool.feats, pool.d, lSet.slice(0, lSet.length - nVal), pool.labels);
  const val = lSet.slice(lSet.length - nVal);
  const valLogits = val.map((i) => { logitsOf(tm, pool.feats, i, z); return Array.from(z); });
  const valLabels = val.map((i) => pool.labels[i]);
  cases.push({ kind: 'uherding', round: r + 1, lSet, delta, temp, logits: file, picks, deltaUsed: run[r].delta, tempUsed: run[r].temp, valLogits, valLabels });
}
writeFileSync(join(out, 'cases.json'), JSON.stringify({ n: pool.n, d: pool.d, classes: CLASSES, cases }, null, 1));
console.log('wrote', cases.length, 'cases to', out);
