// Builds public/data from the MNIST files (yann.lecun.com/exdb/mnist, CC BY-SA 3.0).
// Usage: node scripts/prep-data.ts <folder holding the four unzipped MNIST idx files>
// Writes (gzipped): pool.u8 (POOL x 784 pixels), pool-labels.u8, test.u8, test-labels.u8,
// pca.f32 (784 mean, then DIMS x 784 components), meta.json.
import { readFileSync, writeFileSync as writeRaw, mkdirSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join } from 'node:path';
import { mulberry32, permutation } from '../src/lib/al.ts';

const POOL = 2000, TEST = 1000, DIMS = 50, PIX = 784, SEED = 2027;
const writeFileSync = (f: string, b: Uint8Array | Buffer | string) => (f.endsWith('.json') ? writeRaw(f, b) : writeRaw(f + '.gz', gzipSync(b, { level: 9 })));
const src = process.argv[2];
if (!src) throw new Error('give the MNIST folder');
const out = join(import.meta.dirname, '..', 'public', 'data');
mkdirSync(out, { recursive: true });

const images = (f: string) => readFileSync(join(src, f)).subarray(16);
const labels = (f: string) => readFileSync(join(src, f)).subarray(8);
const trI = images('train-images-idx3-ubyte'), trL = labels('train-labels-idx1-ubyte');
const teI = images('t10k-images-idx3-ubyte'), teL = labels('t10k-labels-idx1-ubyte');

const rand = mulberry32(SEED);
const poolIdx = permutation(60000, rand).slice(0, POOL);
const testIdx = permutation(10000, rand).slice(0, TEST);
const take = (I: Uint8Array, L: Uint8Array, idx: number[]) => {
  const x = new Uint8Array(idx.length * PIX), y = new Uint8Array(idx.length);
  idx.forEach((s, r) => { x.set(I.subarray(s * PIX, (s + 1) * PIX), r * PIX); y[r] = L[s]; });
  return { x, y };
};
const pool = take(trI, trL, poolIdx), test = take(teI, teL, testIdx);

// PCA on the pool's pixels (no labels used): covariance, then subspace iteration.
const mean = new Float64Array(PIX);
for (let i = 0; i < POOL; i++) for (let k = 0; k < PIX; k++) mean[k] += pool.x[i * PIX + k] / 255 / POOL;
const C = new Float64Array(PIX * PIX);
const row = new Float64Array(PIX);
for (let i = 0; i < POOL; i++) {
  for (let k = 0; k < PIX; k++) row[k] = pool.x[i * PIX + k] / 255 - mean[k];
  for (let a = 0; a < PIX; a++) {
    const ra = row[a];
    if (ra === 0) continue;
    const o = a * PIX;
    for (let b = a; b < PIX; b++) C[o + b] += ra * row[b];
  }
}
for (let a = 0; a < PIX; a++) for (let b = a; b < PIX; b++) { C[a * PIX + b] /= POOL; C[b * PIX + a] = C[a * PIX + b]; }

const K = DIMS + 10;
let Q = Array.from({ length: K }, () => Float64Array.from({ length: PIX }, () => rand() - 0.5));
const orth = (V: Float64Array[]) => {
  for (let i = 0; i < V.length; i++) {
    for (let j = 0; j < i; j++) {
      let dot = 0;
      for (let k = 0; k < PIX; k++) dot += V[i][k] * V[j][k];
      for (let k = 0; k < PIX; k++) V[i][k] -= dot * V[j][k];
    }
    let s = 0;
    for (let k = 0; k < PIX; k++) s += V[i][k] ** 2;
    s = Math.sqrt(s);
    for (let k = 0; k < PIX; k++) V[i][k] /= s;
  }
};
const mul = (v: Float64Array) => {
  const r = new Float64Array(PIX);
  for (let a = 0; a < PIX; a++) { let s = 0; const o = a * PIX; for (let b = 0; b < PIX; b++) s += C[o + b] * v[b]; r[a] = s; }
  return r;
};
orth(Q);
for (let it = 0; it < 40; it++) { Q = Q.map(mul); orth(Q); }
// Rayleigh-Ritz: eigenvectors of Q C Q^T by Jacobi, sorted by eigenvalue
const CQ = Q.map(mul);
const B = Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => { let s = 0; for (let k = 0; k < PIX; k++) s += Q[i][k] * CQ[j][k]; return s; }));
const V = Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => (i === j ? 1 : 0)));
for (let sweep = 0; sweep < 50; sweep++) {
  let off = 0;
  for (let p = 0; p < K; p++) for (let q = p + 1; q < K; q++) {
    off += B[p][q] ** 2;
    if (Math.abs(B[p][q]) < 1e-15) continue;
    const th = (B[q][q] - B[p][p]) / (2 * B[p][q]);
    const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
    const c = 1 / Math.sqrt(t * t + 1), s = t * c;
    for (let k = 0; k < K; k++) { const a = B[k][p], b = B[k][q]; B[k][p] = c * a - s * b; B[k][q] = s * a + c * b; }
    for (let k = 0; k < K; k++) { const a = B[p][k], b = B[q][k]; B[p][k] = c * a - s * b; B[q][k] = s * a + c * b; }
    for (let k = 0; k < K; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
  }
  if (off < 1e-20) break;
}
const order = Array.from({ length: K }, (_, i) => i).sort((a, b) => B[b][b] - B[a][a]).slice(0, DIMS);
const pca = new Float32Array(PIX + DIMS * PIX);
pca.set(mean, 0);
let total = 0, kept = 0;
for (let a = 0; a < PIX; a++) total += C[a * PIX + a];
order.forEach((e, r) => {
  kept += B[e][e];
  for (let k = 0; k < PIX; k++) { let s = 0; for (let j = 0; j < K; j++) s += V[j][e] * Q[j][k]; pca[PIX + r * PIX + k] = s; }
});

writeFileSync(join(out, 'pool.u8'), pool.x);
writeFileSync(join(out, 'pool-labels.u8'), pool.y);
writeFileSync(join(out, 'test.u8'), test.x);
writeFileSync(join(out, 'test-labels.u8'), test.y);
writeFileSync(join(out, 'pca.f32'), Buffer.from(pca.buffer));
writeFileSync(join(out, 'meta.json'), JSON.stringify({
  source: 'MNIST (LeCun, Cortes, Burges), CC BY-SA 3.0',
  seed: SEED, pool: POOL, test: TEST, dims: DIMS,
  poolFrom: 'train set, 60,000', testFrom: 'test set, 10,000',
  varianceKept: +(kept / total).toFixed(4),
}, null, 2));
console.log('variance kept by', DIMS, 'components:', (kept / total).toFixed(4));
