// Turns the shipped pixels into features: PCA basis from the pool (scripts/prep-data.ts),
// then unit-length rows, as uherding.py normalises its features.
import { normaliseRows, type Pool, type TestSet } from './al.ts';

export const PIX = 784;

export interface Basis { dims: number; mean: Float32Array; comps: Float32Array }

export function basisFrom(buf: ArrayBuffer, dims: number): Basis {
  const f = new Float32Array(buf);
  return { dims, mean: f.subarray(0, PIX), comps: f.subarray(PIX, PIX + dims * PIX) };
}

export function project(basis: Basis, pixels: Uint8Array | Float32Array, n: number, scale = 255): Float32Array {
  const { dims, mean, comps } = basis;
  const out = new Float32Array(n * dims);
  const row = new Float32Array(PIX);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < PIX; k++) row[k] = pixels[i * PIX + k] / scale - mean[k];
    for (let c = 0; c < dims; c++) {
      let s = 0;
      const o = c * PIX;
      for (let k = 0; k < PIX; k++) s += comps[o + k] * row[k];
      out[i * dims + c] = s;
    }
  }
  normaliseRows(out, n, dims);
  return out;
}

export interface Loaded {
  pool: Pool;
  test: TestSet;
  basis: Basis;
  poolPixels: Uint8Array;
  testPixels: Uint8Array;
}

export function build(poolPx: Uint8Array, poolY: Uint8Array, testPx: Uint8Array, testY: Uint8Array, pcaBuf: ArrayBuffer, dims: number): Loaded {
  const basis = basisFrom(pcaBuf, dims);
  const pn = poolY.length, tn = testY.length;
  return {
    pool: { n: pn, d: dims, feats: project(basis, poolPx, pn), labels: poolY },
    test: { n: tn, feats: project(basis, testPx, tn), labels: testY },
    basis,
    poolPixels: poolPx,
    testPixels: testPx,
  };
}
