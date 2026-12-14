// Checks the fast greedy (lazy scoring) against the plain one, pick for pick:
// on random kernels with ties, and on the page's own data with and without uncertainty.
// Usage: node scripts/check-greedy.ts
import { gramMatrix, herdingSelect, herdingSelectPlain, mulberry32, rbfKernel } from '../src/lib/al.ts';
import { loadData } from './load.ts';

let fails = 0;
const same = (a: number[], b: number[], what: string) => {
  const ok = a.length === b.length && a.every((x, i) => x === b[i]);
  if (!ok) { fails++; console.log('DIFFERENT', what, a.join(','), '|', b.join(',')); }
};

const rand = mulberry32(7);
for (let t = 0; t < 30; t++) {
  const n = 60;
  const K = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) {
    // coarse values so exact ties happen
    const v = i === j ? 1 : Math.round(rand() * 8) / 8;
    K[i * n + j] = v; K[j * n + i] = v;
  }
  const u = t % 2 ? Float64Array.from({ length: n }, () => Math.round(rand() * 4) / 4) : null;
  const lSet = t % 3 ? [] : [3, 17];
  same(herdingSelect(K, n, lSet, 15, u), herdingSelectPlain(K, n, lSet, 15, u), `random kernel ${t}`);
}

const { pool } = loadData();
const K = rbfKernel(gramMatrix(pool), pool.n, 1);
same(herdingSelect(K, pool.n, [], 30, null), herdingSelectPlain(K, pool.n, [], 30, null), 'pool, MaxHerding');
const u = Float64Array.from({ length: pool.n }, (_, i) => (i * 7919 % 1000) / 1000);
same(herdingSelect(K, pool.n, [5, 9, 400], 30, u), herdingSelectPlain(K, pool.n, [5, 9, 400], 30, u), 'pool, weighted');

console.log(fails ? `${fails} FAILED` : 'fast greedy matches the plain greedy on 32 cases');
process.exit(fails ? 1 : 0);
