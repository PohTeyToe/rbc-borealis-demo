// Active learning core: a TypeScript port of the selection step in RBC Borealis's
// Uncertainty Herding code (github.com/BorealisAI/uherding, deep-al/pycls/al/uherding.py
// and herding.py, CC BY-NC-SA 4.0), plus the Margin baseline (pycls/al/Sampling.py),
// temperature search (pycls/calibration/temperature_scaling.py) and a linear classifier.
// This file is an adaptation of that code and is shared under CC BY-NC-SA 4.0.
// Runs the same in the browser and in Node (scripts/experiment.ts).

export type Method = 'random' | 'margin' | 'maxherding' | 'uherding';

export interface Pool {
  n: number; // pool size
  d: number; // feature dims
  feats: Float32Array; // n*d, rows L2-normalised (as uherding.py does)
  labels: Uint8Array; // the answer key, read only when a point is "labelled"
}

export interface TestSet {
  n: number;
  feats: Float32Array;
  labels: Uint8Array;
}

export const CLASSES = 10;

// ---------- small helpers ----------

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function permutation(n: number, rand: () => number): number[] {
  const p = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

export function normaliseRows(x: Float32Array, n: number, d: number) {
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k < d; k++) s += x[i * d + k] ** 2;
    const inv = 1 / Math.sqrt(s || 1);
    for (let k = 0; k < d; k++) x[i * d + k] *= inv;
  }
}

// ---------- linear classifier (softmax regression) ----------

export interface Linear {
  d: number;
  W: Float32Array; // CLASSES*d
  b: Float32Array; // CLASSES
}

// Full-batch Adam on cross-entropy with a small L2 penalty. Features are unit
// length, so a scale of 10 on the logits' input lets weights stay small.
export const FEAT_SCALE = 10;

export function trainLinear(
  feats: Float32Array,
  d: number,
  idx: number[],
  labels: ArrayLike<number>,
  steps = 150,
  lr = 0.05,
  l2 = 1e-3,
): Linear {
  const C = CLASSES;
  const n = idx.length;
  const W = new Float32Array(C * d);
  const b = new Float32Array(C);
  if (n === 0) return { d, W, b };
  // the labelled rows, scaled, in one contiguous block
  const X = new Float64Array(n * d);
  const Y = new Uint8Array(n);
  idx.forEach((i, r) => { for (let k = 0; k < d; k++) X[r * d + k] = feats[i * d + k] * FEAT_SCALE; Y[r] = labels[i]; });
  const w = new Float64Array(C * d), bb = new Float64Array(C);
  const mW = new Float64Array(C * d), vW = new Float64Array(C * d);
  const mb = new Float64Array(C), vb = new Float64Array(C);
  const gW = new Float64Array(C * d), gb = new Float64Array(C);
  const z = new Float64Array(C);
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  for (let t = 1; t <= steps; t++) {
    gW.fill(0);
    gb.fill(0);
    for (let r = 0; r < n; r++) {
      const o = r * d;
      let mx = -Infinity;
      for (let c = 0; c < C; c++) {
        let s = bb[c];
        const wo = c * d;
        for (let k = 0; k < d; k++) s += w[wo + k] * X[o + k];
        z[c] = s;
        if (s > mx) mx = s;
      }
      let sum = 0;
      for (let c = 0; c < C; c++) { z[c] = Math.exp(z[c] - mx); sum += z[c]; }
      const y = Y[r];
      for (let c = 0; c < C; c++) {
        const g = z[c] / sum - (c === y ? 1 : 0);
        gb[c] += g;
        const wo = c * d;
        for (let k = 0; k < d; k++) gW[wo + k] += g * X[o + k];
      }
    }
    const bc1 = 1 - b1 ** t, bc2 = 1 - b2 ** t;
    for (let j = 0; j < C * d; j++) {
      const g = gW[j] / n + l2 * w[j];
      mW[j] = b1 * mW[j] + (1 - b1) * g;
      vW[j] = b2 * vW[j] + (1 - b2) * g * g;
      w[j] -= (lr * (mW[j] / bc1)) / (Math.sqrt(vW[j] / bc2) + eps);
    }
    for (let c = 0; c < C; c++) {
      const g = gb[c] / n;
      mb[c] = b1 * mb[c] + (1 - b1) * g;
      vb[c] = b2 * vb[c] + (1 - b2) * g * g;
      bb[c] -= (lr * (mb[c] / bc1)) / (Math.sqrt(vb[c] / bc2) + eps);
    }
  }
  W.set(w);
  b.set(bb);
  return { d, W, b };
}

export function logitsOf(m: Linear, feats: Float32Array, i: number, out: Float64Array) {
  const d = m.d, o = i * d;
  for (let c = 0; c < CLASSES; c++) {
    let s = m.b[c];
    const wo = c * d;
    for (let k = 0; k < d; k++) s += m.W[wo + k] * feats[o + k] * FEAT_SCALE;
    out[c] = s;
  }
}

export function softmaxInPlace(z: Float64Array, temp = 1) {
  let mx = -Infinity;
  for (let c = 0; c < z.length; c++) { z[c] /= temp; if (z[c] > mx) mx = z[c]; }
  let s = 0;
  for (let c = 0; c < z.length; c++) { z[c] = Math.exp(z[c] - mx); s += z[c]; }
  for (let c = 0; c < z.length; c++) z[c] /= s;
}

export function predict(m: Linear, feats: Float32Array, i: number): { label: number; probs: Float64Array } {
  const z = new Float64Array(CLASSES);
  logitsOf(m, feats, i, z);
  softmaxInPlace(z);
  let best = 0;
  for (let c = 1; c < CLASSES; c++) if (z[c] > z[best]) best = c;
  return { label: best, probs: z };
}

export function accuracy(m: Linear, test: TestSet): number {
  let ok = 0;
  for (let i = 0; i < test.n; i++) if (predict(m, test.feats, i).label === test.labels[i]) ok++;
  return ok / test.n;
}

// margin uncertainty, as in uherding.py: 1 - (p_top1 - p_top2), softmax of logits / temp
export function marginUncertainty(m: Linear, feats: Float32Array, n: number, temp: number): Float64Array {
  const u = new Float64Array(n);
  const z = new Float64Array(CLASSES);
  for (let i = 0; i < n; i++) {
    logitsOf(m, feats, i, z);
    softmaxInPlace(z, temp);
    let a = -1, b = -1;
    for (let c = 0; c < CLASSES; c++) {
      if (z[c] > a) { b = a; a = z[c]; } else if (z[c] > b) b = z[c];
    }
    u[i] = 1 - (a - b);
  }
  return u;
}

// ---------- temperature search (temperature_scaling.py) ----------

// ECE with n_bins = num_classes (metrics.py ECELoss default), bins (lower, upper].
export function ece(m: Linear, feats: Float32Array, idx: number[], labels: ArrayLike<number>, temp: number): number {
  const bins = CLASSES;
  const conf = new Float64Array(bins), acc = new Float64Array(bins), cnt = new Float64Array(bins);
  const z = new Float64Array(CLASSES);
  for (const i of idx) {
    logitsOf(m, feats, i, z);
    softmaxInPlace(z, temp);
    let best = 0;
    for (let c = 1; c < CLASSES; c++) if (z[c] > z[best]) best = c;
    const p = z[best];
    for (let k = 0; k < bins; k++) {
      if (p > k / bins && p <= (k + 1) / bins) {
        conf[k] += p; acc[k] += best === labels[i] ? 1 : 0; cnt[k]++;
        break;
      }
    }
  }
  let e = 0;
  for (let k = 0; k < bins; k++) if (cnt[k] > 0) e += Math.abs(conf[k] / cnt[k] - acc[k] / cnt[k]) * (cnt[k] / idx.length);
  return e;
}

// train_al.py: hold out the last 30% of the labelled set, train on the rest,
// pick the temperature in 1.0, 1.1, ... 19.9 with the lowest ECE on the held-out part.
export function findTemperature(feats: Float32Array, d: number, lSet: number[], labels: ArrayLike<number>): number {
  const nVal = Math.floor(lSet.length * 0.3);
  if (nVal < 1) return 1;
  const tr = lSet.slice(0, lSet.length - nVal), va = lSet.slice(lSet.length - nVal);
  const m = trainLinear(feats, d, tr, labels);
  let best = Infinity, bestT = 1;
  for (let k = 0; k < 190; k++) {
    const t = Math.round((1 + 0.1 * k) * 10) / 10;
    const e = ece(m, feats, va, labels, t);
    if (e < best) { best = e; bestT = t; }
  }
  return bestT;
}

// ---------- kernel and greedy herding (herding.py / uherding.py select_samples) ----------

// Dot products between all pool rows, computed once (n*n floats).
export function gramMatrix(pool: Pool): Float32Array {
  const { n, d, feats } = pool;
  const G = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    G[i * n + i] = 1;
    for (let j = i + 1; j < n; j++) {
      let dot = 0;
      const a = i * d, b = j * d;
      for (let k = 0; k < d; k++) dot += feats[a + k] * feats[b + k];
      G[i * n + j] = dot;
      G[j * n + i] = dot;
    }
  }
  return G;
}

// RBF kernel exp(-(||x-y|| / delta)^2) on unit rows, where ||x-y||^2 = 2 - 2 x.y
export function rbfKernel(G: Float32Array, n: number, delta: number, out?: Float32Array): Float32Array {
  const K = out ?? new Float32Array(n * n);
  const inv = 1 / (delta * delta);
  for (let i = 0; i < n; i++) {
    K[i * n + i] = 1;
    for (let j = i + 1; j < n; j++) {
      const v = Math.exp(-Math.max(0, 2 - 2 * G[i * n + j]) * inv);
      K[i * n + j] = v;
      K[j * n + i] = v;
    }
  }
  return K;
}

// uherding.py adaptive delta: the smallest distance between two labelled points
export function adaptiveDelta(pool: Pool, lSet: number[]): number {
  const { d, feats } = pool;
  let best = Infinity;
  for (let a = 0; a < lSet.length; a++) for (let b = 0; b < a; b++) {
    let dot = 0;
    const x = lSet[a] * d, y = lSet[b] * d;
    for (let k = 0; k < d; k++) dot += feats[x + k] * feats[y + k];
    const dist = Math.sqrt(Math.max(0, 2 - 2 * dot));
    if (dist > 0 && dist < best) best = dist;
  }
  return best;
}

// Greedy selection. score[i] = mean_j u[j] * max(0, K[i,j] - covered[j]),
// covered[j] = max over picked p of K[p,j]. u = 1 everywhere is MaxHerding.
// Same arithmetic and the same picks as select_samples (argmax, first index on ties), with
// two speed-ups: no N x N difference matrix per step, and lazy evaluation. A point's score
// can only fall as coverage grows, so a stale score is an upper bound, and only the leader
// needs rescoring. A leader whose score is fresh is the true argmax.
export function herdingSelect(
  K: Float32Array,
  n: number,
  lSet: number[],
  budget: number,
  u: Float64Array | null,
): number[] {
  const covered = new Float64Array(n);
  const taken = new Uint8Array(n);
  for (const l of lSet) {
    taken[l] = 1;
    const o = l * n;
    for (let j = 0; j < n; j++) if (K[o + j] > covered[j]) covered[j] = K[o + j];
  }
  const score = (i: number) => {
    const o = i * n;
    let sc = 0;
    if (u) {
      for (let j = 0; j < n; j++) { const g = K[o + j] - covered[j]; if (g > 0) sc += u[j] * g; }
    } else {
      for (let j = 0; j < n; j++) { const g = K[o + j] - covered[j]; if (g > 0) sc += g; }
    }
    return sc / n;
  };
  const bound = new Float64Array(n).fill(Infinity);
  const fresh = new Uint8Array(n);
  const out: number[] = [];
  for (let s = 0; s < budget; s++) {
    fresh.fill(0);
    let arg = -1;
    for (;;) {
      let best = -Infinity;
      arg = -1;
      for (let i = 0; i < n; i++) if (!taken[i] && bound[i] > best) { best = bound[i]; arg = i; }
      if (fresh[arg]) break;
      bound[arg] = score(arg);
      fresh[arg] = 1;
    }
    taken[arg] = 1;
    out.push(arg);
    const o = arg * n;
    for (let j = 0; j < n; j++) if (K[o + j] > covered[j]) covered[j] = K[o + j];
  }
  return out;
}

// The plain version, kept to test the fast one against (scripts/check-greedy.ts).
export function herdingSelectPlain(K: Float32Array, n: number, lSet: number[], budget: number, u: Float64Array | null): number[] {
  const covered = new Float64Array(n);
  const taken = new Uint8Array(n);
  for (const l of lSet) { taken[l] = 1; for (let j = 0; j < n; j++) covered[j] = Math.max(covered[j], K[l * n + j]); }
  const out: number[] = [];
  for (let s = 0; s < budget; s++) {
    let best = -Infinity, arg = -1;
    for (let i = 0; i < n; i++) {
      if (taken[i]) continue;
      let sc = 0;
      for (let j = 0; j < n; j++) { const g = K[i * n + j] - covered[j]; if (g > 0) sc += (u ? u[j] : 1) * g; }
      sc /= n;
      if (sc > best) { best = sc; arg = i; }
    }
    taken[arg] = 1;
    out.push(arg);
    for (let j = 0; j < n; j++) covered[j] = Math.max(covered[j], K[arg * n + j]);
  }
  return out;
}

// ---------- one active learning run ----------

export interface Round {
  labelled: number[]; // all picks so far, in order
  acc: number; // test accuracy of the classifier trained on them
  temp: number; // temperature used for this round's uncertainties (uherding)
  delta: number; // kernel width used for this round's picks (herding methods)
  model: Linear; // the classifier trained on `labelled`
}

export interface RunOpts {
  method: Method;
  rounds: number;
  step: number;
  seed: number;
  adaptive: boolean; // README's "-p true"
  tempScale: boolean; // README's "-s true"
  baseDelta: number; // run_budget.sh default 1.0
}

export function* runActiveLearning(pool: Pool, test: TestSet, o: RunOpts, gram?: Float32Array): Generator<Round> {
  const rand = mulberry32(o.seed);
  const order = permutation(pool.n, rand);
  const herding = o.method === 'maxherding' || o.method === 'uherding';
  const G = herding ? gram ?? gramMatrix(pool) : null;
  let K: Float32Array | null = null, Kdelta = NaN;
  let lSet: number[] = [];
  let model: Linear | null = null; // trained on lSet; also the next round's uncertainty model
  for (let r = 0; r < o.rounds; r++) {
    let picks: number[] = [];
    let temp = 1, delta = o.baseDelta;
    const taken = new Set(lSet);
    const randomPicks = () => order.filter((i) => !taken.has(i)).slice(0, o.step);
    if (o.method === 'random') {
      picks = randomPicks();
    } else if (o.method === 'margin') {
      if (!model) picks = randomPicks();
      else {
        const u = marginUncertainty(model, pool.feats, pool.n, 1);
        picks = Array.from({ length: pool.n }, (_, i) => i)
          .filter((i) => !taken.has(i))
          .sort((a, b) => u[b] - u[a])
          .slice(0, o.step);
      }
    } else {
      if (o.adaptive && lSet.length > 1) delta = adaptiveDelta(pool, lSet);
      if (delta !== Kdelta) { K = rbfKernel(G!, pool.n, delta, K ?? undefined); Kdelta = delta; }
      let u: Float64Array | null = null;
      if (o.method === 'uherding' && model) {
        temp = o.tempScale ? findTemperature(pool.feats, pool.d, lSet, pool.labels) : 1;
        u = marginUncertainty(model, pool.feats, pool.n, temp);
        for (const l of lSet) u[l] = 0;
      }
      picks = herdingSelect(K!, pool.n, lSet, o.step, u);
    }
    lSet = lSet.concat(picks);
    model = trainLinear(pool.feats, pool.d, lSet, pool.labels);
    yield { labelled: lSet.slice(), acc: accuracy(model, test), temp, delta, model };
  }
}

// The settings each method runs with on the page and in scripts/experiment.ts.
// UHerding: the README's command (`-a uherding_margin -s true -p true`): temperature
// scaling and adaptive radius. MaxHerding and the kernel's first round: run_budget.sh's
// default delta of 1.0.
export function methodOpts(method: Method, seed: number, rounds: number, step: number): RunOpts {
  const uh = method === 'uherding';
  return { method, seed, rounds, step, adaptive: uh, tempScale: uh, baseDelta: 1 };
}
