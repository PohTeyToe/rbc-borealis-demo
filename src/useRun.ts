import { useEffect, useMemo, useRef, useState } from 'react';
import { predict, type Linear, type Method, type Round } from './lib/al.ts';
import { basisFrom, project, type Basis } from './lib/data.ts';
import type { FromWorker } from './worker.ts';
import { ROUNDS, SEEDS, STEP } from './lib/config.ts';

export { ROUNDS, SEEDS, STEP };
export const BUDGETS = Array.from({ length: ROUNDS }, (_, i) => (i + 1) * STEP);
export const METHODS: Method[] = ['uherding', 'random', 'margin', 'maxherding'];
export const SEEDED: Method[] = ['random', 'margin'];

export interface Data {
  poolPixels: Uint8Array;
  poolLabels: Uint8Array;
  testPixels: Uint8Array;
  testLabels: Uint8Array;
  poolFeats: Float32Array;
  testFeats: Float32Array;
  basis: Basis;
  dims: number;
}

export type Results = Record<string, Round[]>; // key `${method}:${seed}`

export const key = (m: Method, seed = 1) => `${m}:${seed}`;

export function useRun() {
  const [data, setData] = useState<Data | null>(null);
  const [results, setResults] = useState<Results>({});
  const [done, setDone] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pending = useRef<Results>({});
  const raf = useRef(0);

  useEffect(() => {
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.type === 'data') {
        const basis = basisFrom(m.pca, m.dims);
        setData({
          poolPixels: m.poolPixels, poolLabels: m.poolLabels, testPixels: m.testPixels, testLabels: m.testLabels,
          poolFeats: project(basis, m.poolPixels, m.poolLabels.length),
          testFeats: project(basis, m.testPixels, m.testLabels.length),
          basis, dims: m.dims,
        });
      } else if (m.type === 'round') {
        const k = key(m.method, m.seed);
        const cur = pending.current;
        pending.current = { ...cur, [k]: [...(cur[k] ?? []), m.result] };
        cancelAnimationFrame(raf.current);
        raf.current = requestAnimationFrame(() => setResults(pending.current));
      } else if (m.type === 'done') setDone(m.ms);
      else setError(m.message);
    };
    w.onerror = (e) => setError(e.message || 'the worker failed');
    return () => { w.terminate(); cancelAnimationFrame(raf.current); };
  }, []);

  return { data, results, done, error };
}

// how many rounds every seed of a method has finished
export function roundsDone(results: Results, m: Method): number {
  const seeds = SEEDED.includes(m) ? SEEDS : 1;
  let r = Infinity;
  for (let s = 1; s <= seeds; s++) r = Math.min(r, results[key(m, s)]?.length ?? 0);
  return r;
}

// misread digits out of the 1,000 test digits; seeded pickers average their draws
export function misreads(results: Results, m: Method, round: number): number | null {
  if (roundsDone(results, m) <= round) return null;
  const seeds = SEEDED.includes(m) ? SEEDS : 1;
  let s = 0;
  for (let i = 1; i <= seeds; i++) s += (1 - results[key(m, i)][round].acc) * 1000;
  return Math.round(s / seeds);
}

export function modelAt(results: Results, m: Method, round: number): Linear | null {
  return results[key(m, 1)]?.[round]?.model ?? null;
}

export function useReads(data: Data | null, model: Linear | null): Uint8Array | null {
  return useMemo(() => {
    if (!data || !model) return null;
    const n = data.testLabels.length;
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = predict(model, data.testFeats, i).label;
    return out;
  }, [data, model]);
}
