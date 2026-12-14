// Runs every picker in the background, round by round, and posts each result.
// Order inside a round: Uncertainty Herding and the random draws first (the headline pair).
import { gramMatrix, methodOpts, runActiveLearning, type Method, type Round } from './lib/al.ts';
import { build } from './lib/data.ts';
import { ROUNDS, SEEDS, STEP } from './lib/config.ts';

export type FromWorker =
  | { type: 'data'; poolPixels: Uint8Array; poolLabels: Uint8Array; testPixels: Uint8Array; testLabels: Uint8Array; pca: ArrayBuffer; dims: number }
  | { type: 'round'; method: Method; seed: number; round: number; result: Round; ms: number }
  | { type: 'done'; ms: number }
  | { type: 'error'; message: string };

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const raw = new Uint8Array(await res.arrayBuffer());
  // gzip magic bytes; a server that already unzipped it sends plain bytes
  if (raw[0] !== 0x1f || raw[1] !== 0x8b) return raw;
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

async function main() {
  const t0 = performance.now();
  const base = new URL('data/', self.location.origin + import.meta.env.BASE_URL).href;
  const meta = await (await fetch(base + 'meta.json')).json();
  const [poolPx, poolY, testPx, testY, pcaBytes] = await Promise.all(
    ['pool.u8', 'pool-labels.u8', 'test.u8', 'test-labels.u8', 'pca.f32'].map((f) => fetchBytes(base + f + '.gz')),
  );
  const pca = pcaBytes.buffer.slice(pcaBytes.byteOffset, pcaBytes.byteOffset + pcaBytes.byteLength) as ArrayBuffer;
  const data = build(poolPx, poolY, testPx, testY, pca, meta.dims);
  post({ type: 'data', poolPixels: poolPx.slice(), poolLabels: poolY.slice(), testPixels: testPx.slice(), testLabels: testY.slice(), pca: pca.slice(0), dims: meta.dims });

  const G = gramMatrix(data.pool);
  const runs: { method: Method; seed: number; it: Generator<Round> }[] = [];
  const add = (method: Method, seed: number) =>
    runs.push({ method, seed, it: runActiveLearning(data.pool, data.test, methodOpts(method, seed, ROUNDS, STEP), G) });
  add('uherding', 1);
  for (let s = 1; s <= SEEDS; s++) add('random', s);
  add('maxherding', 1);
  for (let s = 1; s <= SEEDS; s++) add('margin', s);

  // the headline pair (Uncertainty Herding and the random draws) reaches 100 labels first
  const next = [0, 0, 0, 0, 0, 0, 0, 0];
  const step = async (k: number) => {
    const run = runs[k];
    const t = performance.now();
    const { value } = run.it.next();
    post({ type: 'round', method: run.method, seed: run.seed, round: next[k]++, result: value as Round, ms: performance.now() - t });
    await new Promise((ok) => setTimeout(ok, 0)); // let messages flow
  };
  const headline = runs.map((r, k) => (r.method === 'uherding' || r.method === 'random' ? k : -1)).filter((k) => k >= 0);
  for (let r = 0; r < 10; r++) for (const k of headline) await step(k);
  for (let r = 0; r < ROUNDS; r++) for (let k = 0; k < runs.length; k++) if (next[k] === r) await step(k);
  post({ type: 'done', ms: performance.now() - t0 });
}

main().catch((e) => post({ type: 'error', message: String(e?.message ?? e) }));
