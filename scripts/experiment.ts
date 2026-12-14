// Runs the four selection methods on the shipped data and prints test accuracy per budget.
// Random and Margin depend on the seed (Margin's first round is random), so they average
// over seeds; MaxHerding and UHerding have no randomness and run once.
// Usage: node scripts/experiment.ts [seeds=3, as on the page] [rounds=20] [step=10]
import { runActiveLearning, methodOpts, type Method } from '../src/lib/al.ts';
import { loadData } from './load.ts';
import { SEEDS } from '../src/lib/config.ts';

const data = loadData();

const [seeds = SEEDS, rounds = 20, step = 10] = process.argv.slice(2).map(Number);
const methods: Method[] = ['random', 'margin', 'maxherding', 'uherding'];
const res: Record<string, number[][]> = {};
for (const m of methods) {
  res[m] = [];
  const runs = m === 'random' || m === 'margin' ? seeds : 1;
  for (let s = 0; s < runs; s++) {
    const t0 = Date.now();
    const accs: number[] = [];
    for (const r of runActiveLearning(data.pool, data.test, methodOpts(m, s + 1, rounds, step))) accs.push(r.acc);
    res[m].push(accs);
    process.stderr.write(`${m} seed ${s + 1} ${Date.now() - t0}ms\n`);
  }
}
console.log('budget\t' + methods.join('\t'));
for (let r = 0; r < rounds; r++) {
  console.log(`${(r + 1) * step}\t` + methods.map((m) => (res[m].reduce((a, x) => a + x[r], 0) / res[m].length * 100).toFixed(1)).join('\t'));
}
