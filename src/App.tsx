import { useEffect, useMemo, useState } from 'react';
import type { Method } from './lib/al.ts';
import { mulberry32 } from './lib/al.ts';
import { BUDGETS, METHODS, ROUNDS, SEEDS, misreads, modelAt, roundsDone, useReads, useRun } from './useRun.ts';
import { COLORS, NAMES } from './names.ts';
import { Cheque } from './components/Cheque.tsx';
import { Race } from './components/Race.tsx';
import { Picks } from './components/Picks.tsx';
import { DrawPad } from './components/DrawPad.tsx';
import { BeatIt } from './components/BeatIt.tsx';
import { UnderHood } from './components/UnderHood.tsx';
import { DigitWall } from './components/Digit.tsx';

const HEADLINE_ROUND = 9; // 100 labels
const reduced = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
const TOTAL = ROUNDS * (2 + 2 * SEEDS);

function chequeDigits(labels: Uint8Array, n: number): number[] {
  const rand = mulberry32(1000 + n);
  const byDigit: number[][] = Array.from({ length: 10 }, () => []);
  labels.forEach((y, i) => byDigit[y].push(i));
  return Array.from({ length: 6 }, (_, k) => {
    const d = k === 0 ? 1 + Math.floor(rand() * 9) : Math.floor(rand() * 10);
    const list = byDigit[d];
    return list[Math.floor(rand() * list.length)];
  });
}

export default function App() {
  const { data, results, done, error } = useRun();
  const [method, setMethod] = useState<Method>('uherding');
  const [budget, setBudget] = useState(reduced ? 100 : 10);
  const [follow, setFollow] = useState(true);
  const [paused, setPaused] = useState(reduced);
  const [chequeNo, setChequeNo] = useState(1);

  const other: Method = method === 'random' ? 'uherding' : 'random';
  const ready = Math.min(roundsDone(results, method), roundsDone(results, other));

  // on load the label count climbs with the run, up to 100, unless paused or touched
  useEffect(() => {
    if (!follow || paused) return;
    const target = Math.min(100, ready * 10);
    if (target > budget) {
      const t = setTimeout(() => setBudget((b) => Math.min(target, b + 10)), 420);
      return () => clearTimeout(t);
    }
  }, [follow, paused, ready, budget]);

  // a new cheque every few seconds, so no single cheque stands for the result
  useEffect(() => {
    if (paused || !data) return;
    const t = setInterval(() => setChequeNo((n) => n + 1), 4200);
    return () => clearInterval(t);
  }, [paused, data]);

  const r = budget / 10 - 1;
  const modelA = modelAt(results, method, r), modelB = modelAt(results, other, r);
  const readsA = useReads(data, modelA), readsB = useReads(data, modelB);
  const ids = useMemo(() => (data ? chequeDigits(data.testLabels, chequeNo) : []), [data, chequeNo]);

  const uh100 = misreads(results, 'uherding', HEADLINE_ROUND), rnd100 = misreads(results, 'random', HEADLINE_ROUND);
  const diff = uh100 !== null && rnd100 !== null ? rnd100 - uh100 : null;
  const progress = Object.values(results).reduce((s, x) => s + x.length, 0);

  const pickMethod = (m: Method) => setMethod(m);
  const pickBudget = (b: number) => { setFollow(false); setBudget(b); };
  const testIds = useMemo(() => (data ? Array.from({ length: data.testLabels.length }, (_, i) => i) : []), [data]);
  const tint = useMemo(() => (readsA && data ? (i: number) => (readsA[i] !== data.testLabels[i] ? '#ffd9d4' : null) : undefined), [readsA, data]);
  const wrongA = misreads(results, method, r), wrongB = misreads(results, other, r);

  return (
    <div className={paused ? 'page paused' : 'page'}>
      <header className="bar">
        <span className="brand"><span className="logo" aria-hidden>✎</span> Label Desk</span>
        <span className="run" aria-live="polite">
          {error ? `Couldn't run: ${error}` : done ? <>Ran<span className="long"> in your browser</span> in {(done / 1000).toFixed(1)} s</> : data ? <>Running<span className="long"> in your browser</span> · {Math.round((progress / TOTAL) * 100)}%</> : 'Loading digits…'}
        </span>
        <button className="pause" onClick={() => setPaused((p) => !p)} aria-pressed={paused}>{paused ? '▶ Play' : '❚❚ Pause'}</button>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow">RBC Borealis · Uncertainty Herding, <a href="https://arxiv.org/abs/2412.20644">ICLR 2025</a></p>
            <h1>
              With 100 labels, Uncertainty Herding misreads{' '}
              <span className="num">{diff === null ? '…' : Math.abs(diff)}</span> {diff !== null && diff < 0 ? 'more' : 'fewer'} digits
            </h1>
            <p className="sub">out of 1,000 new handwritten digits, than labelling at random</p>

            <div className="controls">
              <label className="slider">
                <span>Digits a person labels <b>{budget}</b></span>
                <input type="range" min={10} max={200} step={10} value={budget} onChange={(e) => pickBudget(+e.target.value)} />
              </label>
              <div className="chips" role="radiogroup" aria-label="How to pick which digits get labelled">
                {METHODS.map((m) => (
                  <button key={m} role="radio" aria-checked={m === method} className={m === method ? 'chip on' : 'chip'}
                    style={{ ['--c' as string]: COLORS[m] }} onClick={() => pickMethod(m)}>
                    <span className="dot" />{NAMES[m]}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {data ? (
            <Cheque
              pixels={data.testPixels} labels={data.testLabels} ids={ids} scanKey={`${method}-${budget}-${chequeNo}`}
              onNext={() => setChequeNo((n) => n + 1)} number={chequeNo}
              rows={[
                { name: NAMES[method], color: COLORS[method], reads: readsA, wrong: wrongA },
                { name: NAMES[other], color: COLORS[other], reads: readsB, wrong: wrongB },
              ]}
            />
          ) : <div className="cheque-wrap skeleton" />}
        </section>

        <section>
          <h2>The race to read well</h2>
          <p className="lede">Each line is one way of choosing what a person labels. Lower is better. Drag across the chart to change the count.</p>
          <Race results={results} budget={budget} method={method} onPick={pickMethod} onBudget={pickBudget} />
          <p className="small">Most unsure first and Random are averaged over {SEEDS} draws each. The other two have no randomness.</p>
        </section>

        {data && (
          <section>
            <h2>Which {budget} digits got a label</h2>
            <p className="lede">In the order each picker asked for them. Hover or tap a digit to see what it is.</p>
            <Picks results={results} method={method} budget={budget} pixels={data.poolPixels} labels={data.poolLabels} />
          </section>
        )}

        {data && (
          <section>
            <h2>Every misread, in red</h2>
            <p className="lede">All 1,000 new digits, read by {NAMES[method]}'s reader after {budget} labels: <b>{wrongA ?? '…'}</b> misread.</p>
            <div className="wall"><DigitWall pixels={data.testPixels} ids={testIds} cols={40} cell={28} tint={tint} label={`The 1,000 test digits with ${wrongA ?? 'some'} misreads marked red`} /></div>
          </section>
        )}

        {data && (
          <section>
            <h2>Write your own</h2>
            <p className="lede">Draw a digit. Two readers that saw the same number of labels take a guess.</p>
            <DrawPad basis={data.basis} budget={budget} readers={[{ m: method, model: modelA }, { m: other, model: modelB }]} />
          </section>
        )}

        {data && (
          <section>
            <h2>Can you pick a better 10?</h2>
            <p className="lede">Choose 10 digits you'd want labelled first. The reader learns from yours and reads the 1,000 new ones.</p>
            <BeatIt data={data} results={results} />
          </section>
        )}

        <section>
          <h2>Under the hood</h2>
          <UnderHood results={results} ms={done} />
        </section>
      </main>

      <footer>
        <p>Built by <a href="https://github.com/PohTeyToe">Abdallah Safi</a> on RBC Borealis's open-source code. RBC Borealis didn't ask for this and isn't involved. <a href="https://github.com/PohTeyToe/rbc-borealis-demo">Source</a></p>
        <p className="small muted">Budgets {BUDGETS[0]} to {BUDGETS[BUDGETS.length - 1]} in steps of 10.</p>
      </footer>
    </div>
  );
}
