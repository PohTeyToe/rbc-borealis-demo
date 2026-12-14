import { useEffect, useMemo, useState } from 'react';
import type { Method } from './lib/al.ts';
import { BUDGETS, METHODS, ROUNDS, SEEDED, SEEDS, misreads, modelAt, roundsDone, useReads, useRun } from './useRun.ts';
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

// The cheque stack: the first 996 test digits in order, six to a cheque (166 cheques).
const CHEQUES = 166;
const chequeDigits = (n: number) => Array.from({ length: 6 }, (_, k) => ((n - 1) % CHEQUES) * 6 + k);
function chequesRight(reads: Uint8Array | null, labels: Uint8Array): number | null {
  if (!reads) return null;
  let ok = 0;
  for (let c = 0; c < CHEQUES; c++) {
    let all = true;
    for (let k = 0; k < 6; k++) if (reads[c * 6 + k] !== labels[c * 6 + k]) { all = false; break; }
    if (all) ok++;
  }
  return ok;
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
  const ids = useMemo(() => chequeDigits(chequeNo), [chequeNo]);

  const uh100 = misreads(results, 'uherding', HEADLINE_ROUND), rnd100 = misreads(results, 'random', HEADLINE_ROUND);
  const diff = uh100 !== null && rnd100 !== null ? rnd100 - uh100 : null;
  const sp100 = misreads(results, 'maxherding', HEADLINE_ROUND);
  const rival = sp100 !== null && uh100 !== null ? sp100 - uh100 : null;
  const progress = Object.values(results).reduce((s, x) => s + x.length, 0);

  const pickMethod = (m: Method) => setMethod(m);
  const wallCols = typeof matchMedia !== 'undefined' && matchMedia('(max-width: 520px)').matches ? 20 : 40;
  // what the chart shows, worked out from the run rather than written in advance
  const raceNote = useMemo(() => {
    const ties: number[] = [];
    let marginPassesRandom: number | null = null, marginCatches = false;
    BUDGETS.forEach((b, i) => {
      const uh = misreads(results, 'uherding', i), sp = misreads(results, 'maxherding', i);
      const mg = misreads(results, 'margin', i), rn = misreads(results, 'random', i);
      if (i > 0 && uh !== null && sp !== null && sp <= uh) ties.push(b); // at 10 they make the same picks
      if (mg !== null && rn !== null && mg < rn && marginPassesRandom === null) marginPassesRandom = b;
      if (mg !== null && uh !== null && sp !== null && mg <= Math.min(uh, sp)) marginCatches = true;
    });
    if (!done) return `Bands: the spread of the ${SEEDS} draws. Still running…`;
    const tieText = ties.length ? `Spread out matches or beats Uncertainty Herding at ${ties.join(' and ')} labels (both start from the same 10 picks).` : 'Uncertainty Herding leads Spread out at every count.';
    const mgText = marginCatches
      ? 'Most unsure first catches the herding methods within 200 labels.'
      : `Most unsure first trails Random${marginPassesRandom ? ` until ${marginPassesRandom} labels` : ''} and never catches the herding methods here. The paper's point: unsure-first picking can lose to random when labels are few, spread-out picking falls behind as labels grow, and Uncertainty Herding holds up at both. This pile of 2,000 shows the first part.`;
    return `${tieText} ${mgText} Bands: the spread of the ${SEEDS} draws.`;
  }, [results, done]);
  const pickBudget = (b: number) => { setFollow(false); setBudget(b); };
  const testIds = useMemo(() => (data ? Array.from({ length: data.testLabels.length }, (_, i) => i) : []), [data]);
  const tint = useMemo(() => (readsA && data ? (i: number) => (readsA[i] !== data.testLabels[i] ? '#ff9c90' : null) : undefined), [readsA, data]);
  const wrongA = misreads(results, method, r), wrongB = misreads(results, other, r);
  const avgNote = (m: Method) => (SEEDED.includes(m) ? `average of ${SEEDS} draws` : undefined);
  // the wall shows one reader, so it counts that reader's own misreads
  const wallWrong = readsA && data ? readsA.reduce((s, y, i) => s + (y !== data.testLabels[i] ? 1 : 0), 0) : null;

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
            <p className="sub">on 1,000 new handwritten digits, compared with labelling at random</p>
            <p className="caveat">MNIST digits and a small linear reader, run in your browser. This setup's counts, not the paper's. <a href="#hood">How it works</a></p>
            {rival !== null && <p className="caveat">Closest rival at 100 labels, Spread out: {rival} more misreads than Uncertainty Herding.</p>}
          </div>

          <div className="controls">
              <label className="slider">
                <span>Digits a person labels <b>{budget}</b></span>
                {!(budget === 100 && method === 'uherding') && <span className="live">{wrongA !== null && wrongB !== null ? `At ${budget}: ${NAMES[method]} misreads ${Math.abs(wrongB - wrongA)} ${wrongA <= wrongB ? 'fewer' : 'more'} than ${NAMES[other]}` : 'computing…'}</span>}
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

          {data ? (
            <Cheque
              pixels={data.testPixels} labels={data.testLabels} ids={ids} scanKey={`${method}-${budget}-${chequeNo}`}
              onNext={() => setChequeNo((n) => n + 1)} number={((chequeNo - 1) % CHEQUES) + 1} total={CHEQUES}
              rows={[
                { name: NAMES[method], color: COLORS[method], reads: readsA, wrong: wrongA, note: avgNote(method), right: chequesRight(readsA, data.testLabels), firstDraw: SEEDED.includes(method) },
                { name: NAMES[other], color: COLORS[other], reads: readsB, wrong: wrongB, note: avgNote(other), right: chequesRight(readsB, data.testLabels), firstDraw: SEEDED.includes(other) },
              ]}
            />
          ) : <div className="cheque-wrap skeleton" />}
        </section>

        <section>
          <h2>The race to read well</h2>
          <p className="lede">Each line is one way of choosing what a person labels. Lower is better. Drag across the chart to change the count.</p>
          <Race results={results} budget={budget} method={method} onPick={pickMethod} onBudget={pickBudget} />
          <p className="small">{raceNote}</p>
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
            <p className="lede">All 1,000 new digits, read by {NAMES[method]}'s reader after {budget} labels: <b>{wallWrong ?? '…'}</b> misread.{SEEDED.includes(method) && <small> This is the first of the {SEEDS} draws.</small>}</p>
            <div className="wall"><DigitWall pixels={data.testPixels} ids={testIds} cols={wallCols} cell={28} tint={tint} label={`The 1,000 test digits with ${wallWrong ?? 'some'} misreads marked red`} /></div>
          </section>
        )}

        {data && (
          <section>
            <h2>Write your own</h2>
            <p className="lede">Draw a digit. Two readers that saw the same number of labels take a guess. Clean digits are easy; try a sloppy 4 or a 7 with a bar.</p>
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

        <section id="hood">
          <h2>Under the hood</h2>
          <UnderHood results={results} ms={done} />
        </section>
      </main>

      <footer>
        <p>Built by <a href="https://github.com/PohTeyToe">Abdallah Safi</a> on RBC Borealis's open-source code. RBC Borealis didn't ask for this and isn't involved. <a href="https://github.com/PohTeyToe/rbc-borealis-demo">Source</a></p>
      </footer>
    </div>
  );
}
