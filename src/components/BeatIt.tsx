import { useMemo, useState } from 'react';
import { accuracy, mulberry32, permutation, trainLinear } from '../lib/al.ts';
import { misreads, type Data, type Results } from '../useRun.ts';
import { COLORS } from '../names.ts';
import { Digit } from './Digit.tsx';

const SHELF = 40, PICK = 10;

export function BeatIt({ data, results }: { data: Data; results: Results }) {
  const [shelfNo, setShelfNo] = useState(1);
  const [chosen, setChosen] = useState<number[]>([]);
  const [yours, setYours] = useState<number | null>(null);
  const shelf = useMemo(() => permutation(data.poolLabels.length, mulberry32(500 + shelfNo)).slice(0, SHELF), [data, shelfNo]);
  const uh = misreads(results, 'uherding', 0), rnd = misreads(results, 'random', 0);

  const toggle = (id: number) => {
    if (yours !== null) return;
    setChosen((c) => (c.includes(id) ? c.filter((x) => x !== id) : c.length < PICK ? [...c, id] : c));
  };
  const teach = () => {
    const m = trainLinear(data.poolFeats, data.dims, chosen, data.poolLabels);
    setYours(Math.round((1 - accuracy(m, { n: data.testLabels.length, feats: data.testFeats, labels: data.testLabels })) * 1000));
  };
  const reset = (next: boolean) => { setChosen([]); setYours(null); if (next) setShelfNo((s) => s + 1); };

  const verdict = yours === null || uh === null ? null
    : yours < uh ? 'You beat Uncertainty Herding. Nice eye.'
      : yours === uh ? 'Dead even with Uncertainty Herding.'
        : rnd !== null && yours < rnd ? 'Better than random, behind Uncertainty Herding.'
          : rnd !== null && yours > rnd ? 'Behind both this time. Try another shelf.' : 'Uncertainty Herding wins this one. Try another shelf.';

  return (
    <div className="beat">
      <div className="shelf">
        {shelf.map((id) => {
          const on = chosen.includes(id);
          return (
            <button key={id} className={on ? 'cell on' : 'cell'} onClick={() => toggle(id)} aria-pressed={on}
              aria-label={yours !== null ? `a ${data.poolLabels[id]}` : 'a handwritten digit'}>
              <Digit pixels={data.poolPixels} idx={id} />
              {yours !== null && on && <i>{data.poolLabels[id]}</i>}
            </button>
          );
        })}
      </div>
      <div className="beat-side">
        <p className="big-count"><b>{chosen.length}</b> of {PICK} picked</p>
        {yours === null ? (
          <button className="cta" disabled={chosen.length < PICK} onClick={teach}>Teach the reader with my {PICK}</button>
        ) : (
          <>
            <ul className="score">
              <li style={{ ['--c' as string]: '#d9a400' }}><span className="dot" />Your {PICK}<b>{yours}</b></li>
              <li style={{ ['--c' as string]: COLORS.uherding }}><span className="dot" />Uncertainty Herding's {PICK}<b>{uh ?? '…'}</b></li>
              <li style={{ ['--c' as string]: COLORS.random }}><span className="dot" />Random {PICK}<b>{rnd ?? '…'}</b></li>
            </ul>
            <p className="small">misread per 1,000 new digits</p>
            <p className="verdict">{verdict}</p>
            <button className="link-btn" onClick={() => reset(false)}>Pick again</button>{' '}
            <button className="link-btn" onClick={() => reset(true)}>New shelf</button>
          </>
        )}
        <p className="small muted">You pick from these {SHELF}. The pickers chose from all 2,000. With no labels yet, Uncertainty Herding has no doubts to weigh, so its first {PICK} are Spread out's.</p>
      </div>
    </div>
  );
}
