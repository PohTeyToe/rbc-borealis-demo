import type { Method } from '../lib/al.ts';
import { key, type Results } from '../useRun.ts';
import { COLORS, NAMES, SAY } from '../names.ts';
import { Digit } from './Digit.tsx';

const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];

function Panel({ m, ids, pixels, labels, budget }: { m: Method; ids: number[] | null; pixels: Uint8Array; labels: Uint8Array; budget: number }) {
  const counts = new Array(10).fill(0);
  ids?.forEach((i) => counts[labels[i]]++);
  const max = Math.max(1, ...counts);
  const most = counts.indexOf(Math.max(...counts)), least = counts.indexOf(Math.min(...counts));
  return (
    <figure className="pick-panel" style={{ ['--c' as string]: COLORS[m] }}>
      <figcaption><span className="dot" />{NAMES[m]} <small>{SAY[m]}</small></figcaption>
      <div className="pick-grid" key={`${m}-${budget}`}>
        {ids
          ? ids.map((id, k) => (
            <span className="pick" key={id} style={{ ['--k' as string]: k }} title={`label ${k + 1}: a ${labels[id]}`}>
              <Digit pixels={pixels} idx={id} />
            </span>
          ))
          : <span className="muted">picking…</span>}
      </div>
      <div className="hist" aria-label={`How many of each digit it labelled: ${counts.map((c, d) => `${d}: ${c}`).join(', ')}`}>
        {counts.map((c, d) => (
          <div key={d} className="bar">
            <span style={{ height: `${(c / max) * 100}%` }} />
            <b>{c}</b>
            <i>{d}</i>
          </div>
        ))}
      </div>
      {ids && <p className="small">Most labels went to {WORDS[most]}s ({counts[most]}), fewest to {WORDS[least]}s ({counts[least]}).</p>}
    </figure>
  );
}

export function Picks({ results, method, budget, pixels, labels }: { results: Results; method: Method; budget: number; pixels: Uint8Array; labels: Uint8Array }) {
  const other: Method = method === 'random' ? 'uherding' : 'random';
  const ids = (m: Method) => results[key(m)]?.[budget / 10 - 1]?.labelled ?? null;
  return (
    <div className="picks">
      <Panel m={method} ids={ids(method)} pixels={pixels} labels={labels} budget={budget} />
      <Panel m={other} ids={ids(other)} pixels={pixels} labels={labels} budget={budget} />
    </div>
  );
}
