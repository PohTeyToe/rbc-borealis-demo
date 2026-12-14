import type { Method } from '../lib/al.ts';
import { BUDGETS, METHODS, misreads, type Results } from '../useRun.ts';
import { COLORS, NAMES } from '../names.ts';

const W = 640, H = 300, L = 46, R = 16, T = 16, B = 40;

export function Race({ results, budget, method, onPick, onBudget }: {
  results: Results; budget: number; method: Method; onPick: (m: Method) => void; onBudget: (b: number) => void;
}) {
  const series = METHODS.map((m) => ({ m, ys: BUDGETS.map((_, r) => misreads(results, m, r)) }));
  const all = series.flatMap((s) => s.ys.filter((y): y is number => y !== null));
  const yMax = Math.max(700, Math.ceil(Math.max(...all, 0) / 100) * 100);
  const yMin = 100;
  const x = (b: number) => L + ((b - BUDGETS[0]) / (BUDGETS[BUDGETS.length - 1] - BUDGETS[0])) * (W - L - R);
  const y = (v: number) => T + ((yMax - v) / (yMax - yMin)) * (H - T - B);
  const ticks = [];
  for (let v = yMin; v <= yMax; v += 100) ticks.push(v);
  const r = budget / 10 - 1;

  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const b = Math.round(((px - L) / (W - L - R)) * 19) * 10 + 10;
    onBudget(Math.min(200, Math.max(10, b)));
  };

  return (
    <div className="race">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Misread digits per 1,000 for each way of picking, from 10 to 200 labels"
        onPointerDown={pick} onPointerMove={(e) => e.buttons && pick(e)}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" />
            <text x={L - 8} y={y(v) + 4} className="tick" textAnchor="end">{v}</text>
          </g>
        ))}
        {[10, 50, 100, 150, 200].map((b) => <text key={b} x={x(b)} y={H - 18} className="tick" textAnchor="middle">{b}</text>)}
        <text x={(L + W - R) / 2} y={H - 2} className="axis" textAnchor="middle">digits a person labelled</text>
        <line x1={x(budget)} x2={x(budget)} y1={T} y2={H - B} className="marker" />
        {series.map(({ m, ys }) => {
          const pts = ys.map((v, i) => (v === null ? null : `${x(BUDGETS[i])},${y(v)}`)).filter(Boolean);
          const on = m === method;
          return (
            <g key={m} className={on ? 'line on' : 'line'} onClick={() => onPick(m)}>
              <polyline points={pts.join(' ')} stroke={COLORS[m]} />
              {ys[r] !== null && ys[r] !== undefined && <circle cx={x(budget)} cy={y(ys[r]!)} r={on ? 6 : 4} fill={COLORS[m]} />}
            </g>
          );
        })}
      </svg>
      <ul className="legend">
        {series.map(({ m, ys }) => (
          <li key={m}>
            <button className={m === method ? 'chip on' : 'chip'} onClick={() => onPick(m)} style={{ ['--c' as string]: COLORS[m] }}>
              <span className="dot" />{NAMES[m]} <b>{ys[r] ?? '…'}</b>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
