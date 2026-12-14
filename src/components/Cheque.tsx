import { Digit } from './Digit.tsx';

export interface ReaderRow {
  name: string;
  color: string;
  reads: Uint8Array | null; // the reader's call for every test digit
  wrong: number | null; // misread out of 1,000
  note?: string;
  right?: number | null; // cheques in the stack read fully right
  firstDraw?: boolean; // the reader shown is the first of several draws
}

const d = new Date();
const today = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

// The six digit slots read as d,ddd.dd
function amount<T>(chars: T[]): (T | string)[] {
  const [a, b, c, d, e, f] = chars;
  return [a, ',', b, c, d, '.', e, f];
}

export function Cheque({ pixels, labels, ids, rows, scanKey, onNext, number, total }: {
  pixels: Uint8Array; labels: Uint8Array; ids: number[]; rows: ReaderRow[]; scanKey: string; onNext: () => void; number: number; total: number;
}) {
  const truth = ids.map((i) => labels[i]);
  return (
    <div className="cheque-wrap">
      <div className="cheque" key={number} aria-label={`A sample cheque for $${amount(truth).join('')}, written by hand`}>
        <div className="cheque-top">
          <span className="cheque-bank">Sample cheque</span>
          <span className="cheque-date">Date <b>{today}</b></span>
        </div>
        <div className="cheque-mid">
          <div className="cheque-pay">
            <small>Pay to the order of</small>
            <span className="cheque-payee">Pat Example</span>
          </div>
          <div className="amount-box" key={scanKey}>
            <span className="dollar">$</span>
            {amount(ids).map((id, k) =>
              typeof id === 'string'
                ? <span key={k} className="sep">{id}</span>
                : <Digit key={k} pixels={pixels} idx={id} className="hand" />,
            )}
            <span className="scan" aria-hidden />
          </div>
        </div>
        <div className="cheque-bottom">
          <span className="micr">000127 · 01027 · 48</span>
          <svg className="sig" viewBox="0 0 120 30" aria-hidden>
            <path d="M4 22c8-14 14-16 16-8s-4 12 2 6 10-14 14-8-2 10 6 6 8-10 14-6 4 8 10 4 10-6 16-4 6 4 12 2" />
          </svg>
        </div>
      </div>
      <ul className="readers">
        {rows.map((r) => {
          const read = r.reads ? ids.map((i) => r.reads![i]) : null;
          const allRight = read?.every((d, k) => d === truth[k]);
          return (
            <li key={r.name}>
              <span className="dot" style={{ background: r.color }} />
              <span className="who">{r.name}</span>
              <span className="read" aria-label={read ? `reads ${amount(read).join('')}` : 'learning'}>
                {read
                  ? amount(read.map((d, k) => ({ d, ok: d === truth[k] }))).map((x, k) =>
                    typeof x === 'string' ? <span key={k}>{x}</span> : <span key={k} className={x.ok ? 'ok' : 'bad'}>{x.d}</span>)
                  : <span className="muted">learning…</span>}
                {read && <span className={allRight ? 'tick' : 'cross'} aria-hidden>{allRight ? '✓' : '✗'}</span>}
              </span>
              <span className="count">{r.wrong ?? '…'} <small>misread per 1,000</small>{r.note && <small className="note">{r.note}</small>}</span>
              {r.right != null && <span className="tally"><b>{r.right}</b>/{total} cheques right{r.firstDraw ? ' (first draw)' : ''}</span>}
            </li>
          );
        })}
      </ul>
      <button className="link-btn" onClick={onNext}>Next cheque →</button>
      <span className="cheque-count">cheque {number} of {total}</span>
    </div>
  );
}
