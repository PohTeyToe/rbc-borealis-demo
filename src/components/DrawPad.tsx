import { useEffect, useRef, useState } from 'react';
import { predict, type Linear, type Method } from '../lib/al.ts';
import { project, type Basis } from '../lib/data.ts';
import { COLORS, NAMES } from '../names.ts';

const SIZE = 224;

// MNIST-style: fit the stroke's box into 20x20, then centre its mass in 28x28.
function toMnist(src: HTMLCanvasElement): Float32Array | null {
  const ctx = src.getContext('2d')!;
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    if (data[(y * SIZE + x) * 4 + 3] > 20) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, s = 20 / Math.max(w, h);
  const c20 = document.createElement('canvas');
  c20.width = c20.height = 28;
  const c = c20.getContext('2d')!;
  c.imageSmoothingQuality = 'high';
  const dw = w * s, dh = h * s;
  c.drawImage(src, x0, y0, w, h, (28 - dw) / 2, (28 - dh) / 2, dw, dh);
  const a = c.getImageData(0, 0, 28, 28).data;
  let m = 0, mx = 0, my = 0;
  for (let k = 0; k < 784; k++) { const v = a[k * 4 + 3]; m += v; mx += v * (k % 28); my += v * Math.floor(k / 28); }
  const sx = Math.round(14 - mx / m), sy = Math.round(14 - my / m);
  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const fx = x - sx, fy = y - sy;
    if (fx >= 0 && fx < 28 && fy >= 0 && fy < 28) out[y * 28 + x] = a[(fy * 28 + fx) * 4 + 3];
  }
  return out;
}

export function DrawPad({ basis, readers, budget }: { basis: Basis; readers: { m: Method; model: Linear | null }[]; budget: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const last = useRef<[number, number] | null>(null);
  const [feat, setFeat] = useState<Float32Array | null>(null);
  const [hint, setHint] = useState(true);

  useEffect(() => {
    const c = ref.current!;
    const ctx = c.getContext('2d')!;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 18;
    ctx.strokeStyle = '#10244a';
  }, []);

  const pos = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const b = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - b.left) / b.width) * SIZE, ((e.clientY - b.top) / b.height) * SIZE];
  };
  const line = (p: [number, number]) => {
    const ctx = ref.current!.getContext('2d')!;
    const q = last.current ?? p;
    ctx.beginPath();
    ctx.moveTo(q[0], q[1]);
    ctx.lineTo(p[0] + 0.01, p[1]);
    ctx.stroke();
    last.current = p;
  };
  const finish = () => {
    if (!drawing.current) return;
    drawing.current = false;
    last.current = null;
    const px = toMnist(ref.current!);
    setFeat(px ? project(basis, px, 1) : null);
  };
  const clear = () => {
    ref.current!.getContext('2d')!.clearRect(0, 0, SIZE, SIZE);
    setFeat(null);
  };

  return (
    <div className="draw">
      <div className="pad">
        <canvas ref={ref} width={SIZE} height={SIZE} aria-label="Drawing pad: write one digit"
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); drawing.current = true; setHint(false); line(pos(e)); }}
          onPointerMove={(e) => drawing.current && line(pos(e))}
          onPointerUp={finish} onPointerCancel={finish} />
        {hint && <span className="pad-hint">write a digit here</span>}
        <button className="link-btn" onClick={clear}>Clear</button>
      </div>
      <div className="guesses">
        {readers.map(({ m, model }) => {
          const p = feat && model ? predict(model, feat, 0) : null;
          return (
            <div key={m} className="guess" style={{ ['--c' as string]: COLORS[m] }}>
              <div className="guess-head"><span className="dot" />{NAMES[m]}'s reader <small>after {budget} labels</small></div>
              <div className="guess-big">{p ? p.label : '?'}</div>
              <div className="guess-bars">
                {Array.from({ length: 10 }, (_, d) => (
                  <div key={d} className={p && p.label === d ? 'gb top' : 'gb'}>
                    <span style={{ height: `${p ? p.probs[d] * 100 : 0}%` }} />
                    <i>{d}</i>
                  </div>
                ))}
              </div>
              <small>{p ? (p.probs[p.label] >= 0.995 ? 'over 99% sure' : `${Math.round(p.probs[p.label] * 100)}% sure`) : 'waiting for your digit'}</small>
            </div>
          );
        })}
      </div>
    </div>
  );
}
