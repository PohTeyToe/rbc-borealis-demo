import { useEffect, useRef } from 'react';

export const INK: [number, number, number] = [16, 36, 74];

// Writes one 28x28 digit as ink (pixel value becomes alpha) into an ImageData.
export function digitImage(pixels: Uint8Array, idx: number, ink = INK): ImageData {
  const img = new ImageData(28, 28);
  const o = idx * 784;
  for (let k = 0; k < 784; k++) {
    img.data[k * 4] = ink[0];
    img.data[k * 4 + 1] = ink[1];
    img.data[k * 4 + 2] = ink[2];
    img.data[k * 4 + 3] = pixels[o + k];
  }
  return img;
}

export function Digit({ pixels, idx, ink, className, title }: { pixels: Uint8Array; idx: number; ink?: [number, number, number]; className?: string; title?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    ref.current?.getContext('2d')?.putImageData(digitImage(pixels, idx, ink), 0, 0);
  }, [pixels, idx, ink]);
  return <canvas ref={ref} width={28} height={28} className={className} title={title} aria-hidden={!title} />;
}

// Many digits on one canvas. `tint(i)` gives a cell background or null.
export function DigitWall({ pixels, ids, cols, cell, tint, label }: {
  pixels: Uint8Array; ids: number[]; cols: number; cell: number; tint?: (pos: number) => string | null; label: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rows = Math.ceil(ids.length / cols);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = cols * cell * dpr;
    c.height = rows * cell * dpr;
    const ctx = c.getContext('2d')!;
    ctx.scale(dpr, dpr);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = 28;
    const tctx = tmp.getContext('2d')!;
    ids.forEach((id, pos) => {
      const x = (pos % cols) * cell, y = Math.floor(pos / cols) * cell;
      const bg = tint?.(pos);
      if (bg) { ctx.fillStyle = bg; ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1); }
      tctx.putImageData(digitImage(pixels, id), 0, 0);
      ctx.drawImage(tmp, x, y, cell, cell);
    });
  }, [pixels, ids, cols, cell, rows, tint]);
  return <canvas ref={ref} role="img" aria-label={label} style={{ width: '100%', aspectRatio: `${cols} / ${rows}` }} />;
}
