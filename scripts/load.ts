// Loads public/data the way the page does (gzipped files), for the Node scripts.
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join } from 'node:path';
import { build } from '../src/lib/data.ts';

export function loadData() {
  const dir = join(import.meta.dirname, '..', 'public', 'data');
  const rd = (f: string) => new Uint8Array(gunzipSync(readFileSync(join(dir, f + '.gz'))));
  const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'));
  const pca = rd('pca.f32');
  return build(rd('pool.u8'), rd('pool-labels.u8'), rd('test.u8'), rd('test-labels.u8'),
    pca.buffer.slice(pca.byteOffset, pca.byteOffset + pca.byteLength), meta.dims);
}
