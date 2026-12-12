import { t } from './lang.js?v=f45ca3e50c';
export const MODELS = [
  { name: '4B', title: 'Bonsai 4B', size: 1212103520 },
  { name: '2B', title: 'Bonsai 2B', size: 546689504 },
];
const CACHE = 'bonsai-2';
const BOOTING = 'bonsai-booting';
const TOO_BIG = 'bonsai-too-big';
const STEP = 'bonsai-step';
const LIMITS = 'bonsai-limits';
const local = {
  get: key => { try { return localStorage.getItem(key); } catch { return null; } },
  set: (key, value) => { try { localStorage.setItem(key, value); } catch {} },
};
const list = () => { try { const kept = JSON.parse(local.get(TOO_BIG)); return Array.isArray(kept) ? kept : []; } catch { return []; } };
export const tooBig = name => list().includes(name);
let began = 0;
let version = '';
export const starting = (name, v) => { began = performance.now(); version = v; local.set(BOOTING, name); local.set(STEP, JSON.stringify({ version, where: [], after: 0 })); };
export const step = (...where) => local.set(STEP, JSON.stringify({ version, where, after: Math.round((performance.now() - began) / 100) / 10 }));
export const limits = text => local.set(LIMITS, text);
const DETAIL = 'bonsai-fell-detail';
const details = () => { try { const kept = JSON.parse(local.get(DETAIL)); return kept && typeof kept === 'object' ? kept : {}; } catch { return {}; } };
export function started(name) {
  local.set(BOOTING, '');
  if (tooBig(name)) local.set(TOO_BIG, JSON.stringify(list().filter(n => n !== name)));
  const kept = details();
  if (name in kept) { delete kept[name]; local.set(DETAIL, JSON.stringify(kept)); }
}
export const fell = (() => {
  const name = local.get(BOOTING);
  local.set(BOOTING, '');
  if (!MODELS.some(m => m.name === name)) return null;
  local.set(TOO_BIG, JSON.stringify([...new Set([...list(), name])]));
  let kept = null;
  try { kept = JSON.parse(local.get(STEP)); } catch {}
  local.set(DETAIL, JSON.stringify({ ...details(), [name]: { where: kept?.where ?? null, after: kept?.after ?? null, version: kept?.version ?? null, limits: local.get(LIMITS) } }));
  return name;
})();
export function stopText(name) {
  const d = details()[name];
  if (!d) return t('noTrail');
  const [key, ...args] = d.where ?? [];
  return [key ? t('stoppedAt', t(`at_${key}`, ...args)) : '', d.version ? t('began', d.after, d.version) : t('noTrail'), d.limits ? t('gpuLimits', d.limits) : ''].filter(Boolean).join(document.documentElement.lang === 'en' ? ' ' : '');
}
const PIECE = 64 << 20;
const inMemory = new Map();

const sizeOf = name => MODELS.find(m => m.name === name).size;
const address = name => `https://huggingface.co/prism-ml/Ternary-Bonsai-2-${name}-gguf/resolve/main/Ternary-Bonsai-2-${name}-Q2_0.gguf`;
const store = () => Promise.resolve(globalThis.caches?.open(CACHE)).catch(() => null);
const fileOf = name => `${CACHE}-${name}.gguf`;

async function onDisk(name) {
  try {
    const dir = await navigator.storage.getDirectory();
    const file = await (await dir.getFileHandle(fileOf(name))).getFile();
    return file.size === sizeOf(name) ? file : null;
  } catch {
    return null;
  }
}

async function inCache(name) {
  const kept = await (await store())?.match(address(name)).catch(() => null);
  return Number(kept?.headers.get('content-length')) === sizeOf(name);
}

export async function held(name) {
  return inMemory.has(name) || Boolean(await onDisk(name)) || await inCache(name);
}

export async function remove(name) {
  inMemory.delete(name);
  await (await store())?.delete(address(name));
  await (await navigator.storage?.getDirectory?.().catch(() => null))?.removeEntry(fileOf(name)).catch(() => {});
}

function toDisk(name, report, signal) {
  const total = sizeOf(name);
  return new Promise((done, fail) => {
    const worker = new Worker(new URL('./store.js?v=f45ca3e50c', import.meta.url));
    const end = () => { worker.terminate(); signal.removeEventListener('abort', halt); };
    const halt = () => worker.postMessage({ stop: true });
    signal.addEventListener('abort', halt);
    worker.onmessage = ({ data }) => {
      if (data.at !== undefined) report(data.at, total);
      else if (data.done) { end(); report(total, total); done(); }
      else { end(); fail(data.failed === 'abort' ? new DOMException('stopped', 'AbortError') : new Error(data.failed)); }
    };
    worker.onerror = event => { event.preventDefault(); end(); fail(new Error('nodisk')); };
    worker.postMessage({ url: address(name), file: fileOf(name), total, cache: CACHE });
  });
}

async function body(name, report, signal) {
  const response = await fetch(address(name), { signal });
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  const total = sizeOf(name);
  let at = 0;
  return response.body.pipeThrough(new TransformStream({
    transform(bytes, out) {
      at += bytes.length;
      report(at, total);
      out.enqueue(bytes);
    },
    flush() { if (at !== total) throw new Error(t('stopped')); },
  }));
}

async function intoMemory(stream, total) {
  const pieces = [];
  for (let rest = total; rest > 0; rest -= PIECE) pieces.push(new Uint8Array(Math.min(PIECE, rest)));
  let at = 0;
  for await (const value of stream) {
    for (let from = 0; from < value.length;) {
      const take = Math.min(value.length - from, PIECE - at % PIECE);
      pieces[Math.floor(at / PIECE)].set(value.subarray(from, from + take), at % PIECE);
      from += take;
      at += take;
    }
  }
  return pieces;
}

export async function download(name, report, signal) {
  const total = sizeOf(name);
  const room = await navigator.storage?.estimate?.().catch(() => null);
  if (room && room.quota - room.usage < total * 1.05 && !await inCache(name)) throw new Error(t('noRoom'));
  if (globalThis.FileSystemFileHandle && navigator.storage?.getDirectory) {
    try {
      await toDisk(name, report, signal);
      navigator.storage.persist?.().catch(() => {});
      return;
    } catch (error) {
      if (signal.aborted || error.message !== 'nodisk') throw error;
    }
  }
  inMemory.set(name, await intoMemory(await body(name, report, signal), total));
}

export async function reader(name) {
  const pieces = inMemory.get(name);
  if (!pieces) {
    if (!await onDisk(name) && await inCache(name)) await toDisk(name, () => {}, new AbortController().signal);
    const file = await onDisk(name);
    if (!file) throw new Error(t('gone'));
    return async (at, size) => new Uint8Array(await file.slice(at, at + size).arrayBuffer());
  }
  return async (at, size) => {
    const out = new Uint8Array(size);
    for (let n = 0; n < size;) {
      const piece = pieces[Math.floor((at + n) / PIECE)];
      const from = (at + n) % PIECE;
      const take = Math.min(size - n, piece.length - from);
      out.set(piece.subarray(from, from + take), n);
      n += take;
    }
    return out;
  };
}

globalThis.caches?.delete('bonsai-1').catch(() => {});
