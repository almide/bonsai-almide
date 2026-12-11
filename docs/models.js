export const MODELS = [
  { name: '4B', title: 'Bonsai 4B', about: 'Better answers. For a computer with a recent GPU.', size: 1212103520 },
  { name: '2B', title: 'Bonsai 2B', about: 'Faster and smaller. For a phone or an older computer.', size: 546689504 },
];
const CACHE = 'bonsai-2';
const PIECE = 64 << 20;
const inMemory = new Map();

const sizeOf = name => MODELS.find(m => m.name === name).size;
const address = name => `https://huggingface.co/prism-ml/Ternary-Bonsai-2-${name}-gguf/resolve/main/Ternary-Bonsai-2-${name}-Q2_0.gguf`;
const store = () => Promise.resolve(globalThis.caches?.open(CACHE)).catch(() => null);

async function saved(name) {
  const file = await (await (await store())?.match(address(name)))?.blob();
  return file?.size === sizeOf(name) ? file : null;
}

export async function held(name) {
  return inMemory.has(name) || Boolean(await saved(name).catch(() => null));
}

export async function remove(name) {
  inMemory.delete(name);
  await (await store())?.delete(address(name));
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
    flush() { if (at !== total) throw new Error('The download stopped before the end. Try again.'); },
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
  const cache = await store();
  const room = await navigator.storage?.estimate?.().catch(() => null);
  if (cache && (!room || room.quota - room.usage > total * 1.1)) {
    try {
      await cache.put(address(name), new Response(await body(name, report, signal), { headers: { 'content-length': String(total) } }));
    } catch (error) {
      if (signal.aborted || !/Cache/.test(error.message)) throw error;
    }
    if (await saved(name).catch(() => null)) return;
  }
  inMemory.set(name, await intoMemory(await body(name, report, signal), total));
}

export async function reader(name) {
  const pieces = inMemory.get(name);
  if (!pieces) {
    const file = await saved(name);
    if (!file) throw new Error('The model is no longer in this browser. Download it again.');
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
