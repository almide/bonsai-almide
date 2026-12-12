import * as bonsai from '../bonsai/bonsai.js?v=6b88f52d6a';
import { reader, held } from '../models.js?v=6b88f52d6a';
const KEY = 'bonsai-probe';
const out = document.getElementById('out');
const kept = () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { return []; } };
const note = line => { const lines = [...kept(), line].slice(-40); localStorage.setItem(KEY, JSON.stringify(lines)); out.textContent = lines.join('\n'); };
const mb = x => Math.round(x / 2 ** 20);
out.textContent = kept().join('\n') || '-';

async function device() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) { note('no WebGPU'); return null; }
  const most = Math.min(adapter.limits.maxBufferSize, 1024 << 20);
  const d = await adapter.requestDevice({ requiredLimits: { maxBufferSize: most, maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, most) } });
  d.lost.then(info => note(`device lost: ${info.reason} ${info.message}`));
  note(`${navigator.userAgent.match(/OS [\d_]+|Version\/[\d.]+/g)?.join(' ') ?? ''} limits ${mb(adapter.limits.maxBufferSize)} MB`);
  return d;
}

const { STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage;

async function take(d, size) {
  const b = d.createBuffer({ size, usage: STORAGE | COPY_DST | COPY_SRC });
  const zero = new Uint8Array(Math.min(size, 16 << 20));
  for (let at = 0; at < size; at += zero.length) d.queue.writeBuffer(b, at, zero, 0, Math.min(zero.length, size - at));
  await d.queue.onSubmittedWorkDone();
  return b;
}

document.getElementById('small').onclick = async () => {
  const d = await device(); if (!d) return;
  const held = [];
  for (let total = 16 << 20; total <= 2048 << 20; total += 16 << 20) {
    note(`A taking ${mb(total)} MB`);
    held.push(await take(d, 16 << 20));
  }
  note('A done: 2048 MB held');
  held.forEach(b => b.destroy());
};

document.getElementById('big').onclick = async () => {
  const d = await device(); if (!d) return;
  for (const size of [32, 64, 96, 128, 192, 256, 384, 512, 768, 1024]) {
    if (size << 20 > d.limits.maxBufferSize) break;
    note(`B one buffer of ${size} MB`);
    (await take(d, size << 20)).destroy();
    await d.queue.onSubmittedWorkDone();
  }
  note('B done');
};

document.getElementById('clear').onclick = () => { localStorage.removeItem(KEY); out.textContent = '-'; };

async function programs() {
  const name = await held('2B') ? '2B' : await held('4B') ? '4B' : null;
  if (!name) { note('C needs a downloaded model'); return []; }
  note(`C ${name}: opening the file`);
  const read = await reader(name);
  note(`C ${name}: reading 16 MB of the table of contents`);
  const head = await read(0, 16 << 20);
  note(`C ${name}: starting the engine`);
  const codes = [];
  let n = 0;
  const id = () => (n += 1);
  const nothing = () => {};
  await bonsai.init(await (await fetch(new URL('../bonsai/bonsai.wasm?v=6b88f52d6a', import.meta.url))).arrayBuffer(), {
    js: { gpu_shader: code => { codes.push(code); return id(); }, gpu_buffer: id, gpu_numbers: id, gpu_bind: id, gpu_set: nothing, gpu_load: nothing, gpu_run: nothing, gpu_submit: nothing, gpu_free: nothing },
  });
  note(`C ${name}: reading the table of contents (${bonsai.memoryBytes() >> 20} MB)`);
  bonsai.words(head);
  note(`C ${name}: building the word list (${bonsai.memoryBytes() >> 20} MB)`);
  bonsai.open();
  note(`C ${name}: memory ${bonsai.memoryBytes() >> 20} MB`);
  note(`C ${name}: ${codes.length} programs read`);
  return codes;
}

document.getElementById('shaders').onclick = async () => {
  const codes = await programs(); if (!codes.length) return;
  const d = await device(); if (!d) return;
  for (const [i, code] of codes.entries()) {
    note(`C program ${i + 1} of ${codes.length}: module`);
    const module = d.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) note(`C program ${i + 1}: ${m.type} ${m.lineNum}:${m.linePos} ${m.message}`);
    note(`C program ${i + 1} of ${codes.length}: pipeline`);
    await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    await d.queue.onSubmittedWorkDone();
  }
  note('C done');
};

const model = async () => await held('2B') ? '2B' : await held('4B') ? '4B' : null;

document.getElementById('rounds').onclick = async () => {
  const name = await model(); if (!name) { note('D needs a downloaded model'); return; }
  const read = await reader(name);
  const head = await read(0, 16 << 20);
  const begun = performance.now();
  const ms = () => Math.round(performance.now() - begun);
  let calls = 0;
  const id = what => () => { calls += 1; if (calls % 4 === 0) note(`D ${ms()} ms ${what} ${calls}`); return calls; };
  const nothing = () => {};
  const wasm = await (await fetch(new URL('../bonsai/bonsai.wasm?v=6b88f52d6a', import.meta.url))).arrayBuffer();
  for (let round = 1; round <= 3; round++) {
    note(`D round ${round} at ${ms()} ms: start`);
    await bonsai.init(wasm, { js: { gpu_shader: id('program'), gpu_buffer: id('buffer'), gpu_numbers: id('numbers'), gpu_bind: id('bind'), gpu_set: nothing, gpu_load: nothing, gpu_run: nothing, gpu_submit: nothing, gpu_free: nothing } });
    note(`D round ${round} at ${ms()} ms: table of contents`);
    bonsai.words(head);
    note(`D round ${round} at ${ms()} ms: word list and engine`);
    bonsai.open();
    note(`D round ${round} at ${ms()} ms: done`);
  }
  note('D done');
};

document.getElementById('worker').onclick = async () => {
  const name = await model(); if (!name) { note('E needs a downloaded model'); return; }
  const worker = new Worker(new URL('./engine.js?v=6b88f52d6a', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => note(`E ${data}`);
  worker.onerror = event => note(`E error ${event.message}`);
  worker.postMessage({ file: `bonsai-2-${name}.gguf`, wasm: new URL('../bonsai/bonsai.wasm?v=6b88f52d6a', import.meta.url).href });
};

const leb = n => { const out = []; do { let b = n & 127; n >>>= 7; if (n) b |= 128; out.push(b); } while (n); return out; };
const section = (id, body) => [id, ...leb(body.length), ...body];
const vec = items => [...leb(items.length), ...items.flat()];
const text = s => [...leb(s.length), ...new TextEncoder().encode(s)];

function minimal(t) {
  const type = [0x60, 1, t, 1, t];
  const body = code => { const b = [0, ...code, 0x0b]; return [...leb(b.length), ...b]; };
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, vec([type])),
    ...section(2, vec([[...text('js'), ...text('f'), 0, 0]])),
    ...section(3, vec([[0], [0], [0]])),
    ...section(4, vec([[0x70, 0, 1]])),
    ...section(7, vec([[...text('plain'), 0, 1], [...text('tail'), 0, 2], [...text('indirect'), 0, 3]])),
    ...section(9, vec([[0, 0x41, 0, 0x0b, ...vec([[2]])]])),
    ...section(10, vec([body([0x20, 0, 0x10, 0, 0x0f]), body([0x20, 0, 0x12, 0]), body([0x20, 0, 0x41, 0, 0x11, 0, 0])])),
  ]);
}

document.getElementById('minimal').onclick = async () => {
  for (const [name, t, x] of [['i32', 0x7f, 21], ['i64', 0x7e, 21n]]) {
    const { instance } = await WebAssembly.instantiate(minimal(t), { js: { f: v => v * (typeof v === 'bigint' ? 2n : 2) } });
    note(`F ${name}: plain call into JS`);
    note(`F ${name}: plain gave ${instance.exports.plain(x)}`);
    note(`F ${name}: tail call into JS (return_call)`);
    note(`F ${name}: tail gave ${instance.exports.tail(x)}`);
    note(`F ${name}: through a table, then tail call into JS`);
    note(`F ${name}: indirect gave ${instance.exports.indirect(x)}`);
  }
  note('F done');
};
