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
