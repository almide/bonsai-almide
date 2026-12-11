import { openGpu } from './bonsai/gpu.js';
import * as bonsai from './bonsai/bonsai.js';

const MODELS = { '4B': 1212103520, '2B': 546689504 };
const address = name => `https://huggingface.co/prism-ml/Ternary-Bonsai-2-${name}-gguf/resolve/main/Ternary-Bonsai-2-${name}-Q2_0.gguf`;
const CACHE = 'bonsai-2';
const HEAD = 16 << 20;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const status = text => { $('status').textContent = text; };
let gpu = null;
let ready = null;
let loaded = '';
let busy = false;
let stopped = false;

function progress(text, part) {
  $('load').hidden = text === null;
  if (text === null) return;
  $('load-text').textContent = text;
  if (part === undefined) $('load-bar').removeAttribute('value'); else $('load-bar').value = part;
}

const store = () => Promise.resolve(globalThis.caches?.open(CACHE)).catch(() => null);

const PIECE = 64 << 20;

async function download(name, keep) {
  const response = await fetch(address(name));
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  const total = MODELS[name];
  let at = 0;
  const counted = response.body.pipeThrough(new TransformStream({
    transform(bytes, out) {
      at += bytes.length;
      progress(`Downloading the model: ${Math.round(at / 1e6)} of ${Math.round(total / 1e6)} MB`, at / total);
      out.enqueue(bytes);
    },
    flush() { if (at !== total) throw new Error('The download stopped before the end. Send your message again to retry.'); },
  }));
  return keep(counted, total);
}

async function fetchModel(name) {
  const cache = await store();
  const saved = async () => (await cache?.match(address(name)))?.blob();
  let file = await saved().catch(() => null);
  if (file && file.size !== MODELS[name]) file = null;
  if (!file && cache) {
    const room = await navigator.storage?.estimate?.().catch(() => null);
    if (!room || room.quota - room.usage > MODELS[name] * 1.1) {
      let refused = false;
      await download(name, (body, total) => cache.put(address(name), new Response(body, { headers: { 'content-length': String(total) } })).catch(error => {
        refused = true;
        if (body.locked === false || /Cache/.test(error.message)) return;
        throw error;
      }));
      file = refused ? null : await saved().catch(() => null);
    }
  }
  if (file) return async (at, size) => new Uint8Array(await file.slice(at, at + size).arrayBuffer());
  const pieces = [];
  await download(name, async (body, total) => {
    let at = 0;
    for (let rest = total; rest > 0; rest -= PIECE) pieces.push(new Uint8Array(Math.min(PIECE, rest)));
    const reader = body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (let from = 0; from < value.length;) {
        const piece = pieces[Math.floor(at / PIECE)];
        const take = Math.min(value.length - from, PIECE - at % PIECE);
        piece.set(value.subarray(from, from + take), at % PIECE);
        from += take;
        at += take;
      }
    }
  });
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

async function start(name) {
  gpu?.device.destroy();
  gpu = await openGpu();
  if (!gpu) throw new Error('nogpu');
  gpu.device.lost.then(info => { if (info.reason !== 'destroyed') { ready = null; status('The GPU stopped. Send again to reload the model.'); } });
  const read = await fetchModel(name);
  progress('Moving the model to your GPU', 0);
  const module = await (await fetch(new URL('./bonsai/bonsai.wasm', import.meta.url))).arrayBuffer();
  await bonsai.init(module, { js: gpu.js });
  const head = await read(0, HEAD);
  const [from, size] = bonsai.words(head);
  gpu.use({ at: 0, bytes: head }, { at: from, bytes: await read(from, size) });
  const layers = bonsai.open();
  for (let n = 0; n <= layers; n++) {
    const [at, length] = bonsai.span(n);
    gpu.use({ at, bytes: await read(at, length) });
    bonsai.load(n);
    progress('Moving the model to your GPU', n / layers);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  gpu.use();
  progress(null);
  return { name, scores: bonsai.logits(), size: bonsai.logits_size() };
}

function inline(into, text) {
  for (const part of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
    if (part.startsWith('`') && part.length > 2) into.append(el('code', '', part.slice(1, -1)));
    else if (part.startsWith('**') && part.length > 4) into.append(el('b', '', part.slice(2, -2)));
    else into.append(part);
  }
}

function render(into, text) {
  const out = document.createDocumentFragment();
  text.split(/^```.*\n?/m).forEach((part, i) => {
    if (i % 2) { const pre = el('pre'); pre.textContent = part.trimEnd(); out.append(pre); return; }
    for (const block of part.trim().split(/\n{2,}/)) if (block) { const p = el('p'); inline(p, block); out.append(p); }
  });
  into.replaceChildren(out);
}

const near = () => innerHeight + scrollY > $('form').closest('.talk').offsetTop + $('form').closest('.talk').offsetHeight - 160;
const follow = () => { const talk = document.querySelector('.talk'); scrollTo({ top: talk.offsetTop + talk.offsetHeight - innerHeight }); };

async function send(text) {
  busy = true;
  stopped = false;
  document.body.classList.add('talking');
  $('log').append(el('p', 'you', text));
  const reply = el('div', 'bonsai wait');
  const body = el('div');
  reply.append(body);
  $('log').append(reply);
  $('send').textContent = 'Stop';
  follow();
  try {
    const name = $('model').value;
    if (loaded !== name) { ready = null; loaded = name; }
    ready ??= start(name);
    const model = await ready;
    const longest = Number($('longest').value) || 1024;
    const heat = Number($('heat').value) || 0;
    const decoder = new TextDecoder();
    const asked = performance.now();
    status('Reading your message');
    bonsai.ask($('system').value, text, longest);
    let scores = await gpu.read(model.scores, model.size);
    const first = performance.now();
    let said = '';
    let count = 0;
    while (count < longest && !stopped) {
      const bytes = bonsai.next(scores, heat, 20, 0.8, 1.5, Math.random());
      if (!bytes.length) break;
      said += decoder.decode(bytes, { stream: true });
      count += 1;
      const stay = near();
      render(body, said);
      if (stay) follow();
      status(`${(count / (performance.now() - first) * 1000).toFixed(0)} tokens per second`);
      scores = await gpu.read(model.scores, model.size);
    }
    const speed = el('p', 'speed');
    speed.append(el('b', '', `${(count / (performance.now() - first) * 1000).toFixed(0)} tokens/s`), `, first one after ${((first - asked) / 1000).toFixed(2)} s`);
    reply.append(speed);
    status('Running on your GPU. Nothing you type leaves this page.');
    $('clear').hidden = false;
  } catch (error) {
    progress(null);
    ready = null;
    const p = el('p', 'wrong');
    if (error.message === 'nogpu') {
      p.append('This browser does not offer WebGPU. Try a current Chrome, Edge or Safari, or ');
      const a = el('a', '', 'use the slower CPU version'); a.href = 'cpu/'; a.style.color = 'inherit';
      p.append(a, '.');
    } else p.textContent = error.message;
    body.replaceChildren(p);
    status('');
  } finally {
    reply.classList.remove('wait');
    $('send').textContent = 'Send';
    busy = false;
  }
}

$('form').addEventListener('submit', e => {
  e.preventDefault();
  if (busy) { stopped = true; return; }
  const text = $('text').value.trim();
  if (!text) return;
  $('text').value = '';
  send(text);
});
$('text').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) $('form').requestSubmit(); } });
$('starters').addEventListener('click', e => { const b = e.target.closest('button'); if (b && !busy) send(b.textContent); });
$('clear').addEventListener('click', () => {
  if (busy) return;
  bonsai.forget();
  $('log').replaceChildren();
  $('clear').hidden = true;
  document.body.classList.remove('talking');
  $('text').focus();
});
document.querySelector('[data-theme]:not(html)').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('almide-theme', root.dataset.theme); } catch {}
});
async function greet() {
  if (busy || ready) return;
  const name = $('model').value;
  const held = await (await store())?.match(address(name)).catch(() => null);
  status(held ? 'The model is already in this browser. It starts with your first message.' : `Your first message downloads the model: ${(MODELS[name] / 1e9).toFixed(1)} GB, kept in this browser afterwards.`);
}
$('model').addEventListener('change', () => { if (!busy) { ready = null; loaded = ''; $('log').replaceChildren(); document.body.classList.remove('talking'); $('clear').hidden = true; greet(); } });
if (navigator.gpu && matchMedia('(pointer: coarse)').matches) $('model').value = '2B';
globalThis.caches?.delete('bonsai-1').catch(() => {});
greet();
fetch('/stars.json').then(r => r.ok ? r.json() : null).then(d => { if (typeof d?.stars === 'number') { const c = $('gh-star-count'); c.textContent = d.stars >= 1000 ? `${(d.stars / 1000).toFixed(1).replace(/\.0$/, '')}k` : String(d.stars); c.hidden = false; } }).catch(() => {});
