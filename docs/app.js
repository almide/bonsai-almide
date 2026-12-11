import { openGpu } from './bonsai/gpu.js';
import * as bonsai from './bonsai/bonsai.js';

const MODEL = 'https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf';
const HEAD = 16 << 20;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const status = text => { $('status').textContent = text; };
let gpu = null;
let ready = null;
let busy = false;
let stopped = false;

function progress(text, part) {
  $('load').hidden = text === null;
  if (text === null) return;
  $('load-text').textContent = text;
  if (part === undefined) $('load-bar').removeAttribute('value'); else $('load-bar').value = part;
}

async function fetchModel() {
  const cache = await globalThis.caches?.open('bonsai-1').catch(() => null);
  const held = await cache?.match(MODEL).catch(() => null);
  if (held) {
    progress('Reading the model from this browser');
    return new Uint8Array(await held.arrayBuffer());
  }
  const response = await fetch(MODEL);
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  const total = Number(response.headers.get('content-length'));
  const file = new Uint8Array(total);
  const reader = response.body.getReader();
  for (let at = 0; ;) {
    const { done, value } = await reader.read();
    if (done) { if (at !== total) throw new Error('The download stopped before the end.'); break; }
    file.set(value, at);
    at += value.length;
    progress(`Downloading the model: ${Math.round(at / 1e6)} of ${Math.round(total / 1e6)} MB`, at / total);
  }
  cache?.put(MODEL, new Response(file, { headers: { 'content-length': String(total) } })).catch(() => {});
  return file;
}

async function start() {
  gpu = await openGpu();
  if (!gpu) throw new Error('nogpu');
  gpu.device.lost.then(info => { if (info.reason !== 'destroyed') { ready = null; status('The GPU stopped. Send again to reload the model.'); } });
  const file = await fetchModel();
  progress('Moving the weights to your GPU', 0);
  const module = await (await fetch(new URL('./bonsai/bonsai.wasm', import.meta.url))).arrayBuffer();
  await bonsai.init(module, { js: gpu.js });
  gpu.use(file);
  const layers = bonsai.open(file.subarray(0, HEAD));
  for (let n = 0; n <= layers; n++) {
    bonsai.load(n);
    progress('Moving the weights to your GPU', n / layers);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  gpu.use(null);
  progress(null);
  return { scores: bonsai.logits(), size: bonsai.logits_size() };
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
    ready ??= start();
    const model = await ready;
    const longest = Number($('longest').value) || 512;
    const heat = Number($('heat').value) || 0;
    const keep = Number($('keep').value) || 40;
    const penalty = Number($('penalty').value) || 1;
    const decoder = new TextDecoder();
    const asked = performance.now();
    status('Reading your message');
    bonsai.ask($('system').value, text, longest);
    let scores = await gpu.read(model.scores, model.size);
    const first = performance.now();
    let said = '';
    let count = 0;
    while (count < longest && !stopped) {
      const bytes = bonsai.next(scores, heat, keep, penalty, Math.random());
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
globalThis.caches?.open('bonsai-1').then(c => c.match(MODEL)).then(hit => { if (hit) status('The model is already in this browser. It starts with your first message.'); }).catch(() => {});
fetch('/stars.json').then(r => r.ok ? r.json() : null).then(d => { if (typeof d?.stars === 'number') { const c = $('gh-star-count'); c.textContent = d.stars >= 1000 ? `${(d.stars / 1000).toFixed(1).replace(/\.0$/, '')}k` : String(d.stars); c.hidden = false; } }).catch(() => {});
