import { openGpu } from './bonsai/gpu.js';
import * as bonsai from './bonsai/bonsai.js';
import { markdown } from './markdown.js';
import { MODELS, download, held, reader, remove } from './models.js';


const HEAD = 16 << 20;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const status = text => { $('status').textContent = text; };
let gpu = null;
let ready = null;
let chosen = null;
let loading = null;
let busy = false;
let stopped = false;

function progress(text, part) {
  $('load').hidden = text === null;
  if (text === null) return;
  $('load-text').textContent = text;
  if (part === undefined) $('load-bar').removeAttribute('value'); else $('load-bar').value = part;
}

async function start(name) {
  gpu?.device.destroy();
  gpu = await openGpu();
  if (!gpu) throw new Error('nogpu');
  gpu.device.lost.then(info => { if (info.reason !== 'destroyed') { ready = null; status('The GPU stopped. Send your message again to restart it.'); } });
  const read = await reader(name);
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
    ready ??= start(chosen);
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
      const bytes = bonsai.next(scores, heat, 20, 0.8, 0.5, Math.random());
      if (!bytes.length) break;
      said += decoder.decode(bytes, { stream: true });
      count += 1;
      const stay = near();
      body.replaceChildren(...markdown(said));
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
  if (!text || !chosen) return;
  $('text').value = '';
  send(text);
});
$('text').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) $('form').requestSubmit(); } });
$('starters').addEventListener('click', e => { const b = e.target.closest('button'); if (b && !busy && chosen) send(b.textContent); });
$('clear').addEventListener('click', () => {
  if (busy) return;
  bonsai.forget();
  $('log').replaceChildren();
  $('clear').hidden = true;
  document.body.classList.remove('talking');
  draw();
  $('text').focus();
});
$('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('bonsai-theme', root.dataset.theme); } catch {}
});
const size = bytes => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
const remember = name => { try { localStorage.setItem('bonsai-model', name); } catch {} };
const remembered = () => { try { return localStorage.getItem('bonsai-model'); } catch { return null; } };

function choose(name) {
  if (chosen !== name) ready = null;
  chosen = name;
  if (name) remember(name);
  $('text').disabled = $('send').disabled = !name;
  $('text').placeholder = name ? 'Ask Bonsai something' : 'Download a model to start';
  $('starters').hidden = !name;
  status(name ? `${MODELS.find(m => m.name === name).title} is in this browser. Nothing you type leaves this page.` : '');
}

async function get(model) {
  const stop = new AbortController();
  loading = { name: model.name, stop, part: 0 };
  await draw();
  try {
    await download(model.name, (at, total) => {
      const part = Math.floor(at / total * 100);
      if (!loading || part === loading.part) return;
      loading.part = part;
      const row = $('models').querySelector(`[data-model="${model.name}"]`);
      row.querySelector('progress').value = at / total;
      row.querySelector('.state').textContent = `${size(at)} of ${size(total)}`;
    }, stop.signal);
    if (!busy) choose(model.name);
  } catch (error) {
    if (!stop.signal.aborted) status(error.message);
  } finally {
    loading = null;
    await draw();
    if (chosen === model.name) $('text').focus();
  }
}

const button = (text, label, act) => { const b = el('button', '', text); b.type = 'button'; b.setAttribute('aria-label', label); b.addEventListener('click', act); return b; };

async function draw() {
  const here = new Set();
  for (const m of MODELS) if (await held(m.name)) here.add(m.name);
  $('models').replaceChildren(...MODELS.map(m => {
    const row = el('li', m.name === chosen ? 'chosen' : '');
    row.dataset.model = m.name;
    const pick = el('label');
    const radio = el('input');
    Object.assign(radio, { type: 'radio', name: 'model', value: m.name, checked: m.name === chosen, disabled: !here.has(m.name) });
    radio.addEventListener('change', () => { if (!busy) { choose(m.name); draw(); } });
    const words = el('span');
    words.append(el('b', '', m.title), el('span', '', m.about));
    pick.append(radio, words);
    row.append(pick);
    const side = el('div', 'side');
    if (loading?.name === m.name) {
      const bar = el('progress');
      bar.max = 1;
      bar.value = loading.part / 100;
      bar.setAttribute('aria-label', `Downloading ${m.title}`);
      row.append(bar);
      side.append(el('span', 'state', `${size(m.size * loading.part / 100)} of ${size(m.size)}`), button('Cancel', `Cancel downloading ${m.title}`, () => loading?.stop.abort()));
    } else if (here.has(m.name)) {
      side.append(el('span', 'state', `${size(m.size)}, downloaded`), button('Remove', `Remove ${m.title} from this browser`, async () => {
        if (busy) return;
        await remove(m.name);
        if (chosen === m.name) choose(MODELS.find(o => o.name !== m.name && here.has(o.name))?.name ?? null);
        draw();
      }));
    } else {
      const b = button(`Download ${size(m.size)}`, `Download ${m.title}, ${size(m.size)}`, () => get(m));
      b.className = 'get';
      b.disabled = Boolean(loading);
      side.append(b);
    }
    row.append(side);
    return row;
  }));
}

async function open() {
  if (!navigator.gpu) {
    const p = el('p', 'wrong');
    const a = el('a', '', 'use the slower CPU version');
    a.href = 'cpu/';
    p.append('This browser does not offer WebGPU. Try a current Chrome, Edge or Safari, or ', a, '.');
    $('models').replaceWith(p);
    choose(null);
    $('text').placeholder = 'WebGPU is needed';
    return;
  }
  const names = [remembered(), ...MODELS.map(m => m.name)].filter(n => MODELS.some(m => m.name === n));
  let first = null;
  for (const n of names) if (!first && await held(n)) first = n;
  choose(first);
  await draw();
}

open();
