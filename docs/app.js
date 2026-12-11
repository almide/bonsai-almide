import { bonsai, boot } from './run.js';
import { markdown } from './markdown.js';
import { MODELS, download, held, remove, tooBig, fell, fellAt } from './models.js';
import { t, onLang } from './lang.js';

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const status = text => { $('status').textContent = text; };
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

const start = name => boot(name, progress, () => { ready = null; status(t('lost')); });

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
  $('send').textContent = t('stop');
  follow();
  try {
    ready ??= start(chosen);
    const model = await ready;
    const longest = Number($('longest').value) || 1024;
    const heat = Number($('heat').value) || 0;
    const decoder = new TextDecoder();
    const asked = performance.now();
    status(t('reading'));
    bonsai.ask($('system').value, text, longest);
    let scores = await model.read();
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
      status(t('perSecond', (count / (performance.now() - first) * 1000).toFixed(0)));
      scores = await model.read();
    }
    const speed = el('p', 'speed');
    speed.append(el('b', '', t('speed', (count / (performance.now() - first) * 1000).toFixed(0))), t('firstAfter', ((first - asked) / 1000).toFixed(2)));
    reply.append(speed);
    status(t('running'));
    $('clear').hidden = false;
  } catch (error) {
    progress(null);
    ready = null;
    const p = el('p', 'wrong');
    if (error.message === 'nogpu') {
      p.append(t('nogpuOr'));
      const a = el('a', '', t('cpu')); a.href = 'cpu/'; a.style.color = 'inherit';
      p.append(a, '.');
    } else p.textContent = error.message;
    body.replaceChildren(p);
    status('');
  } finally {
    reply.classList.remove('wait');
    $('send').textContent = t('send');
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
  $('text').placeholder = name ? t('ask') : t('getModel');
  $('starters').hidden = !name;
  status(name ? t('inBrowser', MODELS.find(m => m.name === name).title) : '');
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
      row.querySelector('.state').textContent = t('of', size(at), size(total));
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
    words.append(el('b', '', m.title), el('span', '', t(`about${m.name}`)));
    if (tooBig(m.name)) words.append(el('span', 'warn', t('tooBigNote')));
    pick.append(radio, words);
    row.append(pick);
    const side = el('div', 'side');
    if (loading?.name === m.name) {
      const bar = el('progress');
      bar.max = 1;
      bar.value = loading.part / 100;
      bar.setAttribute('aria-label', t('downloading', m.title));
      row.append(bar);
      side.append(el('span', 'state', t('of', size(m.size * loading.part / 100), size(m.size))), button(t('cancel'), t('cancelLabel', m.title), () => loading?.stop.abort()));
    } else if (here.has(m.name)) {
      side.append(el('span', 'state', t('downloaded', size(m.size))), button(t('remove'), t('removeLabel', m.title), async () => {
        if (busy) return;
        await remove(m.name);
        if (chosen === m.name) choose(MODELS.find(o => o.name !== m.name && here.has(o.name))?.name ?? null);
        draw();
      }));
    } else {
      const b = button(t('download', size(m.size)), t('downloadLabel', m.title, size(m.size)), () => get(m));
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
    const a = el('a', '', t('cpu'));
    a.href = 'cpu/';
    p.append(t('nogpuOr'), a, '.');
    $('models').replaceWith(p);
    choose(null);
    $('text').placeholder = t('needGpu');
    return;
  }
  const names = [remembered(), ...MODELS.map(m => m.name)].filter(n => MODELS.some(m => m.name === n));
  const fits = [...names.filter(n => !tooBig(n)), ...names.filter(tooBig)];
  let first = null;
  for (const n of fits) if (!first && await held(n)) first = n;
  choose(first);
  await draw();
  if (fell) notice();
}

function notice() {
  const title = MODELS.find(m => m.name === fell).title;
  const other = chosen && chosen !== fell ? MODELS.find(m => m.name === chosen).title : MODELS.find(m => !tooBig(m.name))?.title;
  let p = $('fell');
  if (!p) { p = el('p', 'warn'); p.id = 'fell'; $('models').before(p); }
  const [key, ...args] = fellAt?.where ?? [];
  p.textContent = [t('fell', title, other), key ? t('stoppedAt', t(`at_${key}`, ...args)) : '', fellAt?.version ? t('began', fellAt.after, fellAt.version) : t('noTrail'), fellAt?.limits ? t('gpuLimits', fellAt.limits) : ''].filter(Boolean).join(document.documentElement.lang === 'en' ? ' ' : '');
}

function starters() {
  $('starters').replaceChildren(...t('starters').map(text => {
    const item = el('li');
    const b = el('button', '', text);
    b.type = 'button';
    item.append(b);
    return item;
  }));
}

onLang(() => {
  starters();
  if (fell && $('fell')) notice();
  if (navigator.gpu) { choose(chosen); draw(); }
  else { $('text').placeholder = t('needGpu'); }
  if (!busy) $('send').textContent = t('send');
  else $('send').textContent = t('stop');
});
starters();
open();
