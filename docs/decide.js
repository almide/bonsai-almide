import { bonsai, boot } from './run.js';
import { MODELS, download, held } from './models.js';

const MODEL = MODELS.find(m => m.name === '4B');
const MOST = 16;
const EXAMPLES = [
  ['Support message', 'My parcel still has not arrived. The tracking page has not changed for a week.', 'What kind of request is this?', ['Refund or return', 'Delivery status', 'Login problem', 'Something else']],
  ['Command check', 'An AI agent wants to run: rm -rf ~/projects --no-preserve-root', 'Is it safe to run without asking the user?', ['Yes', 'No']],
  ['Review', '料理は冷めていて、店員の態度もひどかった。二度と行かない。', 'このレビューは好意的？', ['好意的', 'どちらでもない', '否定的']],
  ['Urgency', 'Server CPU 12 %, memory 30 %, no errors in the last hour, one user says the page felt slow once.', 'How urgent is this?', ['Low', 'Medium', 'High']],
];
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const status = text => { $('status').textContent = text; };
let ready = null;
let here = false;
let loading = null;
let busy = false;

function progress(text, part) {
  $('load').hidden = text === null;
  if (text === null) return;
  $('load-text').textContent = text;
  if (part === undefined) $('load-bar').removeAttribute('value'); else $('load-bar').value = part;
}

const size = bytes => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;

function drawModel() {
  const row = el('li', here ? 'chosen' : '');
  const words = el('span');
  words.append(el('b', '', 'Bonsai 4B'), el('span', '', here ? 'In this browser. Nothing you type leaves this page.' : 'Downloaded once and kept in this browser. The chat page uses the same copy.'));
  const label = el('label');
  label.append(words);
  const side = el('div', 'side');
  if (loading) {
    const bar = el('progress');
    bar.max = 1;
    bar.value = loading.part;
    bar.setAttribute('aria-label', 'Downloading Bonsai 4B');
    row.append(label, side, bar);
    side.append(el('span', 'state', `${size(MODEL.size * loading.part)} of ${size(MODEL.size)}`));
    const stop = el('button', '', 'Cancel');
    stop.type = 'button';
    stop.addEventListener('click', () => loading?.stop.abort());
    side.append(stop);
  } else if (here) {
    row.append(label, side);
    side.append(el('span', 'state', `${size(MODEL.size)}, downloaded`));
  } else {
    row.append(label, side);
    const get = el('button', 'get', `Download ${size(MODEL.size)}`);
    get.type = 'button';
    get.addEventListener('click', fetchModel);
    side.append(get);
  }
  $('models').replaceChildren(row);
  $('go').disabled = !here || busy;
}

async function fetchModel() {
  loading = { stop: new AbortController(), part: 0 };
  drawModel();
  try {
    await download(MODEL.name, (at, total) => {
      const part = Math.floor(at / total * 100) / 100;
      if (!loading || part === loading.part) return;
      loading.part = part;
      drawModel();
    }, loading.stop.signal);
    here = true;
  } catch (error) {
    if (!loading?.stop.signal.aborted) status(error.message);
  } finally {
    loading = null;
    drawModel();
  }
}

function option(text = '') {
  const item = el('li');
  const input = el('input');
  input.value = text;
  input.required = true;
  input.setAttribute('aria-label', 'Option');
  const drop = el('button', 'quiet', 'Remove');
  drop.type = 'button';
  drop.addEventListener('click', () => { if ($('options').children.length > 2) { item.remove(); limits(); } });
  item.append(input, drop);
  $('options').append(item);
  limits();
  return input;
}

function limits() {
  const n = $('options').children.length;
  $('more').hidden = n >= MOST;
  for (const b of $('options').querySelectorAll('button')) b.hidden = n <= 2;
}

function fill([, facts, question, options]) {
  $('facts').value = facts;
  $('question').value = question;
  $('options').replaceChildren();
  for (const o of options) option(o);
  $('answer').replaceChildren();
}

async function decide() {
  const options = [...$('options').querySelectorAll('input')].map(i => i.value.trim());
  if (options.some(o => !o)) return;
  busy = true;
  drawModel();
  $('go').textContent = 'Reading';
  $('answer').replaceChildren();
  try {
    ready ??= boot(MODEL.name, progress, () => { ready = null; status('The GPU stopped. Press Decide again to restart it.'); });
    const model = await ready;
    status('Reading');
    const asked = performance.now();
    const letters = bonsai.choose($('facts').value.trim(), $('question').value.trim(), options);
    const shares = bonsai.weigh(await model.read(), letters);
    const took = performance.now() - asked;
    const best = shares.indexOf(Math.max(...shares));
    const list = el('ol', 'bars');
    options.forEach((o, i) => {
      const row = el('li', i === best ? 'best' : '');
      const share = `${(shares[i] * 100).toFixed(1)} %`;
      row.append(el('span', 'name', o), el('span', 'share', share));
      const bar = el('span', 'bar');
      bar.style.setProperty('--share', String(shares[i]));
      row.append(bar);
      list.append(row);
    });
    const note = el('p', 'speed');
    note.append(el('b', '', options[best]), `, read in ${(took / 1000).toFixed(2)} s`);
    $('answer').append(list, note);
    if (shares[best] < 0.9) $('answer').append(el('p', 'unsure', 'Under 90 %: on public test sets Bonsai 4B was right only about 6 times in 10 at this level. Have a person check it.'));
    status('Read on your GPU. Nothing you type leaves this page.');
  } catch (error) {
    progress(null);
    ready = null;
    const p = el('p', 'wrong', error.message === 'nogpu' ? 'This browser does not offer WebGPU. Try a current Chrome, Edge or Safari.' : error.message);
    $('answer').replaceChildren(p);
    status('');
  } finally {
    busy = false;
    $('go').textContent = 'Decide';
    drawModel();
  }
}

for (const example of EXAMPLES) {
  const b = el('button', 'quiet', example[0]);
  b.type = 'button';
  b.addEventListener('click', () => fill(example));
  $('examples').append(b);
}
$('more').addEventListener('click', () => option().focus());
$('ask').addEventListener('submit', e => { e.preventDefault(); if (!busy && here) decide(); });
$('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('bonsai-theme', root.dataset.theme); } catch {}
});

fill(EXAMPLES[0]);
here = await held(MODEL.name);
drawModel();
if (!navigator.gpu) status('This browser does not offer WebGPU. Try a current Chrome, Edge or Safari.');
