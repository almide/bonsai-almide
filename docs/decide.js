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

const KEPT = 'bonsai-decisions';
const READINGS = 3;
const hex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');
const digest = async bytes => hex(await crypto.subtle.digest('SHA-256', bytes)).slice(0, 16);
const percent = x => `${(x * 100).toFixed(1)} %`;
const kept = () => { try { return JSON.parse(localStorage.getItem(KEPT)) ?? []; } catch { return []; } };
const keep = list => { try { localStorage.setItem(KEPT, JSON.stringify(list.slice(-100))); } catch {} };

async function start() {
  ready ??= boot(MODEL.name, progress, () => { ready = null; status('The GPU stopped. Press Decide again to restart it.'); });
  return ready;
}

async function reading(model, facts, question, options) {
  const asked = performance.now();
  const letters = bonsai.choose(facts, question, options);
  const shares = bonsai.weigh(await model.read(), letters);
  return { shares, took: performance.now() - asked, result: await digest(new Float64Array(shares).buffer) };
}

const fingerprint = (facts, question, options) => digest(new TextEncoder().encode(JSON.stringify({ model: MODEL.name, facts, question, options })));

function fact(title, text) {
  const item = el('li');
  const words = el('span', '', text);
  item.append(el('b', '', title), words);
  return [item, words];
}

function verdict(options, shares, rule) {
  const best = shares.indexOf(Math.max(...shares));
  const own = shares[best] >= rule;
  const box = el('div', own ? 'verdict own' : 'verdict ask');
  box.append(el('span', 'what', own ? 'Decided' : 'Ask a person'), el('b', '', options[best]), el('span', 'sure', `${percent(shares[best])} sure${own ? '' : `, under the ${percent(rule).replace('.0 ', ' ')} rule`}`));
  const list = el('ol', 'bars');
  options.forEach((o, i) => {
    const row = el('li', i === best ? 'best' : '');
    const bar = el('span', 'bar');
    bar.style.setProperty('--share', String(shares[i]));
    row.append(el('span', 'name', o), el('span', 'share', percent(shares[i])), bar);
    list.append(row);
  });
  return { best, own, box, list };
}

async function decide() {
  const facts = $('facts').value.trim();
  const question = $('question').value.trim();
  const options = [...$('options').querySelectorAll('input')].map(i => i.value.trim());
  if (options.some(o => !o)) return;
  const rule = Number($('rule').value);
  busy = true;
  drawModel();
  $('go').textContent = 'Reading';
  $('answer').replaceChildren();
  try {
    const model = await start();
    status('Reading');
    const first = await reading(model, facts, question, options);
    const input = await fingerprint(facts, question, options);
    const { best, own, box, list } = verdict(options, first.shares, rule);
    const proof = el('ul', 'proof');
    const [same, sameText] = fact('The same every time', `Reading it again, ${READINGS - 1} more times`);
    const [once] = fact('One reading, nothing written', `${(first.took / 1000).toFixed(2)} s on your GPU. The answer can only be one of your ${options.length} options.`);
    const [receipt] = fact('Fingerprint', `input ${input} → result ${first.result}`);
    proof.append(same, once, receipt);
    $('answer').append(box, list, proof);
    const results = [first.result];
    for (let k = 1; k < READINGS; k++) {
      results.push((await reading(model, facts, question, options)).result);
      sameText.textContent = `Reading it again, ${k} of ${READINGS - 1}`;
    }
    const alike = results.filter(r => r === first.result).length;
    same.classList.add(alike === READINGS ? 'held' : 'broke');
    sameText.textContent = alike === READINGS ? `${READINGS} readings, ${READINGS} identical results, to the last bit` : `${alike} of ${READINGS} readings matched the first`;
    const list2 = kept();
    list2.push({ when: new Date().toISOString(), facts, question, options, rule, decision: options[best], sure: first.shares[best], own, input, result: first.result, shares: first.shares });
    keep(list2);
    draw();
    status('Read on your GPU. Nothing you type leaves this page.');
  } catch (error) {
    failed(error);
  } finally {
    busy = false;
    $('go').textContent = 'Decide';
    drawModel();
  }
}

function failed(error) {
  progress(null);
  ready = null;
  const p = el('p', 'wrong', error.message === 'nogpu' ? 'This browser does not offer WebGPU. Try a current Chrome, Edge or Safari.' : error.message);
  $('answer').replaceChildren(p);
  status('');
}

async function replay(entry, cell) {
  if (busy || !here) return;
  busy = true;
  drawModel();
  cell.textContent = 'Reading';
  try {
    const model = await start();
    const again = await reading(model, entry.facts, entry.question, entry.options);
    const input = await fingerprint(entry.facts, entry.question, entry.options);
    const held = again.result === entry.result && input === entry.input;
    cell.textContent = held ? 'Same result' : `Changed: ${again.result}`;
    cell.className = held ? 'held' : 'broke';
  } catch (error) {
    cell.textContent = '';
    failed(error);
  } finally {
    busy = false;
    drawModel();
  }
}

function draw() {
  const list = kept();
  $('record').hidden = list.length === 0;
  const rows = list.slice().reverse().map(entry => {
    const row = el('tr');
    const when = new Date(entry.when);
    const check = el('td', '');
    const again = el('button', 'quiet', 'Replay');
    again.type = 'button';
    again.addEventListener('click', () => replay(entry, check));
    const go = el('td');
    go.append(again);
    row.append(
      el('td', 'when', when.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })),
      el('td', 'asked', entry.question),
      el('td', '', entry.decision),
      el('td', 'num', percent(entry.sure)),
      el('td', entry.own ? 'own' : 'ask', entry.own ? 'Decided' : 'Ask a person'),
      el('td', 'print', entry.result),
      go,
    );
    const line = el('tr', 'check');
    check.colSpan = 7;
    line.append(check);
    return [row, line];
  });
  $('log').replaceChildren(...rows.flat());
}

for (const example of EXAMPLES) {
  const b = el('button', 'quiet', example[0]);
  b.type = 'button';
  b.addEventListener('click', () => fill(example));
  $('examples').append(b);
}
$('save').addEventListener('click', () => {
  const link = el('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(kept(), null, 2)], { type: 'application/json' }));
  link.download = 'bonsai-decisions.json';
  link.click();
  URL.revokeObjectURL(link.href);
});
$('clear').addEventListener('click', () => { keep([]); draw(); });
$('more').addEventListener('click', () => option().focus());
$('ask').addEventListener('submit', e => { e.preventDefault(); if (!busy && here) decide(); });
$('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('bonsai-theme', root.dataset.theme); } catch {}
});

fill(EXAMPLES[0]);
draw();
here = await held(MODEL.name);
drawModel();
if (!navigator.gpu) status('This browser does not offer WebGPU. Try a current Chrome, Edge or Safari.');
