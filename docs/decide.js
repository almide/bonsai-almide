import { bonsai, boot } from './run.js';
import { MODELS, download, held, tooBig, fell, fellAt } from './models.js';
import { t, onLang } from './lang.js';

const MODEL = MODELS.find(m => m.name === (tooBig('4B') ? '2B' : '4B'));
const MOST = 16;
const KEPT = 'bonsai-decisions';
const READINGS = 3;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
let said = null;
const status = key => { said = key; $('status').textContent = key ? t(key) : ''; };
let ready = null;
let here = false;
let loading = null;
let busy = false;
let example = null;
let shown = null;
let failure = null;
const replays = new Map();

function progress(text, part) {
  $('load').hidden = text === null;
  if (text === null) return;
  $('load-text').textContent = text;
  if (part === undefined) $('load-bar').removeAttribute('value'); else $('load-bar').value = part;
}

const size = bytes => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
const hex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');
const digest = async bytes => hex(await crypto.subtle.digest('SHA-256', bytes)).slice(0, 16);
const percent = x => `${(x * 100).toFixed(1)} %`;
const whole = x => `${Math.round(x * 100)} %`;
const kept = () => { try { return JSON.parse(localStorage.getItem(KEPT)) ?? []; } catch { return []; } };
const keep = list => { try { localStorage.setItem(KEPT, JSON.stringify(list.slice(-100))); } catch {} };

function drawModel() {
  const row = el('li', here ? 'chosen' : '');
  const words = el('span');
  words.append(el('b', '', MODEL.title), el('span', '', here ? t('here4B') : t('away4B')));
  const label = el('label');
  label.append(words);
  const side = el('div', 'side');
  if (loading) {
    const bar = el('progress');
    bar.max = 1;
    bar.value = loading.part;
    bar.setAttribute('aria-label', t('downloading', MODEL.title));
    row.append(label, side, bar);
    side.append(el('span', 'state', t('of', size(MODEL.size * loading.part), size(MODEL.size))));
    const stop = el('button', '', t('cancel'));
    stop.type = 'button';
    stop.addEventListener('click', () => loading?.stop.abort());
    side.append(stop);
  } else if (here) {
    row.append(label, side);
    side.append(el('span', 'state', t('downloaded', size(MODEL.size))));
  } else {
    row.append(label, side);
    const get = el('button', 'get', t('download', size(MODEL.size)));
    get.type = 'button';
    get.addEventListener('click', fetchModel);
    side.append(get);
  }
  $('models').replaceChildren(row);
  $('go').disabled = !here || busy;
  $('go').textContent = busy ? t('readingNow') : t('decide');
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
    if (!loading?.stop.signal.aborted) $('status').textContent = error.message;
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
  input.dataset.tLabel = 'option';
  input.setAttribute('aria-label', t('option'));
  const drop = el('button', 'quiet', t('remove'));
  drop.type = 'button';
  drop.dataset.t = 'remove';
  drop.addEventListener('click', () => { if ($('options').children.length > 2) { item.remove(); limits(); example = null; } });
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

function fill(k) {
  const [, facts, question, options] = t('examples')[k];
  $('facts').value = facts;
  $('question').value = question;
  $('options').replaceChildren();
  for (const o of options) option(o);
  example = k;
  shown = null;
  failure = null;
  drawAnswer();
}

function examples() {
  const buttons = t('examples').map(([name], k) => {
    const b = el('button', 'quiet', name);
    b.type = 'button';
    b.addEventListener('click', () => fill(k));
    return b;
  });
  $('examples').replaceChildren(t('try'), ...buttons);
}

async function start() {
  ready ??= boot(MODEL.name, progress, () => { ready = null; status('lostDecide'); });
  return ready;
}

async function reading(model, facts, question, options) {
  const asked = performance.now();
  const letters = bonsai.choose(facts, question, options);
  const shares = bonsai.weigh(await model.read(), letters);
  return { shares, took: performance.now() - asked, result: await digest(new Float64Array(shares).buffer) };
}

const fingerprint = (facts, question, options) => digest(new TextEncoder().encode(JSON.stringify({ model: MODEL.name, facts, question, options })));

function fact(title, text, mark) {
  const item = el('li', mark);
  item.append(el('b', '', title), el('span', '', text));
  return item;
}

function drawAnswer() {
  if (failure) {
    $('answer').replaceChildren(el('p', 'wrong', failure === 'nogpu' ? t('nogpu') : failure));
    return;
  }
  if (!shown) { $('answer').replaceChildren(); return; }
  const { options, shares, rule, took, input, result, results } = shown;
  const best = shares.indexOf(Math.max(...shares));
  const own = shares[best] >= rule;
  const box = el('div', own ? 'verdict own' : 'verdict ask');
  box.append(el('span', 'what', own ? t('decided') : t('askPerson')), el('b', '', options[best]), el('span', 'sure', own ? t('sure', percent(shares[best])) : t('under', percent(shares[best]), whole(rule))));
  const list = el('ol', 'bars');
  options.forEach((o, i) => {
    const row = el('li', i === best ? 'best' : '');
    const bar = el('span', 'bar');
    bar.style.setProperty('--share', String(shares[i]));
    row.append(el('span', 'name', o), el('span', 'share', percent(shares[i])), bar);
    list.append(row);
  });
  const alike = results.filter(r => r === result).length;
  const done = results.length === READINGS;
  const same = done
    ? fact(t('same'), alike === READINGS ? t('identical', READINGS) : t('matched', alike, READINGS), alike === READINGS ? 'held' : 'broke')
    : fact(t('same'), results.length === 1 ? t('again', READINGS - 1) : t('againAt', results.length - 1, READINGS - 1));
  const proof = el('ul', 'proof');
  proof.append(same, fact(t('once'), t('onceText', (took / 1000).toFixed(2), options.length)), fact(t('print'), t('printText', input, result)));
  $('answer').replaceChildren(box, list, proof);
}

async function decide() {
  const facts = $('facts').value.trim();
  const question = $('question').value.trim();
  const options = [...$('options').querySelectorAll('input')].map(i => i.value.trim());
  if (options.some(o => !o)) return;
  const rule = Number($('rule').value);
  busy = true;
  shown = null;
  failure = null;
  drawAnswer();
  drawModel();
  try {
    const model = await start();
    status('readingNow');
    const first = await reading(model, facts, question, options);
    const input = await fingerprint(facts, question, options);
    shown = { options, shares: first.shares, rule, took: first.took, input, result: first.result, results: [first.result] };
    drawAnswer();
    for (let k = 1; k < READINGS; k++) {
      shown.results.push((await reading(model, facts, question, options)).result);
      drawAnswer();
    }
    const best = first.shares.indexOf(Math.max(...first.shares));
    const list = kept();
    list.push({ when: new Date().toISOString(), model: MODEL.name, facts, question, options, rule, decision: options[best], sure: first.shares[best], own: first.shares[best] >= rule, input, result: first.result, shares: first.shares });
    keep(list);
    draw();
    status('readOnGpu');
  } catch (error) {
    failed(error);
  } finally {
    busy = false;
    drawModel();
  }
}

function failed(error) {
  progress(null);
  ready = null;
  shown = null;
  failure = error.message;
  drawAnswer();
  status(null);
}

async function replay(entry) {
  if (busy || !here) return;
  busy = true;
  drawModel();
  replays.set(entry.when, { reading: true });
  draw();
  try {
    const model = await start();
    const again = await reading(model, entry.facts, entry.question, entry.options);
    const input = await fingerprint(entry.facts, entry.question, entry.options);
    replays.set(entry.when, { held: again.result === entry.result && input === entry.input, result: again.result });
  } catch (error) {
    replays.delete(entry.when);
    failed(error);
  } finally {
    busy = false;
    drawModel();
    draw();
  }
}

function draw() {
  const list = kept();
  $('record').hidden = list.length === 0;
  const rows = list.slice().reverse().map(entry => {
    const row = el('tr');
    const again = el('button', 'quiet', t('replay'));
    again.type = 'button';
    again.addEventListener('click', () => replay(entry));
    const go = el('td');
    go.append(again);
    row.append(
      el('td', 'when', new Date(entry.when).toLocaleString(document.documentElement.lang, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })),
      el('td', 'asked', entry.question),
      el('td', '', entry.decision),
      el('td', 'num', percent(entry.sure)),
      el('td', entry.own ? 'own' : 'ask', entry.own ? t('decided') : t('askPerson')),
      el('td', 'print', entry.result),
      go,
    );
    const seen = replays.get(entry.when);
    const check = el('td', seen && !seen.reading ? (seen.held ? 'held' : 'broke') : '', seen ? (seen.reading ? t('readingNow') : seen.held ? t('sameResult') : t('changed', seen.result)) : '');
    check.colSpan = 7;
    const line = el('tr', 'check');
    line.append(check);
    return [row, line];
  });
  $('log').replaceChildren(...rows.flat());
}

$('save').addEventListener('click', () => {
  const link = el('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(kept(), null, 2)], { type: 'application/json' }));
  link.download = 'bonsai-decisions.json';
  link.click();
  URL.revokeObjectURL(link.href);
});
$('clear').addEventListener('click', () => { keep([]); replays.clear(); draw(); });
$('more').addEventListener('click', () => { example = null; option().focus(); });
$('ask').addEventListener('input', e => { if (e.target.id !== 'rule') example = null; });
$('ask').addEventListener('submit', e => { e.preventDefault(); if (!busy && here) decide(); });
$('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('bonsai-theme', root.dataset.theme); } catch {}
});
function notice() {
  if (!fell) return;
  const title = MODELS.find(m => m.name === fell).title;
  const other = MODEL.name !== fell ? MODEL.title : null;
  const [key, ...args] = fellAt?.where ?? [];
  let p = $('fell');
  if (!p) { p = el('p', 'warn'); p.id = 'fell'; $('models').before(p); }
  p.textContent = [t('fell', title, other), key ? t('stoppedAt', t(`at_${key}`, ...args)) : '', fellAt?.version ? t('began', fellAt.after, fellAt.version) : t('noTrail'), fellAt?.limits ? t('gpuLimits', fellAt.limits) : ''].filter(Boolean).join(document.documentElement.lang === 'en' ? ' ' : '');
}

function caution() {
  if (MODEL.name === '4B') return;
  const p = document.querySelector('.measured');
  p.dataset.t = 'small';
  p.textContent = t('small');
  p.classList.add('warn');
}

onLang(() => {
  notice();
  examples();
  if (example !== null && !shown && !busy) fill(example);
  drawModel();
  drawAnswer();
  draw();
  if (said) status(said);
});

caution();
notice();
examples();
fill(0);
draw();
here = await held(MODEL.name);
drawModel();
if (!navigator.gpu) { failure = 'nogpu'; drawAnswer(); }
