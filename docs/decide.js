import { bonsai, boot } from './run.js?v=30d13db3a0';
import { MODELS, download, held, tooBig, fell, stopText } from './models.js?v=30d13db3a0';
import { t, onLang } from './lang.js?v=30d13db3a0';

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
let method = 'choice';
let example = null;
let shown = null;
let failure = null;
let warm = false;
let work = null;
let fresh = false;
const replays = new Map();

function progress(text, part) {
  if (work) { work.text = text; work.part = part; drawWork(); }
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
const top = xs => xs.indexOf(Math.max(...xs));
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
    const stop = el('button', 'link', t('cancel'));
    stop.type = 'button';
    stop.addEventListener('click', () => loading?.stop.abort());
    side.append(stop);
  } else if (here) {
    row.append(label, side);
    side.append(el('span', 'state', t('downloaded', size(MODEL.size))));
  } else {
    row.append(label, side);
    const get = el('button', 'btn btn-primary', t('download', size(MODEL.size)));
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
  const input = el('input', 'field');
  input.value = text;
  input.required = method !== 'yesno';
  input.dataset.tLabel = method === 'score' ? 'level' : 'option';
  input.setAttribute('aria-label', t(input.dataset.tLabel));
  const drop = el('button', 'link', t('remove'));
  drop.type = 'button';
  drop.dataset.t = 'remove';
  drop.addEventListener('click', () => { if ($('options').children.length > 2) { item.remove(); limits(); example = null; marks(); } });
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

function shape() {
  const yesno = method === 'yesno';
  $('choices').hidden = yesno;
  $('yesno').hidden = !yesno;
  $('choices').classList.toggle('score', method === 'score');
  $('choices-title').dataset.t = method === 'score' ? 'levels' : 'options';
  $('choices-title').textContent = t($('choices-title').dataset.t);
  $('more').dataset.t = method === 'score' ? 'moreLevel' : 'more';
  $('more').textContent = t($('more').dataset.t);
  for (const input of $('options').querySelectorAll('input')) {
    input.required = !yesno;
    input.dataset.tLabel = method === 'score' ? 'level' : 'option';
    input.setAttribute('aria-label', t(input.dataset.tLabel));
  }
  for (const b of $('methods').querySelectorAll('[data-method]')) b.setAttribute('aria-selected', String(b.dataset.method === method));
  $('method-text').textContent = t(`m_${method}Text`);
}

const ofMethod = m => t('examples').map((e, k) => [e, k]).filter(([e]) => e[0] === m);

function fill(k) {
  const [m, , facts, question, options] = t('examples')[k];
  method = m;
  $('facts').value = facts;
  $('question').value = question;
  $('options').replaceChildren();
  for (const o of options ?? ['', '']) option(o);
  example = k;
  shown = null;
  failure = null;
  shape();
  examples();
  drawAnswer();
}

function marks() {
  for (const b of $('examples').querySelectorAll('button')) b.setAttribute('aria-pressed', String(Number(b.dataset.k) === example));
}

function examples() {
  $('examples').replaceChildren(...ofMethod(method).map(([[, name], k]) => {
    const item = el('li');
    const b = el('button', 'chip', name);
    b.type = 'button';
    b.dataset.k = String(k);
    b.addEventListener('click', () => fill(k));
    item.append(b);
    return item;
  }));
  marks();
}

function pick(m) {
  if (m === method) return;
  if (example !== null || !$('facts').value.trim()) { fill(ofMethod(m)[0][1]); return; }
  method = m;
  if (m !== 'yesno' && $('options').children.length < 2) { $('options').replaceChildren(); option(); option(); }
  shown = null;
  shape();
  examples();
  drawAnswer();
}

async function start() {
  ready ??= boot(MODEL.name, progress, () => { ready = null; warm = false; status('lostDecide'); }).then(model => { warm = true; return model; });
  return ready;
}

function drawWork() {
  const box = $('work');
  box.hidden = !work;
  if (!work) { box.replaceChildren(); return; }
  const { steps, at, text, part } = work;
  const inner = steps[at] === 'load' && typeof part === 'number' ? part : 0.5;
  const bar = el('progress');
  bar.max = 1;
  bar.value = Math.min(1, (at + inner) / steps.length);
  const list = el('ol', 'steps');
  steps.forEach((key, i) => {
    const item = el('li', i < at ? 'done' : i === at ? 'now' : '');
    if (i === at) item.append(el('span', 'spin'));
    item.append(t(`w_${key}`));
    list.append(item);
  });
  box.replaceChildren(bar, list);
  if (steps[at] === 'load' && text) box.append(el('p', 'muted num', text));
}

function advance() {
  if (!work) return;
  work.at += 1;
  work.text = null;
  work.part = undefined;
  drawWork();
}

async function reading(model, facts, question, options) {
  const asked = performance.now();
  const letters = bonsai.choose(facts, question, options);
  const shares = bonsai.weigh(await model.read(), letters);
  return { shares, took: performance.now() - asked, result: await digest(new Float64Array(shares).buffer) };
}

const fingerprint = (facts, question, options) => digest(new TextEncoder().encode(JSON.stringify({ model: MODEL.name, facts, question, options })));

const asked = (m, question) => m === 'score' ? question + t('scoreSuffix') : question;
const choices = m => m === 'yesno' ? [t('yes'), t('no')] : [...$('options').querySelectorAll('input')].map(i => i.value.trim());

function fact(title, text, mark) {
  const item = el('li', mark);
  item.append(el('b', '', title), el('span', '', text));
  return item;
}

function bars(options, shares, best) {
  const list = el('ol', 'bars');
  options.forEach((o, i) => {
    const row = el('li', i === best ? 'best' : '');
    const meter = el('span', 'meter');
    meter.style.setProperty('--share', String(shares[i]));
    row.append(el('span', 'name', o), el('span', 'share', percent(shares[i])), meter);
    list.append(row);
  });
  return list;
}

function gauge(p, rule) {
  const box = el('div', 'gauge');
  const track = el('div', 'track');
  track.style.setProperty('--lo', String(1 - rule));
  track.style.setProperty('--hi', String(rule));
  const dot = el('span', 'dot');
  dot.style.setProperty('--p', String(1 - p));
  track.append(dot);
  const ends = el('div', 'ends');
  ends.append(el('span', '', `${t('yes')} 100 %`), el('span', '', t('band', whole(1 - rule), whole(rule))), el('span', '', `${t('no')} 100 %`));
  box.append(el('b', 'num', t('pYes', percent(p))), track, ends);
  return box;
}

function scale(options, shares, best) {
  const box = el('div', 'scale');
  const list = el('ol');
  options.forEach((o, i) => {
    const item = el('li', i === best ? 'best' : '');
    const col = el('span', 'col');
    const bar = el('i');
    bar.style.setProperty('--share', String(shares[i]));
    col.append(bar);
    item.append(el('span', 'num', percent(shares[i])), col, el('span', '', o));
    list.append(item);
  });
  const at = shares.reduce((sum, p, i) => sum + p * i, 0);
  box.append(list, el('p', 'exp num', t('expected', (at + 1).toFixed(2))));
  return box;
}

function view(name) {
  for (const b of $('views').querySelectorAll('[data-view]')) b.setAttribute('aria-selected', String(b.dataset.view === name));
  for (const v of document.querySelectorAll('.view')) v.hidden = v.dataset.view !== name;
}

function drawAnswer() {
  $('answer-empty').hidden = Boolean(shown || failure || work);
  if (failure) {
    $('answer').replaceChildren(el('p', 'wrong', failure === 'nogpu' ? t('nogpu') : failure));
    return;
  }
  if (!shown) { $('answer').replaceChildren(); return; }
  const { kind, options, shares, rule, took, input, result, results, order } = shown;
  const best = top(shares);
  const steady = !order || order.held !== false;
  const own = shares[best] >= rule && steady;
  const pending = busy && (shown.order ? shown.order.held === undefined : false);
  const box = el('div', pending ? 'verdict pending' : own ? 'verdict own' : 'verdict ask');
  const why = !steady ? t('orderBroke', order.moved) : own ? t('sure', percent(shares[best])) : t('under', percent(shares[best]), whole(rule));
  box.append(el('span', 'what', pending ? t('checking') : own ? t('decided') : t('askPerson')), el('b', '', options[best]), el('span', 'sure', why));
  const view = kind === 'yesno' ? gauge(shares[0], rule) : kind === 'score' ? scale(options, shares, best) : bars(options, shares, best);
  const alike = results.filter(r => r === result).length;
  const done = results.length === READINGS;
  const proof = el('ul', 'proof');
  proof.append(done
    ? fact(t('same'), alike === READINGS ? t('identical', READINGS) : t('matched', alike, READINGS), alike === READINGS ? 'held' : 'broke')
    : fact(t('same'), results.length === 1 ? t('again', READINGS - 1) : t('againAt', results.length - 1, READINGS - 1)));
  if (order) proof.append(order.held === undefined ? fact(t('orderTitle'), t('orderReading')) : fact(t('orderTitle'), order.held ? t('orderHeld', order.moved) : t('orderBroke', order.moved), order.held ? 'held' : 'broke'));
  proof.append(fact(t('once'), t('onceText', (took / 1000).toFixed(2), options.length)));
  const print = fact(t('print'), t('printText', input, result));
  print.classList.add('mono');
  proof.append(print);
  $('answer').classList.toggle('fresh', fresh);
  fresh = false;
  $('answer').replaceChildren(box, view, proof);
}

async function decide() {
  const kind = method;
  const facts = $('facts').value.trim();
  const question = asked(kind, $('question').value.trim());
  const options = choices(kind);
  if (options.some(o => !o)) return;
  const rule = Number($('rule').value);
  const both = $('orders').checked;
  busy = true;
  shown = null;
  failure = null;
  work = { steps: [...(warm ? [] : ['load']), 'first', ...(both ? ['order'] : []), 'again'], at: 0, text: null, part: undefined };
  drawWork();
  view('answer');
  if (matchMedia('(max-width: 899px)').matches) document.querySelector('.side-pane').scrollIntoView({ behavior: 'smooth' });
  drawAnswer();
  drawModel();
  try {
    const model = await start();
    if (work.steps[0] === 'load') advance();
    status('readingNow');
    const first = await reading(model, facts, question, options);
    advance();
    const input = await fingerprint(facts, question, options);
    fresh = true;
    shown = { kind, options, shares: first.shares, rule, took: first.took, input, result: first.result, results: [first.result], order: both ? {} : null };
    drawAnswer();
    if (both) {
      const back = (await reading(model, facts, question, options.slice().reverse())).shares.slice().reverse();
      const moved = Math.max(...first.shares.map((p, i) => Math.abs(p - back[i])));
      shown.order = { held: top(back) === top(first.shares), moved: (moved * 100).toFixed(1) };
      shown.shares = first.shares.map((p, i) => (p + back[i]) / 2);
      drawAnswer();
      advance();
    }
    for (let k = 1; k < READINGS; k++) {
      shown.results.push((await reading(model, facts, question, options)).result);
      drawAnswer();
    }
    advance();
    const best = top(shown.shares);
    const own = shown.shares[best] >= rule && shown.order?.held !== false;
    const list = kept();
    list.push({ when: new Date().toISOString(), model: MODEL.name, method: kind, facts, question, options, rule, decision: options[best], sure: shown.shares[best], own, input, result: first.result, shares: shown.shares, order: shown.order });
    keep(list);
    draw();
    status('readOnGpu');
  } catch (error) {
    failed(error);
  } finally {
    busy = false;
    work = null;
    drawWork();
    drawAnswer();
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
  $('record-empty').hidden = list.length > 0;
  for (const e of $('record').querySelectorAll('.scroll, .tools')) e.hidden = list.length === 0;
  $('count').textContent = list.length ? String(list.length) : '';
  const rows = list.slice().reverse().map(entry => {
    const row = el('tr');
    const again = el('button', 'link', t('replay'));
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
$('more').addEventListener('click', () => { example = null; marks(); option().focus(); });
$('methods').addEventListener('click', e => { const b = e.target.closest('[data-method]'); if (b) pick(b.dataset.method); });
$('views').addEventListener('click', e => { const b = e.target.closest('[data-view]'); if (b) view(b.dataset.view); });
$('ask').addEventListener('input', e => { if (['facts', 'question'].includes(e.target.id) || e.target.closest('#options')) { example = null; marks(); } });
$('ask').addEventListener('submit', e => { e.preventDefault(); if (!busy && here) decide(); });
$('theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('bonsai-theme', root.dataset.theme); } catch {}
});

function notice() {
  const name = fell ?? (tooBig(MODEL.name) ? MODEL.name : null);
  if (!name) return;
  const title = MODELS.find(m => m.name === name).title;
  const other = MODEL.name !== name ? MODEL.title : null;
  let p = $('fell');
  if (!p) { p = el('p', 'warn'); p.id = 'fell'; $('models').before(p); }
  p.textContent = [fell ? t('fell', title, other) : `${title}: ${t('tooBigNote')}`, stopText(name)].join(document.documentElement.lang === 'en' ? ' ' : '');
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
  if (example !== null && !shown && !busy) fill(example);
  else { shape(); examples(); }
  drawModel();
  drawAnswer();
  draw();
  if (said) status(said);
});

caution();
notice();
fill(0);
draw();
here = await held(MODEL.name);
drawModel();
if (!navigator.gpu) { failure = 'nogpu'; drawAnswer(); }
else if (here && !fell) {
  const prepare = () => {
    if (ready || busy) return;
    status('warming');
    start().then(() => { if (!busy && said === 'warming') status(null); }, () => { ready = null; progress(null); if (said === 'warming') status(null); });
  };
  (window.requestIdleCallback ?? (f => setTimeout(f, 300)))(prepare);
}
