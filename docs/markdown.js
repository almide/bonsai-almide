const el = (tag, ...children) => { const e = document.createElement(tag); e.append(...children); return e; };

const INLINE = new RegExp([
  /\\([\\`*_{}[\]()#+\-.!|~<>])/,
  /(`+)(?!`)([^]*?[^`])\2(?!`)/,
  /!?\[((?:\\.|[^\]\\])*)\]\(\s*<?([^\s)>]+)>?(?:\s+"[^"]*")?\s*\)/,
  /<(https?:\/\/[^\s>]+)>/,
  /(https?:\/\/[A-Za-z0-9\-._~:/?#@!$&'()*+,;=%]+)/,
  /\*\*\*(?=\S)([^]*?\S)\*\*\*/,
  /\*\*(?=\S)([^]*?\S)\*\*(?!\*)/,
  /(?<![\p{L}\p{N}_])__(?=\S)([^]*?\S)__(?![\p{L}\p{N}_])/,
  /\*(?=[^\s*])([^*]*?[^\s*])\*(?!\*)/,
  /(?<![\p{L}\p{N}_])_(?=[^\s_])([^_]*?[^\s_])_(?![\p{L}\p{N}_])/,
  /~~(?=\S)([^]*?\S)~~/,
  /( {2,}|\\)?\n|<br\s*\/?>/,
].map(r => r.source).join('|'), 'gu');

function link(address, children) {
  const a = el('a', ...children);
  a.href = address;
  a.target = '_blank';
  a.rel = 'noopener noreferrer';
  return a;
}

function inline(text) {
  const out = [];
  let from = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > from) out.push(text.slice(from, m.index));
    from = m.index + m[0].length;
    const [all, escaped, , code, label, address, angle, bare, both, strong, strong2, soft, soft2, struck] = m;
    if (escaped) out.push(escaped);
    else if (code !== undefined) out.push(el('code', code.replace(/\n/g, ' ').replace(/^ (.*\S.*) $/, '$1')));
    else if (address) {
      const inside = inline(label || address);
      out.push(...(/^(https?:|mailto:)/i.test(address) ? [link(address, inside)] : inside));
    } else if (angle) out.push(link(angle, [angle]));
    else if (bare) {
      let end = bare.replace(/[.,;:!?'*]+$/, '');
      if (end.endsWith(')') && !end.includes('(')) end = end.slice(0, -1);
      out.push(link(end, [end]), bare.slice(end.length));
    } else if (both) out.push(el('strong', el('em', ...inline(both))));
    else if (strong ?? strong2) out.push(el('strong', ...inline(strong ?? strong2)));
    else if (soft ?? soft2) out.push(el('em', ...inline(soft ?? soft2)));
    else if (struck) out.push(el('del', ...inline(struck)));
    else if (/\n|br/i.test(all)) out.push(el('br'));
  }
  if (from < text.length) out.push(text.slice(from));
  return out;
}

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([^`\s]*)[^`]*$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}> ?/;
const ITEM = /^( *)([-*+]|\d{1,9}[.)])(?:( +)(.*)|\s*$)/;
const DASHES = /^ {0,3}\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const indent = line => line.length - line.trimStart().length;
const cells = line => line.trim().replace(/^\|/, '').replace(/(?<!\\)\|$/, '').split(/(?<!\\)\|/).map(c => c.trim().replaceAll('\\|', '|'));
const opensTable = (lines, i) => lines[i].includes('|') && i + 1 < lines.length && DASHES.test(lines[i + 1]) && cells(lines[i]).length === cells(lines[i + 1]).length;
const opens = (lines, i) => FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) || ITEM.test(lines[i]) || opensTable(lines, i);

function list(lines, i) {
  const [, lead, mark] = lines[i].match(ITEM);
  const numbered = /\d/.test(mark);
  const base = lead.length;
  const out = el(numbered ? 'ol' : 'ul');
  if (numbered && parseInt(mark) !== 1) out.start = parseInt(mark);
  let loose = false;
  const items = [];
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (!m || RULE.test(lines[i]) || Math.abs(m[1].length - base) > 1 || /\d/.test(m[2]) !== numbered) break;
    const inside = [m[4] ?? ''];
    const depth = base + 2;
    const text = m[1].length + m[2].length + (m[3]?.length ?? 1);
    i += 1;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        const next = lines.findIndex((l, k) => k > i && l.trim());
        if (next < 0 || indent(lines[next]) < depth) break;
        inside.push('');
        i += 1;
      } else if (indent(line) >= depth) {
        inside.push(line.slice(Math.min(indent(line), text)));
        i += 1;
      } else if (inside.at(-1) && !opens(lines, i)) {
        inside.push(line.trimStart());
        i += 1;
      } else break;
    }
    items.push(inside);
    let next = i;
    while (next < lines.length && !lines[next].trim()) next += 1;
    const more = next < lines.length && lines[next].match(ITEM);
    if (next > i && more && Math.abs(more[1].length - base) <= 1 && /\d/.test(more[2]) === numbered) { loose = true; i = next; }
  }
  for (const inside of items) {
    const item = el('li');
    const task = inside[0].match(/^\[([ xX])\]\s+/);
    if (task) inside[0] = inside[0].slice(task[0].length);
    const children = blocks(inside);
    for (const child of children) {
      if (child.tagName === 'P' && !loose) item.append(...child.childNodes);
      else item.append(child);
    }
    if (task) {
      const box = el('input');
      box.type = 'checkbox';
      box.checked = task[1] !== ' ';
      box.disabled = true;
      item.className = 'task';
      item.prepend(box);
    }
    out.append(item);
  }
  return [out, i];
}

function table(lines, i) {
  const sides = cells(lines[i + 1]).map(c => c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : '');
  const row = (line, tag) => el('tr', ...sides.map((side, k) => {
    const cell = el(tag, ...inline(cells(line)[k] ?? ''));
    if (side) cell.style.textAlign = side;
    return cell;
  }));
  const head = el('thead', row(lines[i], 'th'));
  const body = el('tbody');
  for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes('|'); i++) body.append(row(lines[i], 'td'));
  const box = el('div', el('table', head, body));
  box.className = 'table';
  box.tabIndex = 0;
  return [box, i];
}

function blocks(lines) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i += 1; continue; }
    let m;
    if ((m = line.match(FENCE))) {
      const lead = indent(line);
      const close = new RegExp(`^ {0,3}${m[1][0]}{${m[1].length},}\\s*$`);
      const inside = [];
      for (i += 1; i < lines.length && !close.test(lines[i]); i++) inside.push(lines[i].slice(Math.min(indent(lines[i]), lead)));
      i += 1;
      const pre = el('pre', el('code', inside.join('\n')));
      if (m[2]) pre.dataset.language = m[2];
      pre.tabIndex = 0;
      out.push(pre);
    } else if ((m = line.match(HEADING))) {
      out.push(el(`h${Math.min(m[1].length + 2, 6)}`, ...inline(m[2])));
      i += 1;
    } else if (RULE.test(line)) {
      out.push(el('hr'));
      i += 1;
    } else if (QUOTE.test(line)) {
      const inside = [];
      while (i < lines.length && lines[i].trim() && (QUOTE.test(lines[i]) || !opens(lines, i))) inside.push(lines[i++].replace(QUOTE, ''));
      out.push(el('blockquote', ...blocks(inside)));
    } else if (ITEM.test(line)) {
      const [made, next] = list(lines, i);
      out.push(made);
      i = next;
    } else if (opensTable(lines, i)) {
      const [made, next] = table(lines, i);
      out.push(made);
      i = next;
    } else {
      const inside = [line.trimStart()];
      for (i += 1; i < lines.length && lines[i].trim() && !opens(lines, i); i++) inside.push(lines[i].trimStart());
      out.push(el('p', ...inline(inside.join('\n').trimEnd())));
    }
  }
  return out;
}

export const markdown = text => blocks(text.replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n'));
