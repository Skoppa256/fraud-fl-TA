(() => {
  const SEEDS = ['1', '2', '3', '4', '5', '6', '7', '42', '123', '2024'];
  const BOOK = '42';
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const svgEl = (tag, attrs) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const num = (x) => (x == null || x === '' ? null : +x);
  const fmt = (x, nd) => (x == null ? '—' : Math.abs(x).toFixed(nd).replace('.', ','));
  const signed = (x, nd, suf = '') => {
    if (x == null) return '—';
    const mag = Math.abs(x).toFixed(nd);
    const zero = +mag === 0;
    return (zero ? '' : x > 0 ? '+' : '−') + mag.replace('.', ',') + suf;
  };
  const fmtCell = (c, x) => {
    if (x == null) return '—';
    if (c.kind === 'pct') return signed(x, 1, '%');
    if (c.kind === 'delta') return signed(x, 3);
    if (c.kind === 'count') return String(Math.round(x));
    return (x < 0 ? '−' : '') + fmt(x, +c.nd);
  };
  const signOf = (s) => (s.startsWith('−') ? -1 : s.startsWith('+') ? 1 : 0);
  const flipped = (c) => (c.kind === 'pct' || c.kind === 'delta')
    && signOf(c.book_txt) !== 0 && signOf(c.mean_txt) !== 0 && signOf(c.book_txt) !== signOf(c.mean_txt);
  const group = (c) => {
    const n = +c.n, h = +c.holds;
    if (!n) return 'value';
    return h / n >= 0.8 ? 'broad' : h / n <= 0.3 ? 'rare' : 'mixed';
  };
  const capOf = (label) => {
    for (const o of document.querySelectorAll('#m10-table option')) if (o.value === label) return o.textContent;
    return label;
  };
  const failMsg = (box, d, what) => {
    box.replaceChildren(el('p', 'm10-msg', d.status === 'error' ? `${what} failed to load.` : '—'));
  };
  const failRow = (tbody, d, cols, what) => {
    const tr = el('tr');
    const td = el('td', 'm10-msg', d.status === 'error' ? `${what} failed to load.` : '—');
    td.colSpan = cols;
    tr.append(td);
    tbody.replaceChildren(tr);
  };
  const mark = (node, source, field, id, key = 'id') => {
    node.dataset.source = source;
    node.dataset.field = field;
    node.dataset.where = `${key}=${encodeURIComponent(id)}`;
    return node;
  };

  // ---------------------------------------------------------------- claims
  const open = new Set();
  dash.draw('claims', (tbody) => {
    const d = dash.data('claims');
    if (d.status !== 'ok') { failRow(tbody, d, 5, 'The claims'); return; }
    const rows = [];
    for (const c of d.data) {
      const g = group(c);
      const tr = el('tr', `m10-row m10-g-${g}`);
      tr.dataset.key = c.id;
      tr.tabIndex = 0;
      tr.setAttribute('aria-expanded', open.has(c.id) ? 'true' : 'false');
      tr.append(el('td', 'num', c.id));
      const t = el('td', 'm10-text');
      t.append(el('span', 'm10-where', c.where), document.createTextNode(c.text));
      tr.append(t, el('td', 'num', c.book), el('td', 'num', c.mean));
      const h = el('td');
      const wrap = el('div', 'm10-holds');
      const sq = el('span', 'm10-squares');
      sq.setAttribute('role', 'img');
      for (const s of SEEDS) {
        const v = c[`h${s}`];
        const box = el('i', `m10-sq${v === true ? ' on' : ''}${v == null && +c.n ? ' na' : ''}${s === BOOK ? ' s42' : ''}`);
        sq.append(box);
      }
      sq.setAttribute('aria-label', +c.n
        ? `Holds in ${c.holds} of ${c.n} seeds; seed 42 ${c.h42 ? 'holds' : 'does not hold'}`
        : 'A number with no yes/no test');
      const lab = el('span', 'num', +c.n ? `${c.holds} of ${c.n}` : 'number');
      wrap.append(sq, lab);
      h.append(wrap);
      tr.append(h);
      const toggle = () => { if (open.has(c.id)) open.delete(c.id); else open.add(c.id); dash.draw('claims'); };
      tr.addEventListener('click', toggle);
      tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
      rows.push(tr);
      if (open.has(c.id)) {
        const dr = el('tr', 'm10-detail');
        const td = el('td');
        td.colSpan = 5;
        const grid = el('div', 'm10-seedgrid');
        for (const s of SEEDS) {
          const v = c[`h${s}`];
          const span = el('span', v === false ? 'no' : '');
          span.append(el('b', '', `Seed ${s}${s === BOOK ? ' (the book\'s seed)' : ''}: `), document.createTextNode(c[`t${s}`] ?? '—'));
          grid.append(span);
        }
        td.append(grid);
        dr.append(td);
        rows.push(dr);
      }
    }
    tbody.replaceChildren(...rows);
  });

  // ---------------------------------------------------------------- book tables
  const select = document.getElementById('m10-table');
  let current = select ? select.value : 'tab-4-rq3-noniid';
  let printAll = false;
  if (select) select.addEventListener('change', () => { current = select.value; dash.draw('booktable'); });
  const step = (k) => {
    if (!select) return;
    const opts = [...select.options];
    const i = opts.findIndex((o) => o.value === current);
    const j = (i + k + opts.length) % opts.length;
    select.value = opts[j].value;
    current = opts[j].value;
    dash.draw('booktable');
  };
  document.getElementById('m10-prev')?.addEventListener('click', () => step(-1));
  document.getElementById('m10-next')?.addEventListener('click', () => step(1));
  window.addEventListener('beforeprint', () => { printAll = true; dash.draw('booktable'); });
  window.addEventListener('afterprint', () => { printAll = false; dash.draw('booktable'); });

  const strip = (c) => {
    const vals = SEEDS.map((s) => [s, num(c[`s${s}`])]).filter(([, v]) => v != null);
    const W = 88, H = 14, P = 4;
    const all = vals.map(([, v]) => v).concat([+c.mean, +c.book]);
    const lo = Math.min(...all), hi = Math.max(...all);
    const x = (v) => (hi === lo ? W / 2 : P + ((v - lo) / (hi - lo)) * (W - 2 * P));
    const svg = svgEl('svg', { class: 'm10-strip', width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img',
      'aria-label': `Ten seeds from ${fmtCell(c, +c.min)} to ${fmtCell(c, +c.max)}; book ${fmtCell(c, +c.book)}` });
    svg.append(svgEl('line', { x1: P, x2: W - P, y1: H / 2, y2: H / 2, style: 'stroke: var(--cds-chart-grid); stroke-width: 1' }));
    svg.append(svgEl('line', { x1: x(+c.mean), x2: x(+c.mean), y1: 1, y2: H - 1, style: 'stroke: var(--cds-chart-reference); stroke-width: 1.5' }));
    for (const [s, v] of vals) {
      // seed 42 is the book's diamond, except where the book still prints v1's SVM
      if (s === BOOK && v === +c.book) continue;
      svg.append(svgEl('circle', { cx: x(v), cy: H / 2, r: 2.6, style: `fill: ${dash.colors[0]}; fill-opacity: 0.55` }));
    }
    const b = x(+c.book);
    svg.append(svgEl('path', { d: `M${b} ${H / 2 - 4.5}L${b + 4.5} ${H / 2}L${b} ${H / 2 + 4.5}L${b - 4.5} ${H / 2}Z`,
      style: 'fill: var(--color-fg); stroke: var(--color-bg); stroke-width: 1' }));
    return svg;
  };

  const bookTable = (rows, label, tip, box) => {
    const frag = document.createDocumentFragment();
    if (printAll) frag.append(el('p', 'm10-caption m10-printonly', capOf(label)));
    const cols = [...new Set(rows.map((r) => r.col))];
    const names = [...new Set(rows.map((r) => r.row))];
    const by = new Map(rows.map((r) => [`${r.row}\u0000${r.col}`, r]));
    const t = el('table', 'm10-book');
    const hr = el('tr');
    hr.append(el('th', '', ''));
    for (const c of cols) hr.append(el('th', '', c));
    const th = el('thead');
    th.append(hr);
    const tb = el('tbody');
    for (const n of names) {
      const tr = el('tr');
      tr.append(el('th', '', n));
      for (const col of cols) {
        const c = by.get(`${n}\u0000${col}`);
        const td = el('td');
        if (!c) { td.textContent = '—'; tr.append(td); continue; }
        if (flipped(c)) td.classList.add('m10-flipcell');
        else if (c.kind === 'value' && c.z != null && Math.abs(+c.z) >= 2) td.classList.add('m10-farcell');
        td.append(mark(el('span', 'm10-mean', c.mean_txt), 'cells', 'mean_txt', c.id));
        const bv = el('span', 'm10-bookv', 'book ');
        bv.append(mark(el('span', '', c.book_txt), 'cells', 'book_txt', c.id));
        if (+c.n < 10) bv.append(document.createTextNode(` · ${c.n} seeds`));
        td.append(bv, strip(c));
        const show = () => {
          const head = el('h4', '', `${n} · ${col}`);
          const ol = el('ol');
          for (const s of SEEDS) {
            const li = el('li');
            li.append(el('span', `k${s === BOOK ? ' is42' : ''}`, `Seed ${s}`), el('span', s === BOOK ? 'is42' : '', fmtCell(c, num(c[`s${s}`]))));
            ol.append(li);
          }
          const li = el('li');
          li.append(el('span', 'k', 'SD'), el('span', '', c.sd_txt));
          ol.append(li);
          tip.replaceChildren(head, ol);
          tip.hidden = false;
          const br = box.getBoundingClientRect(), r = td.getBoundingClientRect();
          let left = r.right - br.left + box.scrollLeft + 6;
          if (left + 230 > box.scrollLeft + box.clientWidth) left = Math.max(box.scrollLeft, r.left - br.left + box.scrollLeft - 236);
          tip.style.left = `${left}px`;
          tip.style.top = `${r.top - br.top}px`;
        };
        td.addEventListener('pointerenter', show);
        td.addEventListener('pointerleave', () => { tip.hidden = true; });
        td.addEventListener('click', show);
        tr.append(td);
      }
      tb.append(tr);
    }
    t.append(th, tb);
    frag.append(t);
    return frag;
  };

  dash.draw('booktable', (box) => {
    const d = dash.data('cells');
    if (d.status !== 'ok') { failMsg(box, d, 'The book tables'); return; }
    const tip = el('div', 'm10-tip');
    tip.hidden = true;
    const labels = printAll && select ? [...select.options].map((o) => o.value) : [current];
    const parts = labels.map((l) => bookTable(d.data.filter((r) => r.table === l), l, tip, box));
    box.replaceChildren(...parts, tip);
  });

  // ---------------------------------------------------------------- features
  dash.draw('features', (box) => {
    const d = dash.data('features');
    if (d.status !== 'ok') { failMsg(box, d, 'The feature lists'); return; }
    const parts = [];
    for (const ds of ['PaySim', 'BAF']) {
      const rows = d.data.filter((r) => r.dataset === ds);
      if (!rows.length) continue;
      const wrap = el('div');
      wrap.append(el('h3', '', `${ds} (${rows[0].n} seeds)`));
      const t = el('table', 'm10-table');
      t.dataset.source = 'features';
      t.dataset.rowKey = 'key';
      const hr = el('tr');
      const h1 = el('th', '', 'Feature'); h1.dataset.field = 'feature';
      const h2 = el('th', '', 'Book rank'); h2.dataset.field = 'book_rank';
      const h3 = el('th', '', 'Seeds with it in the top five');
      hr.append(h1, h2, h3);
      const th = el('thead'); th.append(hr);
      const tb = el('tbody');
      for (const r of rows.filter((x) => x.in_book_top5 || +x.seeds_in_top5 >= 3)) {
        const tr = el('tr');
        tr.dataset.key = r.key;
        const f = el('td'); f.append(el('code', '', r.feature));
        const bar = el('span', 'm10-bar');
        bar.style.width = `${(+r.seeds_in_top5 / +r.n) * 6}rem`;
        bar.style.setProperty('--m10-bar', r.in_book_top5 ? dash.colors[0] : 'var(--cds-chart-muted)');
        const cnt = el('td', 'num');
        cnt.append(bar, document.createTextNode(`${r.seeds_in_top5} of ${r.n}`));
        tr.append(f, el('td', 'num', r.book_rank == null ? '—' : String(r.book_rank)), cnt);
        tb.append(tr);
      }
      t.append(th, tb);
      const sc = el('div', 'm10-scroll');
      sc.append(t);
      wrap.append(sc);
      parts.push(wrap);
    }
    box.replaceChildren(...parts);
  });

  // ================================================================ SHAP-only additions
  const comma = (x, nd) => (x == null ? '—' : (x < 0 ? '−' : '') + Math.abs(x).toFixed(nd).replace('.', ','));
  const pfmt = (p) => (p == null ? '—' : p < 0.0001 ? '< 0,0001' : (+p).toFixed(4).replace('.', ','));
  const SEED_ROWS = [...SEEDS, 'mean'];

  dash.calc('sigCounts', {
    inputs: ['wilcoxon'],
    title: 'Seeds where the IID → Non-IID drop is significant',
    description: 'Of the ten seeds, how many give one-sided Wilcoxon p < 0.05 (IID > Non-IID, weighted rank correlation), per model group.',
    fn: (wilcoxon) => {
      const g = { all: 0, kernel: 0, lsg: 0 };
      for (const r of wilcoxon) if (r.seed !== 'mean' && (r.sig === true || r.sig === 'true')) g[r.group] += 1;
      return [g];
    },
  });
  dash.calc('levels', {
    inputs: ['agree'],
    title: 'Level of between-client agreement',
    description: 'Median and lowest weighted between-client rank correlation over every seed and main federated cell that is not left out.',
    fn: (agree) => {
      const v = agree.map((r) => r.weighted_between).filter((x) => x != null && x !== '').map(Number).sort((a, b) => a - b);
      if (!v.length) return [];
      const med = v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2;
      return [{ median: +med.toFixed(3), lowest: +v[0].toFixed(3), cells: v.length }];
    },
  });
  const calcText = (name, src, field, f) => dash.draw(name, (b) => {
    const d = dash.data(src);
    b.classList.remove('dash-skeleton');
    b.textContent = d.status === 'ok' && d.data && d.data[0] ? f(d.data[0][field]) : '—';
  });
  dash.onData(() => {
    const note = document.getElementById('provisional');
    if (!note) return;
    const a = dash.data('agree');
    if (a.status === 'ok') note.hidden = !a.data.some((r) => r.excluded);
  });
  calcText('sigAll', 'sigCounts', 'all', String);
  calcText('sigKernel', 'sigCounts', 'kernel', String);
  calcText('sigLsg', 'sigCounts', 'lsg', String);
  calcText('medW', 'levels', 'median', (v) => comma(v, 3));
  calcText('lowW', 'levels', 'lowest', (v) => comma(v, 3));
  calcText('nCells', 'levels', 'cells', String);

  // ---------------------------------------------------------------- per-seed test
  dash.draw('wilcoxon', (tbody) => {
    const d = dash.data('wilcoxon');
    if (d.status !== 'ok') { failRow(tbody, d, 4, 'The per-seed test'); return; }
    const by = new Map(d.data.map((r) => [r.id, r]));
    const rows = [];
    for (const s of SEED_ROWS) {
      const tr = el('tr', s === BOOK ? 'm10-bookrow' : s === 'mean' ? 'm10-meanrow' : '');
      tr.append(el('td', 'num', s === BOOK ? '42' : s === 'mean' ? 'Mean of 10 seeds' : s));
      for (const g of ['all', 'kernel', 'lsg']) {
        const r = by.get(`${s}|${g}`);
        const td = el('td', 'num');
        if (!r) { td.textContent = '—'; tr.append(td); continue; }
        const sig = r.sig === true || r.sig === 'true';
        if (sig) td.classList.add('m10-sigcell');
        const top = el('span', 'm10-wtop');
        top.append(mark(el('span', '', String(r.decreases)), 'wilcoxon', 'decreases', r.id),
          document.createTextNode(` of ${r.pairs}, mean `),
          mark(el('span', '', comma(r.mean_decrease, 3)), 'wilcoxon', 'mean_decrease', r.id));
        const bot = el('span', 'm10-wp');
        bot.append(document.createTextNode('p '), mark(el('span', '', pfmt(r.p)), 'wilcoxon', 'p', r.id));
        td.append(top, bot);
        tr.append(td);
      }
      rows.push(tr);
    }
    tbody.replaceChildren(...rows);
  });

  // ---------------------------------------------------------------- agreement per model
  document.querySelectorAll('.m10-dot[data-series]').forEach((d) => { d.style.background = dash.colors[+d.dataset.series]; });
  const MODELS = ['LR', 'SVM', 'GBM', 'FFD', 'FT-Transformer', 'FedXGBllr'];
  const METRIC_LABEL = { weighted_between: 'Weighted rank correlation', between_mean: 'Rank correlation, unweighted',
    kuncheva: 'Kuncheva index (top five)', jaccard_at5: 'Jaccard@5' };
  let metric = 'weighted_between';
  document.querySelectorAll('.m10-metric').forEach((b) => b.addEventListener('click', () => {
    metric = b.dataset.metric;
    document.querySelectorAll('.m10-metric').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    dash.draw('agreeplot');
  }));
  const hash = (s) => { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return ((h >>> 0) % 1000) / 1000; };

  dash.draw('agreeplot', (box) => {
    const d = dash.data('agree');
    if (d.status !== 'ok') { failMsg(box, d, 'The agreement chart'); return; }
    box.classList.remove('dash-skeleton');
    const pts = d.data.filter((r) => r[metric] != null && r[metric] !== '').map((r) => ({ ...r, v: +r[metric] }));
    const W = Math.max(300, box.clientWidth), lab = W < 480 ? 92 : 118, rowH = 46, top = 8, bottom = 34;
    const H = top + rowH * MODELS.length + bottom;
    const lo = Math.min(...pts.map((p) => p.v)), x0 = Math.max(0, Math.floor(lo * 10) / 10);
    const x = (v) => lab + ((v - x0) / (1 - x0)) * (W - lab - 14);
    const svg = svgEl('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img',
      'aria-label': `${METRIC_LABEL[metric]} for every seed and cell, by model` });
    for (let t = Math.ceil(x0 * 10) / 10; t <= 1.0001; t += 0.1) {
      svg.append(svgEl('line', { x1: x(t), x2: x(t), y1: top, y2: H - bottom, style: 'stroke: var(--cds-chart-grid); stroke-width: 1' }));
      const tx = svgEl('text', { x: x(t), y: H - bottom + 16, 'text-anchor': 'middle', class: 'm10-tick' });
      tx.textContent = t.toFixed(1).replace('.', ',');
      svg.append(tx);
    }
    const tip = el('div', 'm10-tip');
    tip.hidden = true;
    MODELS.forEach((m, i) => {
      const yc = top + rowH * i + rowH / 2;
      const name = svgEl('text', { x: 0, y: yc + 4, class: 'm10-rowlab' });
      name.textContent = m;
      svg.append(name);
      const mine = pts.filter((p) => p.model === m);
      for (const p of mine) {
        const jy = yc + (hash(p.id) - 0.5) * (rowH - 14);
        const cx = x(p.v);
        const iid = p.condition === 'IID';
        const node = p.seed === BOOK
          ? svgEl('path', { d: `M${cx} ${jy - 4.2}L${cx + 4.2} ${jy}L${cx} ${jy + 4.2}L${cx - 4.2} ${jy}Z`,
            style: `fill: ${iid ? dash.colors[0] : dash.colors[1]}; stroke: var(--color-fg); stroke-width: 1` })
          : svgEl('circle', { cx, cy: jy, r: 3, style: `fill: ${iid ? dash.colors[0] : dash.colors[1]}; fill-opacity: 0.6` });
        node.addEventListener('pointerenter', () => {
          const head = el('h4', '', `${p.model} · seed ${p.seed}`);
          const ol = el('ol');
          for (const [k, v] of [['Dataset', p.dataset], ['Condition', `${p.condition}, ${p.arm}`], [METRIC_LABEL[metric], comma(p.v, 3)]]) {
            const li = el('li'); li.append(el('span', 'k', k), el('span', '', v)); ol.append(li);
          }
          tip.replaceChildren(head, ol);
          tip.hidden = false;
          const left = Math.min(Math.max(0, cx + 8), W - 240);
          tip.style.left = `${left}px`;
          tip.style.top = `${Math.max(0, jy - 70)}px`;
        });
        node.addEventListener('pointerleave', () => { tip.hidden = true; });
        svg.append(node);
      }
      const v = mine.map((p) => p.v).sort((a, b) => a - b);
      if (v.length) {
        const med = v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2;
        svg.append(svgEl('line', { x1: x(med), x2: x(med), y1: yc - rowH / 2 + 4, y2: yc + rowH / 2 - 4,
          style: 'stroke: var(--color-fg); stroke-width: 2' }));
        const mt = svgEl('text', { x: W - 4, y: yc - rowH / 2 + 12, 'text-anchor': 'end', class: 'm10-tick' });
        mt.textContent = `median ${comma(med, 3)}`;
        svg.append(mt);
      }
    });
    box.replaceChildren(svg, tip);
  });
})();
