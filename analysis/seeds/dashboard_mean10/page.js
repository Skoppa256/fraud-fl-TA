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

  // ---------------------------------------------------------------- calcs
  dash.calc('claimGroups', {
    inputs: ['claims'],
    title: 'Claims by share of seeds where they hold',
    description: 'Claims with a yes/no test, grouped by the share of seeds (with the cells needed) where they hold: at least 80%, 31-79%, at most 30%.',
    fn: (claims) => {
      const g = { tested: 0, broad: 0, mixed: 0, rare: 0, value: 0 };
      for (const c of claims) {
        const n = +c.n, h = +c.holds;
        if (!n) { g.value += 1; continue; }
        g.tested += 1;
        if (h / n >= 0.8) g.broad += 1; else if (h / n <= 0.3) g.rare += 1; else g.mixed += 1;
      }
      return [g];
    },
  });
  dash.calc('rankStats', {
    inputs: ['ranking'],
    title: 'BAF ranking agreement',
    description: 'Seeds (of the ten) whose BAF best-federated order equals the book\'s, and seeds with FT-Transformer first.',
    fn: (ranking) => {
      const seeds = ranking.filter((r) => r.seed !== 'mean');
      return [{
        same: seeds.filter((r) => r.same_as_book === true || r.same_as_book === 'true').length,
        ft_top: seeds.filter((r) => r.top === 'FT-Transformer').length,
      }];
    },
  });

  // ---------------------------------------------------------------- lead
  const leadNum = (name, field) => dash.draw(name, (b) => {
    const d = dash.data('claimGroups');
    b.textContent = d.status === 'ok' && d.data && d.data[0] ? String(d.data[0][field]) : '—';
  });
  leadNum('nBroad', 'broad');
  leadNum('nTested', 'tested');
  leadNum('nMixed', 'mixed');
  leadNum('nRare', 'rare');
  dash.onData(() => {
    const d = dash.data('claims');
    const note = document.getElementById('provisional');
    if (!note) return;
    if (d.status === 'ok') note.hidden = !d.data.some((c) => +c.n > 0 && +c.n < 10);
  });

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
  let current = select ? select.value : 'tab-4-auprc-ulb';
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

  // ---------------------------------------------------------------- biggest moves
  const moveRow = (c, fields) => {
    const tr = el('tr');
    tr.dataset.key = c.id;
    tr.append(el('td', '', capOf(c.table)));
    for (const f of fields) {
      let text = c[f];
      if (f === 'same_sign') text = `${c.same_sign} of ${c.n}`;
      if (f === 'rank42') text = `${c.rank42} of ${c.n}`;
      tr.append(el('td', ['row', 'col'].includes(f) ? '' : 'num', text == null ? '—' : String(text)));
    }
    return tr;
  };
  dash.draw('flips', (tbody) => {
    const d = dash.data('cells');
    if (d.status !== 'ok') { failRow(tbody, d, 6, 'The table data'); return; }
    const rows = d.data.filter(flipped)
      .sort((a, b) => Math.abs(+b.book - +b.mean) / (Math.abs(+b.sd) || 1) - Math.abs(+a.book - +a.mean) / (Math.abs(+a.sd) || 1));
    tbody.replaceChildren(...(rows.length ? rows.map((c) => moveRow(c, ['row', 'col', 'book_txt', 'mean_txt', 'same_sign']))
      : [(() => { const tr = el('tr'); const td = el('td', 'm10-msg', 'No change reverses direction.'); td.colSpan = 6; tr.append(td); return tr; })()]));
  });
  dash.draw('sizes', (tbody) => {
    const d = dash.data('cells');
    if (d.status !== 'ok') { failRow(tbody, d, 6, 'The table data'); return; }
    const rows = d.data.filter((c) => c.kind === 'pct' && !flipped(c))
      .sort((a, b) => Math.abs(+b.book - +b.mean) - Math.abs(+a.book - +a.mean)).slice(0, 10);
    tbody.replaceChildren(...rows.map((c) => moveRow(c, ['row', 'book_txt', 'mean_txt', 'range_txt', 'same_sign'])));
  });
  dash.draw('far', (tbody) => {
    const d = dash.data('cells');
    if (d.status !== 'ok') { failRow(tbody, d, 7, 'The table data'); return; }
    const rows = d.data.filter((c) => c.kind === 'value' && c.z != null && Math.abs(+c.z) >= 2)
      .sort((a, b) => Math.abs(+b.z) - Math.abs(+a.z));
    tbody.replaceChildren(...rows.map((c) => moveRow(c, ['row', 'col', 'book_txt', 'mean_txt', 'sd_txt', 'rank42'])));
  });

  // ---------------------------------------------------------------- best cell, drops, ranking
  dash.draw('best', (tbody) => {
    const d = dash.data('best');
    if (d.status !== 'ok') { failRow(tbody, d, 5, 'The best-cell table'); return; }
    tbody.replaceChildren(...d.data.filter((r) => r.kind !== 'dlfx_drop').map((r) => {
      const tr = el('tr');
      tr.dataset.key = r.id;
      tr.append(el('td', '', r.dataset), el('td', '', r.model), el('td', 'num', r.book_txt), el('td', 'num', r.mean_txt));
      const td = el('td', 'num');
      td.append(el('span', `m10-flag ${r.same_cell ? 'yes' : 'no'}`, `${r.agree} of 10`));
      tr.append(td);
      return tr;
    }));
  });
  dash.draw('drops', (tbody) => {
    const d = dash.data('best');
    if (d.status !== 'ok') { failRow(tbody, d, 5, 'The drop table'); return; }
    tbody.replaceChildren(...d.data.filter((r) => r.kind === 'dlfx_drop').map((r) => {
      const tr = el('tr');
      tr.dataset.key = r.id;
      tr.append(el('td', '', r.dataset), el('td', '', r.model), el('td', 'num', r.book_txt), el('td', 'num', r.mean_txt),
        el('td', 'num', SEEDS.map((s) => r[`s${s}`]).join('  ')));
      return tr;
    }));
  });
  const statNum = (name, field) => dash.draw(name, (b) => {
    const d = dash.data('rankStats');
    b.textContent = d.status === 'ok' && d.data && d.data[0] ? String(d.data[0][field]) : '—';
  });
  statNum('rankSame', 'same');
  statNum('rankTop', 'ft_top');
  dash.draw('ranking', (tbody) => {
    const d = dash.data('ranking');
    if (d.status !== 'ok') { failRow(tbody, d, 3, 'The ranking'); return; }
    const book = d.data.find((r) => r.seed === BOOK);
    const order = [...d.data.filter((r) => r.seed === BOOK), ...d.data.filter((r) => r.seed !== BOOK)];
    tbody.replaceChildren(...order.map((r) => {
      const tr = el('tr');
      tr.dataset.key = r.seed;
      tr.append(el('td', 'num', r.seed === BOOK ? '42' : r.seed === 'mean' ? 'Mean table' : r.seed));
      tr.append(el('td', '', r.order));
      const td = el('td');
      const same = r.same_as_book === true || r.same_as_book === 'true';
      td.append(el('span', `m10-flag ${same ? 'yes' : 'no'}`, same ? 'yes' : 'no'));
      tr.append(td);
      if (book && r.seed === BOOK) tr.style.fontWeight = 'var(--cds-font-weight-medium)';
      return tr;
    }));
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
})();
