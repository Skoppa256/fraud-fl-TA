const DS = {baf: 'BAF', creditcard: 'ULB', paysim: 'PaySim'};
const PAR = [
  {id: 'best_model', name: 'Best-model selection', models: ['gbm']},
  {id: 'tree_ensemble', name: 'Tree ensemble', models: ['fedxgbllr']},
  {id: 'fedavg', name: 'FedAvg', models: ['lr', 'svm']},
  {id: 'acc_weighted', name: 'Accuracy-weighted FedAvg', models: ['ffd', 'bert_fraud']}];
const MODELS = PAR.flatMap((p) => p.models);
const NAME = {gbm: 'GBM', fedxgbllr: 'FedXGBllr', xgb: 'XGBoost', lr: 'LR', svm: 'SVM', ffd: 'FFD', bert_fraud: 'FT-Transformer'};
const COND = {centralized: 'centralized', iid: 'IID', noniid: 'Non-IID'};
const ARM = {none: 'without SMOTE', smote: 'with SMOTE'};
const METRIC = {test_auprc: 'AUPRC', test_recall_at_fpr: 'Recall at 5% FPR', test_f1: 'F1', test_precision: 'Precision', test_recall: 'Recall', test_brier: 'Brier score', test_cal_slope: 'Calibration slope', test_cal_intercept: 'Calibration intercept', best_val_auprc: 'Best validation AUPRC'};
const PM = {amp_max: 'Largest amplification', synth_frac_max: 'Largest synthetic share of frauds', min_n_minority: 'Fewest frauds on a client', min_epv: 'Fewest frauds per feature', synth_per_pair_max: 'Synthetic frauds per real pair', amp_size_weighted: 'Synthetic share, weighted by size', n_share_starved: 'Data share on amplified clients', fraud_rate_sd: 'Fraud rate SD', fraud_rate_cv: 'Fraud rate CV', n_minority_sd: 'Fraud count SD', n_minority_gini: 'Fraud count Gini', js_mean: 'Jensen–Shannon divergence', size_sd: 'Client size SD', size_cv: 'Client size CV'};
const LOGX = new Set(['amp_max', 'synth_per_pair_max', 'js_mean', 'min_n_minority', 'min_epv']);
const DEFAULTS = {dataset: 'baf', condition: 'noniid', smote: 'smote', metric: 'test_auprc', unit: 'rel', heat: 'dev', smcond: 'noniid', pcond: 'noniid', psort: 'seed', pmetric: 'amp_max', outcome: 'smote_noniid', tmodel: 'ffd'};
const st = () => ({...DEFAULTS, ...Object.fromEntries(Object.entries(dash.params() || {}).filter(([, v]) => v != null))});

/* ---------- controls ---------- */
document.querySelectorAll('.ts [data-param]').forEach((s) => s.addEventListener('change', () => dash.setParams({[s.dataset.param]: s.value})));
dash.onData(() => { const p = st(); document.querySelectorAll('.ts [data-param]').forEach((s) => { if (p[s.dataset.param] != null && s.value !== p[s.dataset.param]) s.value = p[s.dataset.param]; }); });

/* ---------- small helpers ---------- */
const E = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter((k) => k != null)); return e; };
const minus = (s) => String(s).replace('-', '−');
const num = (v, d = 3) => v == null || !isFinite(v) ? '—' : minus(v.toFixed(d));
const signed = (v, d) => (Number(v.toFixed(d)) === 0 ? (0).toFixed(d) : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(d));
const chg = (v, u) => v == null ? '—' : u === 'rel' ? signed(v, 1) + '%' : signed(v, u === 'log' ? 2 : 3);
const pv = (p) => p == null ? '—' : p < 0.001 ? '< 0.001' : p.toFixed(3);
const int = (v) => d3.format(',')(Math.round(v));
const times = (v) => v >= 100 ? int(v) + '×' : v >= 10 ? v.toFixed(0) + '×' : v.toFixed(1) + '×';
const list = (a) => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
const ord = (n) => n + (n % 100 > 3 && n % 100 < 21 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');
const draw = (name, ids, fn) => dash.draw(name, (el) => {
  const got = ids.map((i) => dash.data(i));
  if (got.some((g) => g.status !== 'ok')) {
    const failed = got.some((g) => g.status === 'error' || g.status === 'missing');
    if (failed) el.replaceChildren('This part could not load its data.'); else el.replaceChildren(...(el.tagName === 'DIV' ? [] : ['—']));
    return;
  }
  fn(el, st(), ...got.map((g) => g.data));
});
const say = (name, ids, fn) => draw(name, ids, (el, ...a) => { el.textContent = fn(...a) || ''; });
const sw = (m) => { const i = E('i', 'sw'); i.style.background = `var(--m-${m})`; return i; };

/* ---------- results lookup ---------- */
const memo = new WeakMap();
function idx(rows) {
  if (memo.has(rows)) return memo.get(rows);
  const map = new Map(rows.map((r) => [[r.seed, r.dataset, r.model, r.condition, r.smote].join('|'), r]));
  const seeds = [...new Set(rows.map((r) => r.seed))].sort((a, b) => a - b);
  const o = {map, seeds};
  memo.set(rows, o);
  return o;
}
const mm = (m, c) => m === 'fedxgbllr' && c === 'centralized' ? 'xgb' : m;
const row = (I, s, d, m, c, a) => I.map.get([s, d, mm(m, c), c, a].join('|'));
const val = (I, s, d, m, c, a, k) => { const r = row(I, s, d, m, c, a); return r && r.status === 'ok' && r[k] != null ? r[k] : null; };
const EFF = {smote_noniid: [['noniid', 'none'], ['noniid', 'smote']], smote_iid: [['iid', 'none'], ['iid', 'smote']], noniid_none: [['iid', 'none'], ['noniid', 'none']], noniid_smote: [['iid', 'smote'], ['noniid', 'smote']]};
const OUT = {smote_noniid: 'adding SMOTE on Non-IID', noniid_none: 'IID to Non-IID without SMOTE', noniid_smote: 'IID to Non-IID with SMOTE'};
function change(I, kind, s, d, m, k, u) {
  const [x, y] = EFF[kind];
  // BAF with SMOTE under IID equals the run without it, because SMOTE adds nothing there
  const a = val(I, s, d, m, x[0], kind === 'noniid_smote' && d === 'baf' ? 'none' : x[1], k), b = val(I, s, d, m, y[0], y[1], k);
  if (a == null || b == null) return null;
  if (u === 'abs') return {v: b - a, a, b};
  if (!(a > 0) || (u === 'log' && !(b > 0))) return null;
  return {v: u === 'rel' ? (b / a - 1) * 100 : Math.log(b / a), a, b};
}
const dirOf = (c) => { if (!c) return null; const r = c.a !== 0 ? c.b / c.a - 1 : c.b - c.a; return Math.abs(r) < 0.0005 ? 0 : (c.b < c.a ? -1 : 1); };
const series = (I, kind, d, m, k, u) => I.seeds.map((s) => ({seed: s, c: change(I, kind, s, d, m, k, u)})).filter((p) => p.c);
const lower = (pts) => pts.filter((p) => dirOf(p.c) < 0).length;

/* ---------- tooltip ---------- */
function tipFor(box) {
  box.style.position = 'relative';
  const t = E('div', 'ts-tip'); t.hidden = true; box.append(t);
  const show = (ev, lines) => {
    t.replaceChildren(...lines.map((l) => E('div', '', l))); t.hidden = false;
    const b = box.getBoundingClientRect(), r = ev.currentTarget.getBoundingClientRect();
    const x = Math.min(Math.max(0, r.left + r.width / 2 - b.left + 10), Math.max(0, b.width - t.offsetWidth));
    t.style.left = x + 'px'; t.style.top = (r.top - b.top - t.offsetHeight - 6) + 'px';
  };
  return {on: (sel, lines) => sel.attr('tabindex', 0)
    .on('pointerenter focus', function (ev, d) { show(ev, lines(d)); })
    .on('pointerleave blur', () => { t.hidden = true; })};
}
function mark(g, x, y, color, is42, cls = '') {
  const d = is42 ? d3.symbol(d3.symbolDiamond, 110)() : d3.symbol(d3.symbolCircle, 64)();
  return g.append('path').attr('class', `dot ${is42 ? 's42' : ''} ${cls}`).attr('d', d).attr('transform', `translate(${x},${y})`).style('fill', color);
}

/* ---------- strip plot: rows of seed dots ---------- */
function strip(box, {groups, fmt, zero, right, label}) {
  box.replaceChildren();
  const W = Math.max(280, box.clientWidth), narrow = W < 560;
  const L = narrow ? 104 : 124, R = right ? (narrow ? 62 : 92) : 18, H = 38, G = 20, top = 4;
  let y = top; const items = [];
  groups.forEach((g) => { items.push({head: g, y: y + 14}); y += G; g.rows.forEach((r) => { items.push({row: r, y: y + H / 2}); y += H; }); y += 4; });
  const Hh = y + 26, all = groups.flatMap((g) => g.rows.flatMap((r) => r.pts.map((p) => p.v)));
  let [lo, hi] = d3.extent(zero ? [...all, 0] : all); const pad = (hi - lo || Math.abs(hi) || 1) * 0.05; lo -= pad; hi += pad;
  const x = d3.scaleLinear([lo, hi], [L, W - R]);
  const svg = d3.select(box).append('svg').attr('width', W).attr('height', Hh).attr('role', 'img').attr('aria-label', label);
  const ticks = x.ticks(Math.max(3, Math.floor((W - L - R) / 90)));
  svg.append('g').selectAll('line').data(ticks).join('line').attr('class', 'grid').attr('x1', x).attr('x2', x).attr('y1', top).attr('y2', y);
  svg.append('g').selectAll('text').data(ticks).join('text').attr('class', 'mut').attr('x', x).attr('y', y + 16).attr('text-anchor', 'middle').text(fmt.tick);
  if (zero) svg.append('line').attr('class', 'zero').attr('x1', x(0)).attr('x2', x(0)).attr('y1', top).attr('y2', y);
  const tip = tipFor(box);
  items.forEach((it) => {
    if (it.head) { svg.append('rect').attr('x', 0).attr('y', it.y - 9).attr('width', 10).attr('height', 10).attr('rx', 3).style('fill', `var(--p-${it.head.id})`); svg.append('text').attr('class', 'mut').attr('x', 16).attr('y', it.y).text(it.head.name); return; }
    const r = it.row;
    svg.append('text').attr('x', 16).attr('y', it.y + 4).text(r.name);
    if (!r.pts.length) { svg.append('text').attr('class', 'mut').attr('x', L).attr('y', it.y + 4).text(r.none || 'no value'); return; }
    const med = d3.median(r.pts, (p) => p.v), placed = [];
    svg.append('line').attr('x1', x(med)).attr('x2', x(med)).attr('y1', it.y - 14).attr('y2', it.y + 14).style('stroke', 'var(--color-fg)').style('stroke-width', 2);
    const pts = [...r.pts].sort((a, b) => (a.seed === 42) - (b.seed === 42) || a.v - b.v);
    [...r.pts].sort((a, b) => a.v - b.v).forEach((p) => {
      const px = x(p.v); let o = 0;
      for (const c of [0, -8, 8, -14, 14]) { o = c; if (!placed.some(([qx, qy]) => Math.hypot(px - qx, c - qy) < 9)) break; }
      placed.push([px, o]); p.o = o;
    });
    pts.forEach((p) => {
      const m = mark(svg, x(p.v), it.y + p.o, `var(--m-${r.id})`, p.seed === 42).datum(p);
      tip.on(svg.append('circle').datum(p).attr('class', 'hit').attr('cx', x(p.v)).attr('cy', it.y + p.o).attr('r', 9).attr('aria-label', `${r.name}, seed ${p.seed}: ${fmt.val(p.v)}`), (d) => [`${r.name}, seed ${d.seed}`, ...(d.lines || [fmt.val(d.v)])]);
    });
    if (right) svg.append('text').attr('class', 'mut').attr('x', W).attr('y', it.y + 4).attr('text-anchor', 'end').text(right(r));
  });
}
function table(cls, head, rows) {
  const t = E('table', 'ts-table ' + cls), tr = E('tr');
  head.forEach((h) => tr.append(E('th', h.l ? 'l' : '', h.t ?? h)));
  t.append(E('thead', '', tr));
  const b = E('tbody');
  rows.forEach((r) => { const x = E('tr', r.cls || ''); r.cells.forEach((c, i) => { const td = c instanceof Node && c.tagName === 'TD' ? c : E('td', head[i] && head[i].l ? 'l' : '', c); x.append(td); }); b.append(x); });
  t.append(b);
  return t;
}

/* ---------- headline ---------- */
say('lead', ['results', 'partition_metrics'], (p, rows, pm) => {
  const I = idx(rows), f = series(I, 'smote_noniid', 'baf', 'ffd', 'test_auprc', 'rel');
  const amp = pm.filter((r) => r.dataset === 'baf' && r.condition === 'noniid').sort((a, b) => b.amp_max - a.amp_max), at = amp.findIndex((r) => r.seed === 42);
  const s42 = f.find((q) => q.seed === 42).c.v, med = d3.median(f, (q) => q.c.v);
  return `Seed 42 drew the ${at === 0 ? 'most extreme' : ord(at + 1) + ' most extreme'} BAF Non-IID partition of the ${I.seeds.length} seeds. SMOTE cost FFD ${num(-s42, 1)}% of its AUPRC there, and ${num(-med, 1)}% in the median seed.`;
});
draw('cards', ['results', 'verdicts'], (el, p, rows, V) => {
  const I = idx(rows), n = I.seeds.length, S = (k, d, m) => series(I, k, d, m, 'test_auprc', 'rel');
  const at42 = (a) => a.find((q) => q.seed === 42).c.v, med = (a) => d3.median(a, (q) => q.c.v);
  const ffd = S('smote_noniid', 'baf', 'ffd'), ft = S('smote_noniid', 'baf', 'bert_fraud'), psFt = S('smote_noniid', 'paysim', 'bert_fraud'), psSvm = S('noniid_none', 'paysim', 'svm');
  const big = ffd.filter((q) => q.c.v < -25), rank = [...ft].sort((a, b) => a.c.v - b.c.v).findIndex((q) => q.seed === 42) + 1;
  const ordr = paradigmOrder(I), h1 = V.find((v) => v.id === 'H1');
  const up = psFt.filter((q) => q.c.v > 0).length, dn = psSvm.filter((q) => q.c.v < 0).length;
  const cards = [
    ['Partition metric', h1.verdict[0].toUpperCase() + h1.verdict.slice(1), `The main prediction. Amplification against SMOTE loss on BAF: ρ ${num(h1.ffd_rho, 2)} for FFD (p ${pv(h1.ffd_p)}) and ${num(h1.bert_rho, 2)} for FT-Transformer (p ${pv(h1.bert_p)}).`],
    ['BAF Non-IID, SMOTE', `${big.length} of ${n} seeds`, `cost FFD more than 25%: seeds ${list(big.map((q) => q.seed))}. Median ${chg(med(ffd), 'rel')}, range ${chg(d3.min(ffd, (q) => q.c.v), 'rel')} to ${chg(d3.max(ffd, (q) => q.c.v), 'rel')}.`],
    ['Seed 42, FT-Transformer', rank === 1 ? 'Worst of ' + n : `${ord(rank)} worst of ${n}`, `Its ${chg(at42(ft), 'rel')} on BAF Non-IID with SMOTE compares with a median of ${chg(med(ft), 'rel')}.`],
    ['Paradigm order on BAF', `${ordr.length} of ${n} seeds`, `keep the book's order of SMOTE losses: best-model selection, tree ensemble, FedAvg, accuracy-weighted.${ordr.length ? ` Seeds that do: ${list(ordr)}.` : ''}`],
    ['PaySim Non-IID, SMOTE', `${up} of ${n} seeds`, `raise FT-Transformer, median ${chg(med(psFt), 'rel')}. Seed 42 gives ${chg(at42(psFt), 'rel')}.`],
    ['PaySim, IID to Non-IID', `${dn} of ${n} seeds`, `lower SVM without SMOTE, median ${chg(med(psSvm), 'rel')}. Seed 42 gives ${chg(at42(psSvm), 'rel')}.`]];
  el.replaceChildren(...cards.map(([s, b, t]) => E('div', 'ts-card', E('small', '', s), E('b', '', b), E('p', '', t))));
});
function paradigmOrder(I, k = 'test_auprc') {
  return I.seeds.filter((s) => {
    const a = PAR.map((q) => d3.mean(q.models, (m) => change(I, 'smote_noniid', s, 'baf', m, k, 'log')?.v));
    return a.every((v, i) => i === 0 || v < a[i - 1]);
  });
}

/* ---------- spread ---------- */
const noRun = (p) => p.dataset === 'baf' && p.smote === 'smote' && p.condition !== 'noniid';
const cellPts = (I, p, m) => I.seeds.map((s) => ({seed: s, v: val(I, s, p.dataset, m, p.condition, p.smote, p.metric)})).filter((q) => q.v != null);
const where = (p) => `${DS[p.dataset]} ${COND[p.condition]} ${ARM[p.smote]}`;
const NOTRUN = 'Not run: BAF clients already meet the 1% fraud target here, so SMOTE would add nothing.';
say('say-spread', ['results'], (p, rows) => {
  if (noRun(p)) return NOTRUN;
  const I = idx(rows), a = MODELS.map((m) => ({m, v: cellPts(I, p, m)})).filter((q) => q.v.length > 1);
  if (!a.length) return 'No values for this choice.';
  const range = (q) => d3.max(q.v, (z) => z.v) - d3.min(q.v, (z) => z.v), w = d3.greatest(a, range);
  const edge = a.filter((q) => { const r = [...q.v].sort((x, y) => x.v - y.v); return r[0].seed === 42 || r[r.length - 1].seed === 42; }).length;
  return `${where(p)}: ${NAME[mm(w.m, p.condition)]} varies most, from ${num(d3.min(w.v, (z) => z.v))} to ${num(d3.max(w.v, (z) => z.v))}. Seed 42 is the lowest or highest of the ten for ${edge} of ${a.length} models.`;
});
draw('spread', ['results'], (el, p, rows) => {
  if (noRun(p)) { el.replaceChildren(NOTRUN); return; }
  const I = idx(rows);
  strip(el, {label: `${METRIC[p.metric]} per seed and model, ${where(p)}`, fmt: {tick: (v) => minus(d3.format('~g')(v)), val: (v) => `${METRIC[p.metric]} ${num(v, 4)}`},
    groups: PAR.map((g) => ({...g, rows: g.models.map((m) => ({id: m, name: NAME[mm(m, p.condition)], pts: cellPts(I, p, m)}))}))});
});
draw('spread-table', ['results'], (el, p, rows) => {
  if (noRun(p)) { el.replaceChildren(); return; }
  const I = idx(rows);
  el.replaceChildren(table('', [{t: 'Model', l: 1}, 'Mean ± SD', 'Min to max', 'CV', 'Seed 42', 'Seed 42 percentile'], MODELS.map((m) => {
    const v = cellPts(I, p, m), x = v.map((q) => q.v), mean = d3.mean(x), sd = d3.deviation(x), s = v.find((q) => q.seed === 42);
    const below = s ? v.filter((q) => q.v < s.v).length / (v.length - 1) * 100 : null;
    return {cells: [E('span', '', sw(m), NAME[mm(m, p.condition)]), x.length ? `${num(mean)} ± ${num(sd)}` : '—', x.length ? `${num(d3.min(x))} to ${num(d3.max(x))}` : '—', x.length && mean > 0 ? (sd / mean * 100).toFixed(1) + '%' : '—', num(s?.v), below == null ? '—' : ord(Math.round(below))]};
  })));
});

/* ---------- heatmap ---------- */
const ROWS = MODELS.flatMap((m) => ['centralized', 'iid', 'noniid'].flatMap((c) => ['none', 'smote'].map((a) => ({m, c, a}))));
say('say-heat', ['results'], (p, rows) => {
  const I = idx(rows);
  const c = ROWS.map((r) => { const v = I.seeds.map((s) => ({s, v: val(I, s, p.dataset, r.m, r.c, r.a, p.metric)})).filter((q) => q.v != null); return v.length ? {r, lo: d3.least(v, (q) => q.v), hi: d3.greatest(v, (q) => q.v)} : null; }).filter(Boolean);
  const w = d3.greatest(c, (q) => q.hi.v - q.lo.v);
  return w ? `Largest swing on ${DS[p.dataset]}: ${NAME[mm(w.r.m, w.r.c)]} ${COND[w.r.c]} ${ARM[w.r.a]}, from ${num(w.lo.v)} (seed ${w.lo.s}) to ${num(w.hi.v)} (seed ${w.hi.s}).` : 'No values for this choice.';
});
draw('heat', ['results'], (el, p, rows) => {
  const I = idx(rows), t = E('table', 'ts-table ts-heat'), hr = E('tr', '', E('th', 'l', 'Setup'));
  I.seeds.forEach((s) => hr.append(E('th', 'c', s === 42 ? '◆ 42' : String(s)))); t.append(E('thead', '', hr));
  const V = ROWS.map((r) => ({r, v: I.seeds.map((s) => val(I, s, p.dataset, r.m, r.c, r.a, p.metric))}));
  const all = V.flatMap((x) => x.v).filter((v) => v != null), [lo, hi] = d3.extent(all);
  const dmax = d3.quantile(V.flatMap((x) => { const m = d3.median(x.v.filter((v) => v != null)); return x.v.filter((v) => v != null).map((v) => Math.abs(v - m)); }).sort(d3.ascending), 0.97) || 1;
  const b = E('tbody');
  V.forEach(({r, v}, i) => {
    const tr = E('tr', i % 6 === 0 ? 'first' : ''), td = E('td', 'l', sw(r.m), `${NAME[mm(r.m, r.c)]}, ${COND[r.c]}${r.a === 'smote' ? ' + SMOTE' : ''}`);
    tr.append(td);
    const some = row(I, I.seeds[0], p.dataset, r.m, r.c, r.a);
    if (!some || some.status === 'not_run') { const g = E('td', 'gap', 'Not run: SMOTE would add nothing here'); g.colSpan = I.seeds.length; tr.append(g); b.append(tr); return; }
    const med = d3.median(v.filter((q) => q != null));
    v.forEach((q, j) => {
      const c = E('td', 'c', q == null ? 'n/a' : num(q));
      if (q == null) { const rr = row(I, I.seeds[j], p.dataset, r.m, r.c, r.a); c.classList.add('gap'); c.setAttribute('aria-label', rr?.reason || 'missing'); }
      else if (p.heat === 'value') { const k = 8 + 92 * (q - lo) / (hi - lo || 1); c.style.background = `color-mix(in oklab, var(--ramp) ${k.toFixed(0)}%, var(--color-panel))`; if (k > 55) c.style.color = '#fff'; }
      else { const k = Math.min(1, Math.abs(q - med) / dmax) * 85; c.style.background = `color-mix(in oklab, var(${q < med ? '--down' : '--up'}) ${k.toFixed(0)}%, var(--color-panel))`; if (k > 60) c.style.color = '#fff'; }
      tr.append(c);
    });
    b.append(tr);
  });
  t.append(b); el.replaceChildren(t);
});

/* ---------- ranking ---------- */
const good = (k, v) => k === 'test_brier' ? -v : k === 'test_cal_slope' ? -Math.abs(v - 1) : k === 'test_cal_intercept' ? -Math.abs(v) : v;
function ranks(I, d, c, a, k) {
  const R = I.seeds.map((s) => {
    const v = MODELS.map((m) => val(I, s, d, m, c, a, k));
    if (v.some((x) => x == null)) return null;
    const g = v.map((x) => good(k, x));
    return g.map((x) => 1 + g.filter((y) => y > x).length + (g.filter((y) => y === x).length - 1) / 2);
  });
  if (R.some((r) => !r)) return null;
  const n = MODELS.length, M = R.length, tot = MODELS.map((_, j) => d3.sum(R, (r) => r[j])), mean = d3.mean(tot);
  const W = 12 * d3.sum(tot, (t) => (t - mean) ** 2) / (M * M * (n ** 3 - n)), ref = R[I.seeds.indexOf(42)];
  const top = ref.indexOf(Math.min(...ref));
  return {R, tot, W, ref, top, same: I.seeds.filter((_, i) => R[i].every((x, j) => x === ref[j])), topSeeds: R.filter((r) => r[top] === Math.min(...r)).length};
}
say('say-rank', ['results'], (p, rows) => {
  if (noRun(p)) return NOTRUN;
  const I = idx(rows), r = ranks(I, p.dataset, p.condition, p.smote, p.metric);
  if (!r) return 'Some values are undefined for this choice, so models cannot be ranked.';
  return `${where(p)}: Kendall's W is ${r.W.toFixed(2)}. ${NAME[mm(MODELS[r.top], p.condition)]} is best at seed 42 and in ${r.topSeeds} of ${I.seeds.length} seeds. Seed 42's full order appears in ${r.same.length} of ${I.seeds.length} seeds.`;
});
draw('ranks', ['results'], (el, p, rows) => {
  const I = idx(rows), r = noRun(p) ? null : ranks(I, p.dataset, p.condition, p.smote, p.metric);
  if (!r) { el.replaceChildren(); return; }
  const order = d3.range(MODELS.length).sort((a, b) => r.tot[a] - r.tot[b]);
  const t = E('table', 'ts-table ts-heat'), h = E('tr', '', E('th', 'l', 'Model'));
  I.seeds.forEach((s) => h.append(E('th', 'c', s === 42 ? '◆ 42' : String(s)))); h.append(E('th', '', 'Mean rank')); t.append(E('thead', '', h));
  const b = E('tbody');
  order.forEach((j) => {
    const tr = E('tr', '', E('td', 'l', sw(MODELS[j]), NAME[mm(MODELS[j], p.condition)]));
    r.R.forEach((x) => { const c = E('td', 'c', String(x[j])), k = 92 - (x[j] - 1) * 17; c.style.background = `color-mix(in oklab, var(--ramp) ${k}%, var(--color-panel))`; if (k > 52) c.style.color = '#fff'; tr.append(c); });
    tr.append(E('td', '', (r.tot[j] / r.R.length).toFixed(1))); b.append(tr);
  });
  t.append(b); el.replaceChildren(t);
});
draw('concordance', ['results'], (el, p, rows) => {
  const I = idx(rows), out = [];
  for (const d of Object.keys(DS)) for (const c of ['centralized', 'iid', 'noniid']) for (const a of ['none', 'smote']) {
    if (d === 'baf' && a === 'smote' && c !== 'noniid') continue;
    const r = ranks(I, d, c, a, p.metric);
    out.push({cells: [DS[d], COND[c], a === 'none' ? 'Without' : 'With', r ? r.W.toFixed(2) : 'undefined', r ? NAME[mm(MODELS[r.top], c)] : '—', r ? `${r.topSeeds} of ${I.seeds.length}` : '—', r ? `${r.same.length} of ${I.seeds.length}` : '—']});
  }
  el.replaceChildren(table('', [{t: 'Dataset', l: 1}, {t: 'Condition', l: 1}, {t: 'SMOTE', l: 1}, "Kendall's W", {t: 'Best at seed 42', l: 1}, 'Seeds where it is best', "Seeds with seed 42's full order"], out));
});

/* ---------- SMOTE effect ---------- */
const fmtU = (u) => ({tick: (v) => u === 'rel' ? minus(d3.format('~g')(v)) + '%' : minus(d3.format('~g')(v)), val: (v) => chg(v, u)});
say('say-smote', ['results'], (p, rows) => {
  const I = idx(rows), kind = 'smote_' + p.smcond, n = I.seeds.length;
  const part = (d) => { const a = MODELS.map((m) => ({m, s: series(I, kind, d, m, p.metric, p.unit)})).filter((q) => q.s.length); if (!a.length) return null; const most = a.filter((q) => lower(q.s) > n / 2).map((q) => NAME[q.m]); return `${DS[d]}: lower in most seeds for ${most.length ? list(most) : 'no model'}.`; };
  const o = paradigmOrder(I);
  return Object.keys(DS).map(part).filter(Boolean).join(' ') + (p.smcond === 'noniid' && p.metric === 'test_auprc' ? ` The book's order of BAF losses by paradigm holds in ${o.length} of ${n} seeds.` : '');
});
draw('smote', ['results'], (el, p, rows) => {
  const I = idx(rows), kind = 'smote_' + p.smcond;
  el.replaceChildren();
  const one = (d, parent) => {
    const box = E('div', 'ts-plot');
    const S = MODELS.map((m) => series(I, kind, d, m, p.metric, p.unit));
    parent.append(E('div', '', E('p', 'ts-sub', DS[d], E('span', '', `, change in ${METRIC[p.metric]} with SMOTE, ${COND[p.smcond]}`)), box));
    return () => {
      if (S.every((s) => !s.length)) { box.textContent = d === 'baf' && p.smcond === 'iid' ? NOTRUN : 'No change can be computed for this choice.'; return; }
      strip(box, {zero: true, label: `SMOTE effect on ${DS[d]} ${COND[p.smcond]} per model and seed`, fmt: fmtU(p.unit), right: (r) => `↓ ${r.low} of ${r.pts.length}`,
        groups: PAR.map((g) => ({...g, rows: g.models.map((m) => { const s = series(I, kind, d, m, p.metric, p.unit); return {id: m, name: NAME[m], low: lower(s), none: 'undefined', pts: s.map((q) => ({seed: q.seed, v: q.c.v, lines: [chg(q.c.v, p.unit), `${num(q.c.a, 4)} → ${num(q.c.b, 4)}`]}))}; })}))});
    };
  };
  const two = E('div', 'ts-two'); two.style.marginTop = '1.25rem';
  const first = E('div'); el.append(first, two);
  const go = [one('baf', first), one('creditcard', two), one('paysim', two)];
  go.forEach((f) => f());
});
const KIND = {smote_noniid: 'Adding SMOTE, Non-IID', smote_iid: 'Adding SMOTE, IID', noniid_none: 'IID to Non-IID, no SMOTE'};
function flips(I) {
  const out = []; let tot = 0;
  for (const k of Object.keys(KIND)) for (const d of Object.keys(DS)) for (const m of MODELS) {
    const s = series(I, k, d, m, 'test_auprc', 'rel'); if (!s.length) continue;
    const z = s.find((q) => q.seed === 42), dir = dirOf(z.c); if (Math.abs(z.c.v) < 0.5) continue;
    tot++;
    const same = s.filter((q) => dirOf(q.c) === dir).length;
    if (same <= 3) out.push({k, d, m, at: z.c.v, med: d3.median(s, (q) => q.c.v), lo: d3.min(s, (q) => q.c.v), hi: d3.max(s, (q) => q.c.v), same, n: s.length});
  }
  return {out: out.sort((a, b) => Math.abs(b.at - b.med) - Math.abs(a.at - a.med)), tot};
}
say('say-flip', ['results'], (p, rows) => { const f = flips(idx(rows)); return `${f.out.length} of the ${f.tot} changes of at least 0.5% at seed 42 go the other way in most seeds.`; });
draw('flip', ['results'], (el, p, rows) => {
  el.replaceChildren(table('', [{t: 'Change', l: 1}, {t: 'Dataset', l: 1}, {t: 'Model', l: 1}, 'Seed 42', 'Median', 'Range', 'Seeds agreeing with 42'],
    flips(idx(rows)).out.map((f) => ({cells: [KIND[f.k], DS[f.d], E('span', '', sw(f.m), NAME[f.m]), E('b', '', chg(f.at, 'rel')), chg(f.med, 'rel'), `${chg(f.lo, 'rel')} to ${chg(f.hi, 'rel')}`, `${f.same} of ${f.n}`]}))));
});

/* ---------- variance ---------- */
const sdOf = (I, d, m, c, a, k) => { const v = I.seeds.map((s) => val(I, s, d, m, c, a, k)).filter((x) => x != null); return v.length === I.seeds.length ? d3.deviation(v) : null; };
say('say-var', ['results'], (p, rows) => {
  const I = idx(rows);
  const bit = (a) => { const x = MODELS.map((m) => [m, sdOf(I, p.dataset, m, 'iid', a, p.metric), sdOf(I, p.dataset, m, 'noniid', a, p.metric)]).filter((q) => q[1] != null && q[2] != null); return x.length ? `${ARM[a]} for ${x.filter((q) => q[2] > q[1]).length} of ${x.length} models` : null; };
  const b = ['none', 'smote'].map(bit).filter(Boolean);
  const top = d3.greatest(MODELS.flatMap((m) => ['none', 'smote'].map((a) => ({m, a, v: sdOf(I, p.dataset, m, 'noniid', a, p.metric)}))), (q) => q.v ?? -1);
  if (!top || top.v == null) return 'Some values are undefined for this choice.';
  return `On ${DS[p.dataset]}, Non-IID varies more than IID ${b.length ? list(b) : ''}. The least stable Non-IID setup is ${NAME[top.m]} ${ARM[top.a]}, SD ${num(top.v)}.`;
});
draw('variance', ['results'], (el, p, rows) => {
  const I = idx(rows);
  el.replaceChildren();
  const all = MODELS.flatMap((m) => ['none', 'smote'].flatMap((a) => ['centralized', 'iid', 'noniid'].map((c) => sdOf(I, p.dataset, m, c, a, p.metric)))).filter((v) => v != null);
  const boxes = ['none', 'smote'].map((a) => { const b = E('div', 'ts-plot'); el.append(E('div', '', E('p', 'ts-sub', a === 'none' ? 'Without SMOTE' : 'With SMOTE', p.dataset === 'baf' && a === 'smote' ? E('span', '', ', centralized and IID not run') : null), b)); return [a, b]; });
  boxes.forEach(([a, box]) => {
    const W = Math.max(260, box.clientWidth), L = 110, R = 24, H = 30, x = d3.scaleLinear([0, d3.max(all) * 1.05], [L, W - R]);
    const svg = d3.select(box).append('svg').attr('width', W).attr('height', MODELS.length * H + 26).attr('role', 'img').attr('aria-label', `Standard deviation across seeds on ${DS[p.dataset]}, ${ARM[a]}`);
    const ticks = x.ticks(4), bot = MODELS.length * H;
    svg.selectAll('.grid').data(ticks).join('line').attr('class', 'grid').attr('x1', x).attr('x2', x).attr('y1', 0).attr('y2', bot);
    svg.append('g').selectAll('text').data(ticks).join('text').attr('class', 'mut').attr('x', x).attr('y', bot + 16).attr('text-anchor', 'middle').text(d3.format('~g'));
    const tip = tipFor(box);
    MODELS.forEach((m, i) => {
      const y = i * H + H / 2, v = ['centralized', 'iid', 'noniid'].map((c) => ({c, v: sdOf(I, p.dataset, m, c, a, p.metric)})).filter((q) => q.v != null);
      svg.append('text').attr('x', 0).attr('y', y + 4).text(NAME[m]);
      if (!v.length) return;
      svg.append('line').attr('x1', d3.min(v, (q) => x(q.v))).attr('x2', d3.max(v, (q) => x(q.v))).attr('y1', y).attr('y2', y).style('stroke', `var(--m-${m})`).style('stroke-width', 2).style('opacity', 0.35);
      v.forEach((q) => {
        svg.append('circle').attr('cx', x(q.v)).attr('cy', y).attr('r', 5.5).style('stroke', `var(--m-${m})`).style('stroke-width', 2).style('fill', q.c === 'centralized' ? 'var(--color-bg)' : q.c === 'iid' ? `color-mix(in oklab, var(--m-${m}) 40%, var(--color-bg))` : `var(--m-${m})`);
        tip.on(svg.append('circle').datum(q).attr('class', 'hit').attr('cx', x(q.v)).attr('cy', y).attr('r', 11), (d) => [`${NAME[mm(m, d.c)]}, ${COND[d.c]}`, `SD ${num(d.v, 4)}`]);
      });
    });
  });
});

/* ---------- partitions ---------- */
let open = null;
const starved = (c) => c.amp > 100 || c.n_minority < 6;
const ampColor = (v) => v > 0 ? `color-mix(in oklab, var(--ramp) ${(22 + 78 * Math.max(0, Math.min(1, (Math.log10(v) + 1) / 4))).toFixed(0)}%, var(--color-panel))` : 'var(--none)';
say('say-part', ['partitions'], (p, rows) => {
  const r = rows.filter((q) => q.condition === p.pcond);
  const s = Object.keys(DS).map((d) => `${r.filter((q) => q.dataset === d && starved(q)).length} on ${DS[d]}`), c = d3.greatest(r.filter((q) => q.dataset === p.dataset), (q) => q.amp);
  return `Starved clients out of 50 per dataset: ${list(s)}. ` + (c.amp > 0 ? `The strongest amplification on ${DS[p.dataset]} is seed ${c.seed}, client ${c.client_id}: ${int(c.n_minority)} frauds in ${int(c.n_total)} rows became ${times(c.amp)} as many synthetic ones.` : `No ${DS[p.dataset]} client gets synthetic frauds here.`);
});
draw('partitions', ['partitions'], (el, p, rows) => {
  const r = rows.filter((q) => q.condition === p.pcond), by = d3.group(r, (q) => q.seed, (q) => q.dataset);
  let seeds = [...by.keys()].sort((a, b) => a - b);
  const worst = (s, d) => d3.max(by.get(s).get(d), (q) => q.amp);
  if (p.psort === 'amp') seeds = seeds.sort((a, b) => worst(b, p.dataset) - worst(a, p.dataset));
  const max = Object.fromEntries(Object.keys(DS).map((d) => [d, d3.max(r.filter((q) => q.dataset === d), (q) => q.n_total)]));
  const wrap = E('div', 'ts-parts');
  seeds.forEach((s) => {
    for (const d of Object.keys(DS)) {
      const cs = [...by.get(s).get(d)].sort((a, b) => a.client_id - b.client_id), on = open && open.s === s && open.d === d;
      const b = E('button', 'ts-panel'); b.type = 'button'; b.setAttribute('aria-expanded', String(!!on)); b.id = `part-${s}-${d}`;
      b.append(E('div', 'h', `${s === 42 ? '◆ ' : ''}Seed ${s}, ${DS[d]}`, E('span', '', worst(s, d) > 0 ? `worst ${times(worst(s, d))}` : 'no SMOTE')));
      cs.forEach((c) => {
        const bar = E('div', 'bar'); bar.style.width = Math.max(2, Math.log10(Math.max(1, c.n_total)) / Math.log10(max[d]) * 100) + '%'; bar.style.background = ampColor(c.amp);
        b.append(E('div', 'r', E('span', '', String(c.client_id)), E('div', '', bar), E('span', '', int(c.n_minority)), E('span', '', starved(c) ? E('b', 'ts-badge', c.n_minority < 6 ? 'starved' : times(c.amp)) : c.amp > 0 ? times(c.amp) : '–')));
      });
      b.addEventListener('click', () => { open = on ? null : {s, d}; dash.draw('partitions'); document.getElementById(b.id)?.focus(); });
      wrap.append(b);
    }
    if (open && open.s === s) {
      const cs = [...by.get(s).get(open.d)].sort((a, b) => a.client_id - b.client_id);
      const BR = {applied: 'SMOTE applied', target_met: 'Already meets 1%', skipped_sparse: 'Skipped, under 6 frauds', arm_not_run: 'Not run'};
      wrap.append(E('div', 'ts-detail', E('p', 'ts-sub', `Seed ${s}, ${DS[open.d]}, ${COND[p.pcond]}`),
        table('', [{t: 'Client', l: 1}, 'Rows', 'Legitimate', 'Frauds', 'Fraud rate', 'Synthetic frauds', 'Synthetic per real', 'Synthetic share of frauds', {t: 'SMOTE', l: 1}, 'Share of all rows'], cs.map((c) => ({cells: [E('span', '', String(c.client_id), ' ', starved(c) ? E('b', 'ts-badge', 'starved') : null), int(c.n_total), int(c.n_majority), int(c.n_minority), (c.fraud_rate * 100).toFixed(3) + '%', int(c.smote_synthetic_formula), c.amp > 0 ? times(c.amp) : '–', (c.synth_frac * 100).toFixed(1) + '%', BR[c.smote_branch], (c.data_share * 100).toFixed(1) + '%']})))));
    }
  });
  el.replaceChildren(wrap);
});

/* ---------- scatter ---------- */
const T = (rows, d, m, k, o = 'smote_noniid') => rows.find((r) => r.effect === o && r.dataset === d && r.model === m && r.metric === k);
const low = (s) => s[0].toLowerCase() + s.slice(1);
function scatter(box, {pts, log, xf, yf, yDom, xl, yl, step, label, h = 210}) {
  const W = Math.max(220, box.clientWidth), L = 50, R = 14, Tp = 10, B = 40;
  const xs = pts.map((q) => q.x), e = d3.extent(xs), useLog = log && e[0] > 0;
  const x = useLog ? d3.scaleLog([e[0] / 1.5, e[1] * 1.5], [L, W - R]) : d3.scaleLinear([e[0] - (e[1] - e[0] || 1) * 0.07, e[1] + (e[1] - e[0] || 1) * 0.07], [L, W - R]);
  const y = d3.scaleLinear(yDom, [h - B, Tp]);
  const svg = d3.select(box).append('svg').attr('width', W).attr('height', h).attr('role', 'img').attr('aria-label', label);
  if (step) svg.append('rect').attr('x', x(step[0])).attr('width', Math.max(1, x(step[1]) - x(step[0]))).attr('y', Tp).attr('height', h - B - Tp).style('fill', 'var(--color-fg-muted)').style('opacity', 0.14);
  const yt = y.ticks(4);
  svg.append('g').selectAll('line').data(yt).join('line').attr('class', (d) => d === 0 ? 'zero' : 'grid').attr('x1', L).attr('x2', W - R).attr('y1', y).attr('y2', y);
  svg.append('g').selectAll('text').data(yt).join('text').attr('class', 'mut').attr('x', L - 6).attr('y', (d) => y(d) + 4).attr('text-anchor', 'end').text(yf);
  let xt = x.ticks(useLog ? 3 : 4);
  if (useLog) { const p10 = xt.filter((v) => Math.abs(Math.log10(v) % 1) < 1e-9 || Math.abs(Math.abs(Math.log10(v) % 1) - 1) < 1e-9); xt = p10.length >= 2 ? p10 : [e[0], Math.sqrt(e[0] * e[1]), e[1]]; }
  svg.append('g').selectAll('text').data(xt).join('text').attr('class', 'mut').attr('x', x).attr('y', h - B + 16).attr('text-anchor', 'middle').text(xf);
  svg.append('text').attr('class', 'mut').attr('x', (L + W - R) / 2).attr('y', h - 5).attr('text-anchor', 'middle').text(xl + (useLog ? ' (log scale)' : ''));
  const tip = tipFor(box);
  [...pts].sort((a, b) => (a.seed === 42) - (b.seed === 42)).forEach((q) => {
    mark(svg, x(q.x), y(q.y), q.color, q.seed === 42);
    tip.on(svg.append('circle').datum(q).attr('class', 'hit').attr('cx', x(q.x)).attr('cy', y(q.y)).attr('r', 11).attr('aria-label', q.lines.join(', ')), (d) => d.lines);
  });
}
const gfmt = (v) => minus(Math.abs(v) >= 1000 ? d3.format('.2~s')(v) : Math.abs(v) >= 10 ? v.toFixed(0) : d3.format('.2~g')(v));
say('say-scatter', ['tests'], (p, t) => {
  const r = MODELS.map((m) => T(t, p.dataset, m, p.pmetric, p.outcome)).filter((q) => q && q.rho != null), hit = r.filter((q) => q.p_exact < 0.05);
  const f = T(t, p.dataset, 'ffd', p.pmetric, p.outcome), b = T(t, p.dataset, 'bert_fraud', p.pmetric, p.outcome), pool = ['ffd', 'bert_fraud'].map((m) => T(t, 'pooled', m, p.pmetric, p.outcome));
  return `${PM[p.pmetric]} on ${DS[p.dataset]}, ${OUT[p.outcome]}: ρ is ${num(f.rho, 2)} for FFD and ${num(b.rho, 2)} for FT-Transformer. ${hit.length ? `It reaches p < 0.05 for ${list(hit.map((q) => `${NAME[q.model]} (ρ ${num(q.rho, 2)})`))}` : 'It reaches p < 0.05 for no model'}.` + (pool[0] ? ` Ranked within each dataset and pooled over all three, ρ is ${num(pool[0].rho, 2)} and ${num(pool[1].rho, 2)}.` : '');
});
draw('scatter', ['results', 'partition_metrics', 'tests'], (el, p, rows, pm, t) => {
  const I = idx(rows), X = new Map(pm.filter((r) => r.dataset === p.dataset && r.condition === 'noniid').map((r) => [r.seed, r[p.pmetric]]));
  const data = MODELS.map((m) => ({m, s: series(I, p.outcome, p.dataset, m, 'test_auprc', p.unit)}));
  let [lo, hi] = d3.extent([0, ...data.flatMap((q) => q.s.map((z) => z.c.v))]); const pad = (hi - lo) * 0.07; const yDom = [lo - pad, hi + pad];
  el.replaceChildren();
  const boxes = data.map((q) => {
    const r = T(t, p.dataset, q.m, p.pmetric, p.outcome), b = E('div', 'ts-plot');
    const ti = E('p', 'ts-sub', sw(q.m), ' ' + NAME[q.m], E('span', '', r && r.rho != null ? `, ρ ${num(r.rho, 2)}, p ${pv(r.p_exact)}` : ', ρ undefined: no change in any seed'));
    el.append(E('div', '', ti, b)); return b;
  });
  data.forEach((q, i) => scatter(boxes[i], {log: LOGX.has(p.pmetric), yDom, xf: gfmt, yf: fmtU(p.unit).tick, xl: PM[p.pmetric], label: `${PM[p.pmetric]} against AUPRC change for ${NAME[q.m]}`,
    pts: q.s.map((z) => ({seed: z.seed, x: X.get(z.seed), y: z.c.v, color: `var(--m-${q.m})`, lines: [`Seed ${z.seed}`, `${PM[p.pmetric]}: ${gfmt(X.get(z.seed))}`, `Change: ${chg(z.c.v, p.unit)}`]}))}));
});
say('say-cliff', ['slopes'], (p, L) => {
  const g = (m) => L.find((r) => r.dataset === p.dataset && r.model === m), f = g('ffd'), b = g('bert_fraud'), pc = (v) => chg((Math.exp(v) - 1) * 100, 'rel');
  const one = (r) => `${NAME[r.model]} a single step between ${times(r.step_lo)} and ${times(r.step_hi)} explains ${(r.r2_step * 100).toFixed(0)}% of the variation against ${(r.r2_line * 100).toFixed(0)}% for a straight line (average ${pc(r.mean_below)} below, ${pc(r.mean_above)} above)`;
  return `Cliff check for largest amplification: for ${one(f)}; for ${one(b)}. ${p.dataset === 'baf' ? `Only ${10 - f.n_below} and ${10 - b.n_below} seeds lie above the steps, and the steps were` : 'The steps were'} fitted after seeing the data.`;
});

/* ---------- tests table ---------- */
say('say-tests', ['tests', 'checks'], (p, t, c) => {
  const mean = (k) => d3.mean(['ffd', 'bert_fraud'], (m) => Math.abs(T(t, p.dataset, m, k, p.outcome).rho)), ks = Object.keys(PM).filter((k) => T(t, p.dataset, 'ffd', k).role !== 'twin'), top = d3.greatest(ks, mean), q = c.find((x) => x.id === 'min_q'), n = c.find((x) => x.id === 'tests_bh');
  return `On ${DS[p.dataset]}, ${low(PM[top])} tracks FFD and FT-Transformer best (mean |ρ| ${mean(top).toFixed(2)}; largest amplification ${mean('amp_max').toFixed(2)}). For the SMOTE effect, the smallest q over all ${n.value} exploratory tests is ${Number(q.value).toFixed(2)}${q.value > 0.05 ? ', so none holds up once adjusted' : ''}.`;
});
draw('tests', ['tests'], (el, p, t) => {
  const ROLE = {primary: 'Chosen in advance', mechanism: 'Mechanism', generic: 'Generic', twin: 'Same as '};
  const TW = {synth_frac_max: 'largest amplification', min_epv: 'fewest frauds', size_cv: 'client size SD'};
  const mean = (k) => d3.mean(['ffd', 'bert_fraud'], (m) => Math.abs(T(t, p.dataset, m, k, p.outcome)?.rho ?? NaN));
  const ks = Object.keys(PM).sort((a, b) => (b === 'amp_max') - (a === 'amp_max') || mean(b) - mean(a));
  const rho = (r) => { const e = E('td', r && Math.abs(r.rho) >= 0.648 ? 'strong' : '', r && r.rho != null ? num(r.rho, 2) : 'n/a'); return e; };
  el.replaceChildren(table('', [{t: 'Metric', l: 1}, {t: 'Kind', l: 1}, 'Mean |ρ|*', ...MODELS.map((m) => m === 'bert_fraud' ? 'FT-T' : NAME[m]), 'p', 'q', 'ρ leaving one out', 'Fails without'], ks.map((k) => {
    const r0 = T(t, p.dataset, 'ffd', k), r = T(t, p.dataset, p.tmodel, k, p.outcome);
    const kind = r0.role === 'twin' ? ROLE.twin + TW[k] : ROLE[r0.role];
    return {cls: k === 'amp_max' ? 'hl' : '', cells: [PM[k], E('td', 'l soft', kind), mean(k).toFixed(2), ...MODELS.map((m) => rho(T(t, p.dataset, m, k, p.outcome))), pv(r.p_exact), k === 'amp_max' || k === 'synth_frac_max' ? 'n/a' : r.q_bh == null ? '—' : r.q_bh.toFixed(2), r.loo_min == null ? '—' : `${num(r.loo_min, 2)} to ${num(r.loo_max, 2)}`, r.fails_without ? 'seed ' + String(r.fails_without).replaceAll(',', ', ') : '—']};
  })));
});

/* ---------- chain ---------- */
say('say-chain', ['mediation'], (p, rows) => {
  const g = (m) => rows.filter((r) => r.dataset === p.dataset && r.model === m), rk = (a) => { const s = [...a].sort((x, y) => x - y); return a.map((v) => (s.indexOf(v) + s.lastIndexOf(v)) / 2); };
  const sp = (a, b) => { const x = rk(a), y = rk(b), mx = d3.mean(x), my = d3.mean(y); return d3.sum(x, (v, i) => (v - mx) * (y[i] - my)) / Math.sqrt(d3.sum(x, (v) => (v - mx) ** 2) * d3.sum(y, (v) => (v - my) ** 2)); };
  const bit = (m) => { const r = g(m); return `${NAME[m]}: amplification with weight ρ ${num(sp(r.map((q) => q.amp_max), r.map((q) => q.weight_smote)), 2)}, weight with effect ρ ${num(sp(r.map((q) => q.weight_smote), r.map((q) => q.log_ratio)), 2)}`; };
  const rng = (a, f) => { const x = f(d3.min(a)), y = f(d3.max(a)); return x === y ? x : `${x} to ${y}`; };
  const big = [...g('ffd'), ...g('bert_fraud')].filter((r) => r.weight_smote > 0.8);
  return `${bit('ffd')}. ${bit('bert_fraud')}. ` + (big.length ? `In ${big.length} runs the most amplified client held over 80% of the final weight (${rng(big.map((r) => r.weight_none * 100), (v) => v.toFixed(0) + '%')} without SMOTE). AUPRC changed by ${rng(big.map((r) => (Math.exp(r.log_ratio) - 1) * 100), (v) => chg(v, 'rel'))} there.` : 'In no run did the most amplified client hold over 80% of the final weight.');
});
draw('chain', ['mediation', 'results'], (el, p, rows, res) => {
  const I = idx(res), r = rows.filter((q) => q.dataset === p.dataset).map((q) => ({...q, e: change(I, 'smote_noniid', q.seed, q.dataset, q.model, 'test_auprc', p.unit).v}));
  el.replaceChildren();
  const mk = (t) => { const b = E('div', 'ts-plot'); el.append(E('div', '', E('p', 'ts-sub', t), b)); return b; };
  const a = mk('Amplification and final weight'), b = mk('Final weight and SMOTE effect');
  const key = E('div', 'ts-key', E('span', '', sw('ffd'), 'FFD'), E('span', '', sw('bert_fraud'), 'FT-Transformer')); key.style.gridColumn = '1/-1'; key.style.margin = '0'; el.append(key);
  const lines = (q) => [`${NAME[q.model]}, seed ${q.seed}`, `Amplification ${times(q.amp_max)}`, `Weight ${(q.weight_smote * 100).toFixed(0)}% (${(q.weight_none * 100).toFixed(0)}% without SMOTE)`, `Change ${chg(q.e, p.unit)}`];
  const pc = (v) => d3.format('.0%')(v);
  scatter(a, {h: 260, log: true, yDom: [0, 1], xf: gfmt, yf: pc, xl: 'Largest amplification', label: 'Amplification against final aggregation weight', pts: r.map((q) => ({seed: q.seed, x: q.amp_max, y: q.weight_smote, color: `var(--m-${q.model})`, lines: lines(q)}))});
  let [lo, hi] = d3.extent([0, ...r.map((q) => q.e)]); const pad = (hi - lo) * 0.07;
  scatter(b, {h: 260, yDom: [lo - pad, hi + pad], xf: pc, yf: fmtU(p.unit).tick, xl: "Most amplified client's final weight", label: 'Final weight against SMOTE effect', pts: r.map((q) => ({seed: q.seed, x: q.weight_smote, y: q.e, color: `var(--m-${q.model})`, lines: lines(q)}))});
});

/* ---------- scorecard ---------- */
const v = (V, id) => V.find((r) => r.id === id);
for (const i of [1, 2, 3, 4]) draw('v' + i, ['verdicts'], (el, p, V) => { const r = v(V, 'H' + i), moot = i === 4 && v(V, 'H1').verdict === 'refuted' && r.verdict === 'confirmed'; el.replaceChildren(E('span', 'ts-pill ' + (moot ? 'partly' : r.verdict), moot ? 'Confirmed, but moot' : r.verdict[0].toUpperCase() + r.verdict.slice(1))); });
say('h1', ['verdicts'], (p, V) => { const r = v(V, 'H1'); return `FFD ρ ${num(r.ffd_rho, 2)} (p ${pv(r.ffd_p)}), FT-Transformer ρ ${num(r.bert_rho, 2)} (p ${pv(r.bert_p)}). Right direction, but neither reaches p < 0.05.`.replace(r.verdict === 'refuted' ? /^$/ : / Right direction.*$/, ''); });
say('h2', ['verdicts'], (p, V) => { const r = v(V, 'H2'), o = (pre) => PAR.slice().reverse().map((q) => ({n: q.name, v: r[pre + q.id]})), by = (a) => [...a].sort((x, y) => Math.abs(y.v) - Math.abs(x.v)), s = by(o('slope_')), z = by(o('no42_')), flip = s.some((q, i) => q.n !== z[i].n); const t = (a) => a.map((q) => `${q.n} ${num(q.v, 2)}`).join(', '); return `Change in log AUPRC per tenfold amplification: ${t(s)}. ${flip ? `Without seed 42 the order changes: ${t(z)}.` : 'The order is the same without seed 42.'}`; });
say('h3', ['verdicts', 'tests'], (p, V, t) => { const r = v(V, 'H3'), g = r.best_generic, f = T(t, 'baf', 'ffd', g), b = T(t, 'baf', 'bert_fraud', g), fa = T(t, 'baf', 'ffd', 'amp_max'); return `Mean |ρ| is ${r.amp_max.toFixed(2)} for amplification and ${r.best_generic_rho.toFixed(2)} for the best generic metric (${low(PM[g])}). That metric does better for FFD (${num(f.rho, 2)} against ${num(fa.rho, 2)}) and worse for FT-Transformer (${num(b.rho, 2)}).`.replace(Math.abs(f.rho) > Math.abs(fa.rho) ? /^$/ : / That metric.*$/, ''); });
say('h4', ['verdicts'], (p, V) => { const r = v(V, 'H4'); return `Without seed 42, ρ is ${num(r.ffd_rho, 2)} and ${num(r.bert_rho, 2)} (p ${pv(r.ffd_p)} and ${pv(r.bert_p)}). ${v(V, 'H1').verdict === 'refuted' ? 'The first prediction failed with seed 42 and without it, so this supports nothing.' : ''}`; });

/* ---------- notes ---------- */
draw('notes', ['checks'], (el, p, c) => { const x = table('', [{t: 'Check', l: 1}, 'Result'], c.map((r) => ({cells: [r.label, r.id === 'min_q' ? Number(r.value).toFixed(2) : typeof r.value === 'number' ? int(r.value) : String(r.value)]}))); x.style.maxWidth = '640px'; el.replaceChildren(x); });
