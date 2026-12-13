// Model ranking page. Text known in advance is in index.html; scripts draw only what data decides.
const RK = {
  ORDER: ['gbm', 'fedxgbllr', 'lr', 'svm', 'ffd', 'bert_fraud'],
  LABEL: {lr: 'LR', svm: 'SVM', ffd: 'FFD', bert_fraud: 'FT-Transformer', gbm: 'GBM', fedxgbllr: 'FedXGBllr'},
  PAR: {lr: 'fedavg', svm: 'fedavg', ffd: 'acc_weighted', bert_fraud: 'acc_weighted', gbm: 'best_model', fedxgbllr: 'tree_ensemble'},
  PARNAME: {best_model: 'Best-model selection', tree_ensemble: 'Tree ensemble', fedavg: 'FedAvg', acc_weighted: 'Accuracy-weighted FedAvg'},
  SQUARE: {svm: true, bert_fraud: true},
  DS: {paysim: 'PaySim', creditcard: 'ULB', baf: 'BAF'},
  COND: {centralized: 'Centralized', iid: 'IID', noniid: 'Non-IID'},
  ARM: {none: 'no SMOTE', smote: 'SMOTE'},
  VARIANT: {median: 'Seed median', seed42: 'Seed 42 alone', within_seed: 'Mean of within-seed ranks'},
  KIND: {worst_rank: 'Worst rank', max_regret: 'Max regret'},
  scope: 'B',
  pscope: 'B',
};
window.RK = RK;
RK.block = (b) => { const [d, c, a] = String(b).split('/'); return `${RK.DS[d] ?? d} ${RK.COND[c] ?? c} ${RK.ARM[a] ?? a}`; };
RK.f = (nd) => (v) => (v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(nd));
RK.f2 = RK.f(2); RK.f3 = RK.f(3);
RK.p = (v) => (v == null ? '—' : +v < 0.001 ? (+v).toExponential(1) : (+v).toFixed(3));
RK.td = (tr, text, cls) => { const td = tr.insertCell(); td.textContent = text; if (cls) td.className = cls; return td; };
RK.modelCell = (tr, entry, label) => {
  const td = tr.insertCell(); const s = document.createElement('span'); s.className = 'rk-model';
  const i = document.createElement('i'); i.className = `rk-dot rk-p-${RK.PAR[entry]}${RK.SQUARE[entry] ? ' sq' : ''}`;
  s.append(i, document.createTextNode(label ?? RK.LABEL[entry] ?? entry)); td.append(s); return td;
};
RK.rows = (id) => { const d = dash.data(id); return d.status === 'ok' && Array.isArray(d.data) ? d.data : null; };
RK.fail = (el, id, cols) => {
  const st = dash.data(id).status;
  el.classList.remove('dash-skeleton');
  const msg = st === 'error' ? 'This table could not load.' : '';
  if (el.tagName === 'TBODY') {
    el.replaceChildren();
    if (msg) { const tr = el.insertRow(); const td = tr.insertCell(); td.colSpan = cols || 1; td.className = 'rk-msg'; td.textContent = msg; }
  } else {
    el.replaceChildren();
    if (msg) { const p = document.createElement('p'); p.className = 'rk-msg'; p.textContent = msg.replace('table', 'chart'); el.append(p); } else el.textContent = '—';
  }
};
RK.css = (el, name) => getComputedStyle(el).getPropertyValue(name).trim();
RK.tip = (el) => { let t = el.querySelector(':scope > .rk-tip'); if (!t) { t = document.createElement('div'); t.className = 'rk-tip'; t.hidden = true; el.append(t); } return t; };
RK.showTip = (el, tip, lines, x, y) => {
  tip.replaceChildren(...lines.map(([k, v]) => { const d = document.createElement('div'); if (k) { const s = document.createElement('span'); s.className = 'k'; s.textContent = k + ' '; d.append(s); } const b = document.createElement('b'); b.textContent = v; d.append(b); return d; }));
  tip.hidden = false;
  const w = el.clientWidth, tw = tip.offsetWidth;
  tip.style.left = `${Math.max(0, Math.min(w - tw, x + 12))}px`; tip.style.top = `${Math.max(0, y - tip.offsetHeight - 8)}px`;
};

// ---- scope buttons: listen and set attributes only -------------------------
document.querySelectorAll('.rk-segbtn[data-scope]').forEach((btn) => btn.addEventListener('click', () => {
  RK.scope = btn.dataset.scope;
  document.querySelectorAll('.rk-segbtn[data-scope]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
  document.querySelectorAll('#rk-cnote').forEach((n) => { n.hidden = !/^C_|_none|_smote/.test(RK.scope); });
  dash.draw('summary'); dash.draw('scatter');
}));
document.querySelectorAll('.rk-segbtn[data-pscope]').forEach((btn) => btn.addEventListener('click', () => {
  RK.pscope = btn.dataset.pscope;
  document.querySelectorAll('.rk-segbtn[data-pscope]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
  dash.draw('pairs');
}));

// ---- headline --------------------------------------------------------------
dash.calc('lead', {
  inputs: ['summary'],
  title: 'Headline, scope B',
  description: 'Model with the lowest mean rank and model with the smallest max regret over the 11 federated blocks.',
  fn: (summary) => {
    const b = summary.filter((r) => r.scope === 'B');
    if (!b.length) return [];
    const avg = b.reduce((m, r) => (r.mean_rank < m.mean_rank ? r : m));
    const rob = b.reduce((m, r) => (r.max_regret < m.max_regret ? r : m));
    return [{best_avg: avg.model, best_avg_rank: +avg.mean_rank.toFixed(2), best_avg_p1: Math.round(avg.p_first * 100),
      robust: rob.model, robust_regret: +(rob.max_regret * 100).toFixed(1), robust_block: rob.max_regret_block}];
  },
});
const leadDraw = (name, field, fmt) => dash.draw(name, (el) => {
  const r = RK.rows('lead');
  el.classList.remove('dash-skeleton');
  el.textContent = r && r.length ? fmt(r[0][field]) : '—';
});
leadDraw('leadAvg', 'best_avg', String);
leadDraw('leadAvgRank', 'best_avg_rank', (v) => v.toFixed(2));
leadDraw('leadAvgP1', 'best_avg_p1', (v) => `${v}%`);
leadDraw('leadRob', 'robust', String);
leadDraw('leadRobReg', 'robust_regret', (v) => `${v.toFixed(1)}%`);
leadDraw('leadRobBlock', 'robust_block', RK.block);

// ---- scorecard ---------------------------------------------------------------
dash.draw('scorecard', (el) => {
  const rows = RK.rows('scorecard'); if (!rows) return RK.fail(el, 'scorecard', 4);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.td(tr, r.id); RK.td(tr, r.prediction, 'rk-pred');
    const td = tr.insertCell(); const c = document.createElement('span');
    const v = String(r.verdict);
    c.className = 'rk-chip ' + (v.startsWith('confirmed') ? 'ok' : v.startsWith('refuted') ? 'bad' : v.startsWith('partly') ? 'mid' : 'none');
    c.textContent = v; td.append(c);
    RK.td(tr, r.evidence, 'rk-ev');
  });
});

// ---- summary table and scatter ----------------------------------------------
dash.draw('summary', (el) => {
  const rows = RK.rows('summary'); if (!rows) return RK.fail(el, 'summary', 9);
  el.replaceChildren();
  rows.filter((r) => r.scope === RK.scope).sort((a, b) => a.mean_rank - b.mean_rank).forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.modelCell(tr, r.entry, r.model);
    RK.td(tr, RK.PARNAME[r.paradigm] ?? r.paradigm);
    RK.td(tr, RK.f2(r.mean_rank), 'num');
    RK.td(tr, `${RK.f2(r.mean_rank_ci_lo)}–${RK.f2(r.mean_rank_ci_hi)}`, 'num');
    RK.td(tr, RK.f2(r.p_first), 'num');
    RK.td(tr, RK.f3(r.mean_regret), 'num');
    RK.td(tr, RK.f3(r.max_regret), 'num');
    RK.td(tr, RK.block(r.max_regret_block));
    RK.td(tr, String(r.worst_rank), 'num');
  });
});

dash.draw('scatter', (el) => {
  const all = RK.rows('summary'); if (!all) return RK.fail(el, 'summary');
  el.classList.remove('dash-skeleton');
  const rows = all.filter((r) => r.scope === RK.scope);
  el.replaceChildren();
  const W = Math.max(280, el.clientWidth), H = 300, m = {t: 12, r: 16, b: 42, l: 48};
  const x = d3.scaleLinear().domain([1, 6]).range([m.l, W - m.r]);
  const ymax = Math.max(0.3, d3.max(rows, (r) => r.max_regret) * 1.15);
  const y = d3.scaleLinear().domain([0, ymax]).nice().range([H - m.b, m.t]);
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', `Mean rank against max regret for six models, scope ${RK.scope}`);
  svg.append('g').attr('class', 'rk-grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat(''));
  svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('d')));
  svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.1f')));
  svg.append('text').attr('class', 'rk-axislab').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('Mean rank (1 = best), 95% interval');
  svg.append('text').attr('class', 'rk-axislab').attr('transform', `translate(12,${(m.t + H - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Max regret');
  const g = svg.selectAll('g.pt').data(rows).join('g').attr('class', 'pt');
  g.append('line').attr('x1', (r) => x(r.mean_rank_ci_lo)).attr('x2', (r) => x(r.mean_rank_ci_hi)).attr('y1', (r) => y(r.max_regret)).attr('y2', (r) => y(r.max_regret))
    .style('stroke', (r) => `var(--rk-p-${r.paradigm})`).style('stroke-width', 3).style('stroke-opacity', 0.45).style('stroke-linecap', 'round');
  g.each(function (r) {
    const s = d3.select(this), cx = x(r.mean_rank), cy = y(r.max_regret);
    const mk = RK.SQUARE[r.entry] ? s.append('rect').attr('x', cx - 5).attr('y', cy - 5).attr('width', 10).attr('height', 10).attr('rx', 2) : s.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 5.5);
    mk.style('fill', `var(--rk-p-${r.paradigm})`).style('stroke', 'var(--color-bg)').style('stroke-width', 2);
  });
  // labels: right of the point, nudged apart vertically
  const labs = rows.map((r) => ({r, x: x(r.mean_rank) + 9, y: y(r.max_regret) - 8, left: x(r.mean_rank) > W - 110}));
  labs.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labs.length; i++) for (let j = 0; j < i; j++) {
    if (Math.abs(labs[i].x - labs[j].x) < 90 && labs[i].y - labs[j].y < 13) labs[i].y = labs[j].y + 13;
  }
  svg.selectAll('text.rk-lab').data(labs).join('text').attr('class', 'rk-lab').attr('x', (l) => (l.left ? l.x - 18 : l.x)).attr('y', (l) => l.y)
    .attr('text-anchor', (l) => (l.left ? 'end' : 'start')).text((l) => l.r.model);
  const tip = RK.tip(el);
  g.append('circle').attr('cx', (r) => x(r.mean_rank)).attr('cy', (r) => y(r.max_regret)).attr('r', 16).style('fill', 'transparent')
    .on('pointerenter pointermove', (ev, r) => {
      const [px, py] = d3.pointer(ev, el);
      RK.showTip(el, tip, [['', r.model], ['Mean rank', `${RK.f2(r.mean_rank)} (${RK.f2(r.mean_rank_ci_lo)}–${RK.f2(r.mean_rank_ci_hi)})`], ['P(#1)', RK.f2(r.p_first)],
        ['Max regret', `${RK.f3(r.max_regret)}, ${RK.block(r.max_regret_block)}`], ['Mean regret', RK.f3(r.mean_regret)]], px, py);
    }).on('pointerleave', () => { tip.hidden = true; });
});

// ---- per-arm ranks -------------------------------------------------------------
dash.draw('arms', (el) => {
  const rows = RK.rows('arms'); if (!rows) return RK.fail(el, 'arms', 4);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.entry;
    RK.modelCell(tr, r.entry, r.model);
    RK.td(tr, RK.f2(r.mean_rank_no_smote_6), 'num'); RK.td(tr, RK.f2(r.mean_rank_smote_5), 'num'); RK.td(tr, RK.f2(r.mean_rank_pooled_11), 'num');
  });
});

// ---- Friedman table and CD diagrams ---------------------------------------------
dash.draw('friedman', (el) => {
  const rows = RK.rows('friedman'); if (!rows) return RK.fail(el, 'friedman', 6);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.scope;
    RK.td(tr, r.scope); RK.td(tr, String(r.N), 'num'); RK.td(tr, RK.f2(r.chi2_F), 'num'); RK.td(tr, RK.f2(r.F_ID), 'num');
    RK.td(tr, RK.p(r.p_F), 'num'); RK.td(tr, RK.f3(r.CD), 'num');
  });
});

dash.draw('cd', (el) => {
  const sc = el.dataset.scope;
  const S = RK.rows('summary'), F = RK.rows('friedman');
  if (!S || !F) return RK.fail(el, S ? 'friedman' : 'summary');
  el.classList.remove('dash-skeleton');
  const rows = S.filter((r) => r.scope === sc).sort((a, b) => a.mean_rank - b.mean_rank);
  const fr = F.find((r) => r.scope === sc);
  el.replaceChildren();
  if (!fr || rows.length !== 6) { el.textContent = '—'; return; }
  const W = Math.max(300, el.clientWidth), lab = W < 420 ? 96 : 130, H = 150, axisY = 44;
  const x = d3.scaleLinear().domain([1, 6]).range([lab, W - lab]);
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', `Critical difference diagram, scope ${sc}: CD ${RK.f2(fr.CD)}`);
  svg.append('g').attr('transform', `translate(0,${axisY})`).call(d3.axisTop(x).ticks(5).tickFormat(d3.format('d')));
  // CD bar
  svg.append('line').attr('x1', x(1)).attr('x2', x(1 + fr.CD)).attr('y1', 10).attr('y2', 10).style('stroke', 'var(--color-fg)').style('stroke-width', 2);
  svg.append('text').attr('class', 'rk-lab').attr('x', x(1 + fr.CD) + 6).attr('y', 14).text(`CD ${RK.f2(fr.CD)}`);
  // tie offsets
  const pos = new Map();
  rows.forEach((r) => {
    const tie = rows.filter((o) => Math.abs(o.mean_rank - r.mean_rank) < 1e-9);
    pos.set(r.entry, x(r.mean_rank) + (tie.indexOf(r) - (tie.length - 1) / 2) * 5);
  });
  // non-separable runs
  const runs = [];
  for (let i = 0; i < 6; i++) { let j = i; while (j + 1 < 6 && rows[j + 1].mean_rank - rows[i].mean_rank < fr.CD) j++; if (j > i) runs.push([i, j]); }
  const keep = runs.filter((r) => !runs.some((o) => o !== r && o[0] <= r[0] && r[1] <= o[1]));
  keep.forEach(([i, j], k) => svg.append('line').attr('x1', x(rows[i].mean_rank) - 3).attr('x2', x(rows[j].mean_rank) + 3)
    .attr('y1', axisY + 10 + k * 6).attr('y2', axisY + 10 + k * 6).style('stroke', 'var(--color-fg)').style('stroke-width', 3).style('stroke-linecap', 'round'));
  const side = (list, left) => list.forEach((r, i) => {
    const yy = axisY + 38 + i * 22, px = pos.get(r.entry), ex = left ? lab - 6 : W - lab + 6;
    svg.append('path').attr('d', `M${px},${axisY}V${yy}H${ex}`).style('fill', 'none').style('stroke', `var(--rk-p-${r.paradigm})`).style('stroke-width', 1.5);
    svg.append('circle').attr('cx', px).attr('cy', axisY).attr('r', 4).style('fill', `var(--rk-p-${r.paradigm})`).style('stroke', 'var(--color-bg)').style('stroke-width', 1.5);
    svg.append('text').attr('class', 'rk-lab').attr('x', left ? ex - 4 : ex + 4).attr('y', yy + 4).attr('text-anchor', left ? 'end' : 'start')
      .text(left ? `${r.model} ${RK.f2(r.mean_rank)}` : `${RK.f2(r.mean_rank)} ${r.model}`);
  });
  side(rows.slice(0, 3), true); side(rows.slice(3).reverse(), false);
});

// ---- heatmap ---------------------------------------------------------------------
dash.draw('heat', (el) => {
  const rows = RK.rows('blockranks'); if (!rows) return RK.fail(el, 'blockranks');
  el.classList.remove('dash-skeleton');
  el.replaceChildren();
  const blocks = [];
  ['paysim', 'creditcard', 'baf'].forEach((d) => ['centralized', 'iid', 'noniid'].forEach((c) => ['none', 'smote'].forEach((a) => {
    const b = `${d}/${c}/${a}`; if (rows.some((r) => r.block === b)) blocks.push(b);
  })));
  const by = new Map(rows.map((r) => [`${r.block}|${r.entry}`, r]));
  const W = Math.max(760, el.clientWidth), lab = 118, top = 64, ch = 40, H = top + ch * 6 + 26;
  const cw = (W - lab) / blocks.length;
  const c1 = RK.css(el, '--rk-heat-1') || '#1b4f8f', c6 = RK.css(el, '--rk-heat-6') || '#eef4fb';
  const col = d3.scaleLinear().domain([1, 6]).range([c1, c6]).interpolate(d3.interpolateLab);
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
    .attr('aria-label', 'Rank of each model in each of the 16 blocks');
  blocks.forEach((b, j) => {
    const [d, c, a] = b.split('/'), prev = j ? blocks[j - 1].split('/') : [];
    const xx = lab + j * cw;
    if (prev[0] !== d) {
      const n = blocks.filter((o) => o.startsWith(d + '/')).length;
      svg.append('text').attr('class', 'rk-lab').attr('x', xx + (n * cw) / 2).attr('y', 14).attr('text-anchor', 'middle').style('font-weight', 600).text(RK.DS[d]);
    }
    if (prev[0] !== d || prev[1] !== c) {
      const n = blocks.filter((o) => o.startsWith(`${d}/${c}/`)).length;
      svg.append('text').attr('class', 'rk-axislab').attr('x', xx + (n * cw) / 2).attr('y', 34).attr('text-anchor', 'middle').text(RK.COND[c]);
    }
    svg.append('text').attr('class', 'rk-axislab').attr('x', xx + cw / 2).attr('y', 54).attr('text-anchor', 'middle').text(a === 'none' ? 'no SM.' : 'SMOTE');
  });
  const tip = RK.tip(el);
  RK.ORDER.forEach((e, i) => {
    const yy = top + i * ch;
    svg.append('rect').attr('x', 0).attr('y', yy + 8).attr('width', 4).attr('height', ch - 16).attr('rx', 2).style('fill', `var(--rk-p-${RK.PAR[e]})`);
    svg.append('text').attr('class', 'rk-lab').attr('x', 10).attr('y', yy + ch / 2 + 4).text(RK.LABEL[e]);
    blocks.forEach((b, j) => {
      const r = by.get(`${b}|${e}`); if (!r) return;
      const xx = lab + j * cw, strong = r.rank_mean <= 2.5;
      const g = svg.append('g');
      g.append('rect').attr('x', xx + 1).attr('y', yy + 1).attr('width', cw - 2).attr('height', ch - 2).style('fill', col(r.rank_mean));
      const ink = strong ? 'var(--rk-heat-ink-dark)' : 'var(--color-fg)';
      g.append('text').attr('x', xx + cw / 2).attr('y', yy + 17).attr('text-anchor', 'middle').style('fill', ink).style('font-size', '13px').style('font-weight', 500).text(d3.format('~g')(r.rank_mean));
      g.append('text').attr('x', xx + cw / 2).attr('y', yy + 31).attr('text-anchor', 'middle').style('fill', ink).style('font-size', '10px').text(RK.f3(r.seed_mean));
      g.on('pointerenter pointermove', (ev) => {
        const [px, py] = d3.pointer(ev, el);
        RK.showTip(el, tip, [['', `${RK.LABEL[e]}, ${RK.block(b)}`], ['Rank, 10 seeds', d3.format('~g')(r.rank_mean)], ['Rank, seed 42', d3.format('~g')(r.rank_seed42)],
          ['Mean of within-seed ranks', RK.f2(r.rank_within_seed_mean)], ['Mean AUPRC', RK.f3(r.seed_mean)], ['Regret', RK.f3(r.regret)]], px, py);
      }).on('pointerleave', () => { tip.hidden = true; });
    });
  });
  // dataset separators
  blocks.forEach((b, j) => { if (j && blocks[j - 1].split('/')[0] !== b.split('/')[0]) svg.append('line').attr('x1', lab + j * cw).attr('x2', lab + j * cw).attr('y1', top - 4).attr('y2', top + 6 * ch + 4).style('stroke', 'var(--color-bg)').style('stroke-width', 4); });
  svg.append('text').attr('class', 'rk-axislab').attr('x', lab).attr('y', H - 6).text('FedXGBllr’s centralized cells are plain XGBoost.');
});

// ---- pairwise tests ------------------------------------------------------------
dash.draw('pairs', (el) => {
  const rows = RK.rows('pairs'); if (!rows) return RK.fail(el, 'pairs', 8);
  el.replaceChildren();
  rows.filter((r) => r.scope === RK.pscope).sort((a, b) => a.p_holm - b.p_holm).forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.td(tr, r.a); RK.td(tr, r.b); RK.td(tr, RK.f3(r.median_diff_a_minus_b), 'num');
    RK.td(tr, `${r.blocks_a_higher} / ${r.blocks_b_higher}`, 'num');
    RK.td(tr, RK.p(r.p_raw), 'num'); RK.td(tr, RK.p(r.p_holm), 'num');
    RK.td(tr, r.separable_holm ? 'separable' : 'not separable', r.separable_holm ? 'rk-yes' : 'rk-no');
    RK.td(tr, r.separable_nemenyi ? 'separable' : 'not separable', r.separable_nemenyi ? 'rk-yes' : 'rk-no');
  });
});

// ---- within-block groups -------------------------------------------------------
dash.draw('groups', (el) => {
  const rows = RK.rows('groups'); if (!rows) return RK.fail(el, 'groups', 3);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.block;
    RK.td(tr, RK.block(r.block)); RK.td(tr, r.groups); RK.td(tr, String(r.n_separable_pairs), 'num');
  });
});

// ---- seed 42 -------------------------------------------------------------------
dash.draw('sensitivity', (el) => {
  const rows = RK.rows('sensitivity'); if (!rows) return RK.fail(el, 'sensitivity', 5);
  el.replaceChildren();
  rows.filter((r) => ['A', 'B', 'B_none', 'B_smote', 'C_PaySim', 'C_ULB', 'C_BAF'].includes(r.scope)).forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.td(tr, r.scope.replace('_', ' ')); RK.td(tr, RK.VARIANT[r.variant] ?? r.variant); RK.td(tr, RK.f3(r.kendall_tau), 'num');
    RK.td(tr, String(r.n_discordant_pairs), 'num'); RK.td(tr, r.discordant_pairs || '—');
  });
});
dash.draw('flips42', (el) => {
  const rows = RK.rows('flips42'); if (!rows) return RK.fail(el, 'flips42', 4);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.td(tr, RK.block(r.block)); RK.td(tr, r.entry); RK.td(tr, d3.format('~g')(r.rank_10seed), 'num'); RK.td(tr, d3.format('~g')(r.rank_variant), 'num');
  });
});

// ---- leave one dataset out -----------------------------------------------------
dash.draw('lodo', (el) => {
  const rows = RK.rows('lodo'); if (!rows) return RK.fail(el, 'lodo', 9);
  el.replaceChildren();
  const keys = [...new Set(rows.map((r) => `${r.scope}|${r.dropped}`))];
  keys.forEach((k) => {
    const [sc, dr] = k.split('|');
    const rr = rows.filter((r) => r.scope === sc && r.dropped === dr);
    const min = d3.min(rr, (r) => r.mean_rank);
    const tr = el.insertRow();
    RK.td(tr, sc); RK.td(tr, dr); RK.td(tr, String(rr[0].n_blocks), 'num');
    ['lr', 'svm', 'ffd', 'bert_fraud', 'gbm', 'fedxgbllr'].forEach((e) => {
      const r = rr.find((o) => o.entry === e);
      const td = tr.insertCell(); td.className = 'num';
      if (!r) { td.textContent = '—'; return; }
      const t = document.createElement(Math.abs(r.mean_rank - min) < 1e-9 ? 'b' : 'span');
      t.textContent = RK.f2(r.mean_rank);
      t.dataset.source = 'lodo'; t.dataset.field = 'mean_rank'; t.dataset.where = `id=${encodeURIComponent(r.id)}`;
      td.append(t);
    });
  });
});

// ---- GBM flags -----------------------------------------------------------------
dash.draw('gbmflags', (el) => {
  const rows = RK.rows('gbmflags'); if (!rows) return RK.fail(el, 'gbmflags', 9);
  el.replaceChildren();
  rows.forEach((r) => {
    const tr = el.insertRow(); tr.dataset.key = r.id;
    RK.td(tr, r.scope.replace('_', ' ')); RK.td(tr, RK.KIND[r.kind] ?? r.kind); RK.td(tr, RK.block(r.block));
    RK.td(tr, r.no_smote_ulb_or_paysim ? 'yes' : 'no'); RK.td(tr, r.seeds_one_tree);
    RK.td(tr, String(r.seeds_with_p1_rows), 'num'); RK.td(tr, String(r.seeds_p1_measured), 'num');
    RK.td(tr, r.median_p1_rows == null ? '—' : d3.format('~g')(r.median_p1_rows), 'num');
    RK.td(tr, r.saturated_one_tree_case ? 'yes' : 'no', r.saturated_one_tree_case ? 'rk-yes' : 'rk-no');
  });
});
