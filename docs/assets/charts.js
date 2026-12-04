/* charts.js: the article's figures as plain SVG from window.DRAFT (gen_draft.py). One y axis per chart, direct labels,
   hover tooltips; ours = page orange, PEAR = dark neutral grey, other policies = light grey; benchmark rows carry the
   colour of their test setting (fit / unseen tasks / unseen arm + tasks). */
(function () {
  const D = window.DRAFT, NS = 'http://www.w3.org/2000/svg';
  const C = { ours: '#ff5a1f', pear: '#6b7178', vla: '#b4b8be', vlm: '#8f949b', base: '#b4b8be', fit: '#7393b6', unseen: '#43618a', ood: '#1c3152',
    ink: '#15171a', mut: '#6b7178', rule: '#e7e7e4' };
  // the three test-setting colours come from the page's CSS tokens (--fit / --unseen / --ood), so a palette change is CSS only
  ['fit', 'unseen', 'ood'].forEach(k => { const v = getComputedStyle(document.documentElement).getPropertyValue('--' + k).trim(); if (v) C[k] = v; });
  const BN = Object.fromEntries(D.bench.map(b => [b.id, b]));
  const int = v => Math.round(v).toLocaleString('en-US');  // 1,012
  // on <text>, fill / font-size / font-weight go into the inline style: the page CSS (.chart text, .val, .ax) would override plain attributes
  const TEXT_FILLS = new Set(['#fff', '#ffffff', '#15803d', C.ink, C.mut]);
  const TXT = { fill: 'fill', 'font-size': 'font-size', 'font-weight': 'font-weight' };
  const el = (tag, at, parent, text) => { const e = document.createElementNS(NS, tag);
    // text wears text colours only (ink / muted / white on dark marks / the green gain); a series colour on text is dropped
    for (const k in at) { if (tag === 'text' && k === 'fill' && !TEXT_FILLS.has(String(at[k]).toLowerCase())) continue;
      if (tag === 'text' && TXT[k]) e.style.setProperty(TXT[k], typeof at[k] === 'number' && k === 'font-size' ? at[k] + 'px' : String(at[k])); else e.setAttribute(k, at[k]); } if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const f1 = v => (Math.round(v * 10) / 10).toFixed(1), f2 = v => v.toFixed(2);
  // motion (theme.css): a mark gets a class (bx = bar growing rightwards, by = bar growing upwards, fxslide = slides in by
  // --dx, fxpop = pops in, fxdraw = line drawn over --len, fxv / fxfade = fades in) and timing variables (--t0 delay,
  // --dur length, in s). Nothing moves until theme.js marks the chart as scrolled into view (.chart.in); without theme.css
  // the classes do nothing. Race charts: a bar's growing time is proportional to its value (a constant speed).
  const fx = (e, cls, vars) => { if (!e) return e; cls.split(' ').forEach(c => e.classList.add(c));
    for (const k in vars || {}) e.style.setProperty('--' + k, typeof vars[k] === 'number' ? (k === 'dx' || k === 'len' ? vars[k] + 'px' : vars[k].toFixed(3) + 's') : vars[k]);
    return e; };
  // user 12-04: a gain as a chip instead of a run of green text: a rounded light-green pill, the number bold green, the
  // rest grey, optionally a dot in the comparator's colour; parts = [[text, bold?]]; returns { g, w }
  function chip(svg, x, cy, parts, o = {}) {
    const good = o.good !== false, H = 22, padL = o.dot ? 21 : 10, padR = 10, g = el('g', {}, svg);
    const bg = el('rect', { y: cy - H / 2, height: H, rx: H / 2, fill: good ? '#e8f6ed' : '#f1f2f3', stroke: good ? 'rgba(21,128,61,.28)' : '#d9dbde', 'stroke-width': 1 }, g);
    const dot = o.dot ? el('circle', { cy, r: 4.5, fill: o.dot }, g) : null, t = el('text', { y: cy + 4.5 }, g);
    parts.forEach(([txt, b]) => { el('tspan', {}, t, txt).style.cssText = b ? `fill:${good ? '#15803d' : C.ink};font:800 13px Inter,sans-serif` : 'fill:#4b5056;font:600 12.5px Inter,sans-serif'; });
    const tw = t.getComputedTextLength() || parts.reduce((a, [txt]) => a + txt.length * 7, 0), w = padL + tw + padR, x0 = o.anchor === 'end' ? x - w : x;
    bg.setAttribute('x', x0); bg.setAttribute('width', w); t.setAttribute('x', x0 + padL); if (dot) dot.setAttribute('cx', x0 + 11);
    if (o.t0 != null) fx(g, 'fxv', { t0: o.t0 });
    return { g, w };
  }
  const ppParts = (d, name) => [[`${d >= 0 ? '+' : '−'}${f1(Math.abs(d))} pp`, 1], [` vs ${name}`]];
  // charts are laid out at their container's real width (fixed font sizes), never narrower than their design width
  // v2 page (12-03): window.CHART_ZOOM > 1 draws every chart in a narrower box that the browser scales up, so marks,
  // lines and labels come out that much bigger; 1 (the article) keeps today's sizes
  // phones (user 12-04): each chart is laid out at the card's real width with its own phone layout (row labels above the bars,
  // multi-panel figures 2 x 2, the key in rows at the top, long axis titles wrapped), never a cut-off desktop chart
  const NARROW = () => window.innerWidth < 760, PH = NARROW;
  const inner = host => { const cs = getComputedStyle(host); return Math.round((host.clientWidth || 320) - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0)); };
  const W = (host, min) => PH() ? Math.max(260, inner(host)) : Math.max(min, Math.round((host.clientWidth || min) / (window.CHART_ZOOM || 1)));
  // phone: split a <text> into lines (tspans) of at most maxW; returns the number of lines (always 1 on wider screens)
  function wrap(t, maxW, lh = 15) {
    if (!PH() || (t.getComputedTextLength() || 0) <= maxW) return 1;
    const words = t.textContent.split(' '), x = t.getAttribute('x'); t.textContent = ''; let n = 0, ts = null;
    const line = () => { ts = el('tspan', { x, dy: n ? lh : 0 }, t); n++; }; line();
    for (const wd of words) { const prev = ts.textContent; ts.textContent = prev ? prev + ' ' + wd : wd;
      if (prev && ts.getComputedTextLength() > maxW) { ts.textContent = prev; line(); ts.textContent = wd; } }
    return n;
  }
  // phone: a one-line text that must stay on one line gets a smaller font until it fits
  const shrink = (t, maxW) => { const n = t.getComputedTextLength() || 0; if (PH() && n > maxW) t.style.fontSize = (parseFloat(getComputedStyle(t).fontSize) * maxW / n).toFixed(1) + 'px'; return t; };
  const setH = (svg, h) => { svg._h = Math.ceil(h); svg.setAttribute('viewBox', `0 0 ${svg._w} ${svg._h}`); };

  function frame(host, w, h) {
    host.innerHTML = '';
    const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img' }, host); svg._w = w; svg._h = h;
    const tip = document.createElement('div'); tip.className = 'tip'; host.appendChild(tip);
    // f841397 (user 12-04): the mark under the cursor stays at full strength, the chart's other marks fade (theme.css .hov / .mk / .hot)
    svg.tipOn = (node, html) => {
      node.style.cursor = 'default'; node.classList.add('mk');
      node.addEventListener('mouseenter', () => { svg.classList.add('hov'); node.classList.add('hot'); });
      node.addEventListener('mousemove', ev => { const r = host.getBoundingClientRect(); tip.innerHTML = html; tip.style.opacity = 1;
        tip.style.left = Math.min(r.width - 200, ev.clientX - r.left + 12) + 'px'; tip.style.top = (ev.clientY - r.top + 12) + 'px'; });
      node.addEventListener('mouseleave', () => { tip.style.opacity = 0; svg.classList.remove('hov'); node.classList.remove('hot'); });
    };
    return svg;
  }
  function xAxis(svg, x0, x1, y, ticks, fmt, label) {
    const g = el('g', { class: 'grid' }, svg);
    ticks.forEach(t => { const x = x0 + (x1 - x0) * t.p; el('line', { x1: x, x2: x, y1: 20, y2: y }, g); el('text', { x, y: y + 16, 'text-anchor': 'middle', class: 'ax' }, svg, fmt(t.v)); });
    if (!label) return 1;
    return wrap(el('text', { x: PH() ? svg._w / 2 : (x0 + x1) / 2, y: y + 34, 'text-anchor': 'middle', class: 'ax' }, svg, label), svg._w - 4, 14);
  }
  const L0 = 14;  // phone: left margin of the value axis (room for half of its first tick label)
  const scale = (lo, hi, a, b) => v => a + (b - a) * (v - lo) / (hi - lo);
  const niceTicks = (hi, n) => { const step = [1, 2, 2.5, 5, 10, 20, 25, 50, 100].find(s => hi / s <= n) || 100; const out = []; for (let v = 0; v <= hi + 1e-9; v += step) out.push(v); return out; };

  // horizontal bars: rows [{m, v, k, src}], value axis 0..max
  function hbars(host, rows, { max, min = 0, ticks = null, unit = '%', fmt = f1, label = 'average success rate (%)', left = 190, gain = false }) {
    if (PH()) {  // phone: the name above its bar, the gain on its own line under our bar
      const w = W(host), svg = frame(host, w, 10), x = scale(min, max, L0, w - 58); let y = 4;
      rows.forEach((r, i) => { const col = C[r.k] || C.base;
        const n = wrap(el('text', { x: 0, y: y + 13, class: 'lab' }, svg, r.m), w); y += 19 + (n - 1) * 15;
        const bar = fx(el('rect', { x: L0, y, width: Math.max(2, x(Math.max(min, r.v)) - L0), height: 20, rx: 4, fill: col }, svg), 'bx', { t0: i * 0.04 });
        el('text', { x: x(r.v) + 6, y: y + 14, class: 'val', fill: r.k === 'ours' ? C.ours : C.ink }, svg, fmt(r.v) + unit);
        svg.tipOn(bar, `<b>${r.m}</b>: ${fmt(r.v)}${unit}<br>${r.src || ''}`); y += 20;
        if (gain && r.k === 'ours') { let cx = L0, cy = y + 19;  // the gains as chips under our bar, wrapping
          rows.filter(o => o !== r).forEach(o => { const c = chip(svg, cx, cy, ppParts(r.v - o.v, o.m), { dot: C[o.k] || C.base, good: r.v >= o.v, t0: 0.55 });
            if (cx > L0 && cx + c.w > w) { c.g.setAttribute('transform', `translate(${L0 - cx},28)`); cy += 28; cx = L0 + c.w + 8; } else cx += c.w + 8; });
          y = cy + 6; }
        y += 12; });
      const n = xAxis(svg, L0, w - 58, y, (ticks || niceTicks(max, 5)).map(v => ({ v, p: (v - min) / (max - min) })), v => v, label);
      return setH(svg, y + 40 + (n - 1) * 14);
    }
    const w = W(host, 520), rh = 34, top = 14, right = gain ? 400 : 70, h = top + rows.length * rh + 44;
    const svg = frame(host, w, h), x = scale(min, max, left, w - right);
    xAxis(svg, left, w - right, top + rows.length * rh, (ticks || niceTicks(max, 5)).map(v => ({ v, p: (v - min) / (max - min) })), v => v, label);
    rows.forEach((r, i) => {
      const y = top + i * rh + 6, col = C[r.k] || C.base;
      el('text', { x: left - 10, y: y + 15, 'text-anchor': 'end', class: 'lab' }, svg, r.m);
      const bar = fx(el('rect', { x: left, y, width: Math.max(2, x(Math.max(min, r.v)) - left), height: 22, rx: 4, fill: col }, svg), 'bx', { t0: i * 0.04 });
      el('text', { x: x(r.v) + 6, y: y + 15, class: 'val', fill: r.k === 'ours' ? C.ours : C.ink }, svg, fmt(r.v) + unit);
      svg.tipOn(bar, `<b>${r.m}</b>: ${fmt(r.v)}${unit}<br>${r.src || ''}`);
      // how much Ours exceeds each comparator (user 12-03); user 12-04: a dashed guide where each comparator ends, running
      // down across our bar, and the gaps as chips right of our value
      if (gain && r.k === 'ours') { const others = rows.filter(o => o !== r); let cx = x(r.v) + 62;
        others.forEach(o => { const gx = x(Math.max(min, o.v));
          fx(el('line', { x1: gx, x2: gx, y1: top + rows.indexOf(o) * rh + 28, y2: y + 22, stroke: C.ink, 'stroke-opacity': .5, 'stroke-width': 1.2, 'stroke-dasharray': '3 3' }, svg), 'fxv', { t0: 0.45 }); });
        others.forEach(o => { cx += chip(svg, cx, y + 11, ppParts(r.v - o.v, o.m), { dot: C[o.k] || C.base, good: r.v >= o.v, t0: 0.55 }).w + 8; }); }
    });
  }

  const R = {};
  R['f-round'] = host => {
    // user 12-03: three bars so both speed-ups are visible: PEAR without acceleration (plain autoregressive SGLang, no draft
    // model, no custom kernels: the speed that the measured factors 3.5x and 1.7x imply), PEAR's published deployment, FlashRobo
    const r = D.round, rows = [
      { m: 'Qwen3.8-27B (PEAR)', parts: [r.pear_tok / r.raw_tps, r.exec], k: 'pear' },
      { m: 'Qwen3.8-27B (PEAR), accelerated', parts: [r.pear_tok / r.pear_tps, r.exec], k: 'pear' },
      { m: 'FlashRobo-27B', parts: [r.ours_tok / r.ours_tps, r.exec], k: 'ours' }];
    const think = rows.map(q => q.parts[0]);
    // race: every row starts together and its bar grows at the same speed, so each finishes after a time proportional to its seconds
    const K = 1.5 / Math.max(...rows.map(q => q.parts.reduce((s, p) => s + p, 0)));
    if (PH()) {  // phone: the name above its bar, "14x faster ..." under our bar
      const w = W(host), max = 20, x = scale(0, max, L0, w - 56), svg = frame(host, w, 10); let y = 4;
      rows.forEach((row, i) => { const n = wrap(el('text', { x: 0, y: y + 13, class: 'lab' }, svg, row.m), w); y += 19 + (n - 1) * 15; let a = 0;
        row.parts.forEach((p, j) => { const rc = fx(el('rect', { x: x(a) + (j ? 1 : 0), y, width: Math.max(1, x(a + p) - x(a) - (j ? 1 : 0)), height: 22, rx: 4, fill: j === 0 ? C[row.k] : '#d9dbde' }, svg), 'bx race', { t0: a * K, dur: p * K });
          svg.tipOn(rc, `<b>${row.m}</b> · ${['thinking', 'executing the move'][j]}: ${f2(p)} s`); a += p; });
        fx(el('text', { x: x(a) + 6, y: y + 15, class: 'val' }, svg, f1(a) + ' s'), 'fxv', { t0: a * K }); y += 22;
        if (i === 2) { chip(svg, L0, y + 19, [[`${Math.round(think[0] / think[2])}× faster`, 1], [' thinking than plain PEAR']], { t0: a * K + 0.15 }); y += 34; }
        y += 12; });
      const n = xAxis(svg, L0, w - 56, y, [0, 5, 10, 15, 20].map(v => ({ v, p: v / max })), v => v + ' s', 'seconds per decision round');
      setH(svg, y + 40 + (n - 1) * 14);
      return keyTR(svg, host, w, 15, [['Qwen3.8-27B (PEAR) thinking', C.pear, 'box'], ['FlashRobo-27B thinking', C.ours, 'box'], ['execution', '#d9dbde', 'box']]);
    }
    const w = W(host, 640), left = 270, right = 150, h = 190, max = 20, x = scale(0, max, left, w - right), svg = frame(host, w, h);
    xAxis(svg, left, w - right, 150, [0, 5, 10, 15, 20].map(v => ({ v, p: v / max })), v => v + ' s', 'seconds per decision round');
    const names = ['thinking', 'executing the move'];
    rows.forEach((row, i) => {
      const y = 28 + i * 40; let a = 0;
      el('text', { x: left - 10, y: y + 17, 'text-anchor': 'end', class: 'lab' }, svg, row.m);
      row.parts.forEach((p, j) => {
        const fill = j === 0 ? C[row.k] : '#d9dbde';
        const rc = fx(el('rect', { x: x(a) + (j ? 1 : 0), y, width: Math.max(1, x(a + p) - x(a) - (j ? 1 : 0)), height: 26, rx: 4, fill }, svg), 'bx race', { t0: a * K, dur: p * K });
        svg.tipOn(rc, `<b>${row.m}</b> · ${names[j]}: ${f2(p)} s`); a += p;
      });
      const t = fx(el('text', { x: x(a) + 8, y: y + 17, class: 'val' }, svg, f1(a) + ' s'), 'fxv', { t0: a * K });
      if (i === 2) {  // user 12-03: only the speed-up over plain PEAR, "14× faster" in bold; starts after the value text
        const tw = t.getComputedTextLength() || (f1(a).length + 2) * 8.5;
        chip(svg, x(a) + 8 + tw + 14, y + 13, [[`${Math.round(think[0] / think[2])}× faster`, 1], [' thinking than plain Qwen3.8-27B (PEAR)']], { t0: a * K + 0.15 }); }
    });
    keyTR(svg, host, w, 15, [['Qwen3.8-27B (PEAR) thinking', C.pear, 'box'], ['FlashRobo-27B thinking', C.ours, 'box'], ['execution', '#d9dbde', 'box']]);
  };

  // user 12-04: the second published reference in Fig. 3 (DreamZero) is hatched, so it no longer depends on telling two
  // light greys apart; one pattern per svg (ids must be unique on the page)
  let HID = 0; const HATCH_EDGE = { stroke: '#8f949b', 'stroke-width': 1.2 };
  function hatch(svg) {
    if (svg._hatch) return svg._hatch;
    const id = 'fxhatch' + (++HID), p = el('pattern', { id, width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, el('defs', {}, svg));
    el('rect', { width: 5, height: 5, fill: '#fff' }, p); el('line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: '#a3a8ae', 'stroke-width': 2.2 }, p);
    return (svg._hatch = `url(#${id})`);
  }
  // user 12-04: the coloured strips by each benchmark get a key (they were explained only in the captions and in Section 4)
  const SCEN = [['fit', 'training tasks'], ['unseen', 'unseen tasks'], ['ood', 'unseen arm + tasks']];
  function scenKey(svg, ids) {
    const used = new Set(ids.map(id => BN[id].scen)), w = svg._w, g = el('g', {}, svg); let y = svg._h + 10;
    const t0 = el('text', { x: 0, y, class: 'ax' }, g, 'test setting:'); let a = (t0.getComputedTextLength() || 90) + 14;
    SCEN.filter(([k]) => used.has(k)).forEach(([k, name]) => { const tx = el('text', { x: 0, y, class: 'ax' }, g, name), tw = tx.getComputedTextLength() || name.length * 7;
      if (a + 18 + tw > w) { a = 0; y += 20; }
      el('rect', { x: a, y: y - 10, width: 12, height: 12, rx: 3, fill: C[k] }, g); tx.setAttribute('x', a + 18); a += 18 + tw + 20; });
    setH(svg, y + 8);
  }

  // legend row: [[label, colour, 'dot' | 'box']]
  function legend(svg, x, y, items) {
    let a = x; items.forEach(([t, c, shape]) => {
      if (shape === 'dot') el('circle', { cx: a + 6, cy: y - 4, r: 6, fill: c }, svg); else el('rect', { x: a, y: y - 10, width: 12, height: 12, rx: 3, fill: c }, svg);
      const tx = el('text', { x: a + 18, y, class: 'lab' }, svg, t); a += 18 + Math.max(80, t.length * 7.4) + 22; });
  }
  const OURS = 'FlashRobo-27B (ours)', PEARN = 'PEAR-27B';
  // key in the figure's top-right corner, left of the budget toggle when that floats over the chart (user 12-03:
  // legend and toggle go into the empty top-right of the plot instead of stacking above it)
  function keyTR(svg, host, w, y, items) {
    if (PH()) { svg._key = (svg._key || []).concat(items); return; }
    const seg = host.parentElement && host.parentElement.querySelector(':scope > .seg');
    const segW = seg && getComputedStyle(seg).position === 'absolute' ? seg.offsetWidth * w / (host.clientWidth || w) + 16 : 0;
    const g = el('g', {}, svg); let a = 0;
    items.forEach(([t, c, shape]) => {
      if (shape === 'dot') el('circle', { cx: a + 6, cy: y - 4, r: 6, fill: c }, g);
      else if (shape === 'dash') el('line', { x1: a, x2: a + 24, y1: y - 4, y2: y - 4, stroke: c, 'stroke-width': 1.6, 'stroke-dasharray': '6 4' }, g);
      else if (shape === 'line') el('line', { x1: a, x2: a + 24, y1: y - 4, y2: y - 4, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round' }, g);
      else el('rect', Object.assign({ x: a, y: y - 10, width: 12, height: 12, rx: 3, fill: c }, shape === 'hatch' ? HATCH_EDGE : {}), g);
      const dx = shape === 'dash' || shape === 'line' ? 30 : 18, tx = el('text', { x: a + dx, y, class: 'lab' }, g, t);
      a += dx + Math.max(tx.getComputedTextLength() || 0, t.length * 6.9) + 20;
    });
    a -= 20;
    g.insertBefore(el('rect', { x: -8, y: y - 17, width: a + 16, height: 26, rx: 6, fill: '#fff' }), g.firstChild);
    g.setAttribute('transform', `translate(${w - segW - a - 4},0)`);
  }

  // phone: the chart's key as rows at its top (the chart moved down under it)
  function fin(host) {
    const svg = host && host.querySelector(':scope > svg'); if (!PH() || !svg) return;
    svg.querySelectorAll('text').forEach(t => { if (getComputedStyle(t).fill.replace(/\s/g, '') === 'rgb(255,255,255)') return;
      t.style.paintOrder = 'stroke'; t.style.stroke = '#fff'; t.style.strokeWidth = '3.5px'; t.style.strokeLinejoin = 'round'; });
    if (!svg._key) return;
    const g = el('g', {}); while (svg.firstChild) g.appendChild(svg.firstChild); svg.appendChild(g);
    const k = el('g', {}, svg), w = svg._w; let a = 0, y = 12;
    svg._key.forEach(([t, c, shape]) => { const dx = shape === 'dash' || shape === 'line' ? 30 : 18, tx = el('text', { x: 0, y: 0, class: 'lab' }, k, t), tw = tx.getComputedTextLength() || t.length * 6.9;
      if (a && a + dx + tw > w) { a = 0; y += 21; }
      tx.setAttribute('x', a + dx); tx.setAttribute('y', y);
      if (shape === 'dot') el('circle', { cx: a + 6, cy: y - 4, r: 6, fill: c }, k);
      else if (shape === 'dash') el('line', { x1: a, x2: a + 24, y1: y - 4, y2: y - 4, stroke: c, 'stroke-width': 1.6, 'stroke-dasharray': '6 4' }, k);
      else if (shape === 'line') el('line', { x1: a, x2: a + 24, y1: y - 4, y2: y - 4, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round' }, k);
      else el('rect', Object.assign({ x: a, y: y - 10, width: 12, height: 12, rx: 3, fill: c }, shape === 'hatch' ? HATCH_EDGE : {}), k);
      a += dx + tw + 16; });
    const kh = y + 14; g.setAttribute('transform', `translate(0,${kh})`); setH(svg, svg._h + kh); svg._key = null;
  }

  // Fig 2 (user 12-04): per benchmark a grey PEAR-27B bar over an orange FlashRobo-27B bar on an axis from 0, so the bar
  // length is the token count and the length ratio is the token ratio; an arrow above the bars runs from PEAR's end to
  // ours, labelled with the relative (−42%) and the absolute (−16.2k tokens) reduction. Our bar starts at PEAR's length
  // and shrinks to its value when the figure scrolls into view and on every budget switch (end state at once with
  // reduced motion, and on redraws after it has played).
  R['f-tok'] = (host, budget = '128k') => {
    const T = D.tok[budget], ids = ['libero', 'dojo', 'pro', 'lab'], ph = PH(), bh = 14;
    // phone: the benchmark name and the reduction on a line above the arrow and the bars
    const w = W(host, 640), left = ph ? L0 : 130, right = ph ? 62 : 190, rh = ph ? 84 : 68, top = ph ? 4 : 40, h = top + ids.length * rh + 40;
    const vmax = Math.max(...ids.flatMap(id => T[id])), step = [10, 20, 25, 50].find(s => vmax / s <= 5) || 50, hi = Math.ceil(vmax / step) * step;
    const x = scale(0, hi, left, w - right), svg = frame(host, w, h), ticks = [];
    for (let v = 0; v <= hi + 1e-9; v += step) ticks.push({ v, p: v / hi });
    const nl = xAxis(svg, left, w - right, top + ids.length * rh, ticks, v => v ? v + 'k' : '0', 'average generated tokens per episode');
    if (ph) setH(svg, h + (nl - 1) * 14);
    keyTR(svg, host, w, 21, [[PEARN, C.pear, 'box'], [OURS, C.ours, 'box']]);
    const sets = ids.map((id, i) => {
      const g = el('g', {}, svg), b = BN[id], [tp, to] = T[id], yt = top + i * rh, ya = yt + (ph ? 30 : 10), yp = ya + 8, yo = yp + bh + 4;  // arrow, PEAR bar, our bar
      el('rect', { x: 0, y: yt + (ph ? 0 : 2), width: w, height: rh - 6, fill: 'transparent' }, g);  // the whole row band takes the cursor
      if (ph) { el('rect', { x: 0, y: yt + 2, width: 6, height: rh - 16, rx: 3, fill: C[b.scen] }, g); el('text', { x: 14, y: yt + 15, class: 'lab' }, g, b.name); }
      else { el('rect', { x: 0, y: yp - 2, width: 6, height: 2 * bh + 8, rx: 3, fill: C[b.scen] }, g); el('text', { x: 14, y: yp + bh + 6, class: 'lab' }, g, b.name); }
      const pb = el('rect', { x: left, y: yp, width: Math.max(2, x(tp) - left), height: bh, rx: 3, fill: C.pear }, g);
      el('text', { x: x(tp) + 6, y: yp + 11, class: 'val' }, g, f1(tp) + 'k');
      const ob = el('rect', { x: left, y: yo, width: 2, height: bh, rx: 3, fill: C.ours }, g), ov = el('text', { x: left, y: yo + 11, class: 'val' }, g, '');
      // user 12-04: the whole row is one mark (the other rows fade under the cursor)
      svg.tipOn(g, `<b>${b.name}</b> · ${budget} budget<br>${PEARN}: ${f1(tp)}k tokens per episode<br>${OURS}: ${f1(to)}k (${(to / tp).toFixed(2)}×; −${Math.round((tp - to) / tp * 100)}%, −${f1(tp - to)}k tokens)`);
      el('line', { x1: x(tp), x2: x(tp), y1: ya - 6, y2: yp, stroke: C.pear, 'stroke-width': 1 }, g);  // PEAR's end, up to the arrow's tail
      const gd = el('line', { y1: ya, y2: yo, stroke: C.ours, 'stroke-width': 1, 'stroke-dasharray': '2 3' }, g);  // our end, down from the head
      const ar = el('line', { x1: x(tp), y1: ya, y2: ya, stroke: C.ours, 'stroke-width': 2.5, 'stroke-linecap': 'round' }, g), hd = el('path', { fill: C.ours }, g);
      const dl = el('text', ph ? { x: w, y: yt + 15, 'text-anchor': 'end' } : { x: x(tp) + 10, y: ya + 5 }, g);
      const dp = el('tspan', { class: 'val' }, dl), ds = el('tspan', { class: 'val', dx: 6 }, dl);
      dp.style.cssText = 'fill:#15803d;font-size:15px;font-weight:800'; ds.style.cssText = `fill:${C.mut};font-weight:600`;
      return p => { const cur = tp - (tp - to) * p, xe = x(cur), sv = tp - cur, show = x(tp) - xe > 14 ? 1 : 0;
        ob.setAttribute('width', Math.max(2, xe - left)); ov.setAttribute('x', xe + 6); ov.textContent = f1(cur) + 'k';
        gd.setAttribute('x1', xe); gd.setAttribute('x2', xe); ar.setAttribute('x2', xe + 7); hd.setAttribute('d', `M${xe},${ya} l8,-5 l0,10 z`);
        [ar, hd, gd].forEach(e => { e.style.opacity = show; });
        dp.textContent = `−${Math.round(sv / tp * 100)}%`; ds.textContent = `−${f1(sv)}k tokens`; dl.style.opacity = Math.min(1, p * 1.5); };
    });
    scenKey(svg, ids);
    const all = p => sets.forEach(s => s(p));
    if (host._tokObs) { host._tokObs.disconnect(); host._tokObs = null; }
    cancelAnimationFrame(host._tokRaf || 0);
    const play = () => { host._tokShown = budget; let t0 = null;
      const step = ts => { if (t0 === null) t0 = ts; const t = Math.min(1, Math.max(0, (ts - t0 - 80) / 650)); all(1 - Math.pow(1 - t, 3)); if (t < 1) host._tokRaf = requestAnimationFrame(step); };
      host._tokRaf = requestAnimationFrame(step); };
    if (host._tokShown === budget || (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches)) { host._tokShown = budget; return all(1); }
    all(0);
    if (host._tokShown || !('IntersectionObserver' in window)) return play();  // a budget switch plays at once
    host._tokObs = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { host._tokObs.disconnect(); host._tokObs = null; play(); } }, { threshold: 0.3 });
    host._tokObs.observe(host);
  };

  // Fig 3: success rate, grouped bars per benchmark (PEAR-27B grey, FlashRobo-27B orange), budget toggle (user 12-03: bars, not lines)
  R['f-budget'] = (host, budget = '128k') => {
    // co-author 12-03: one y axis per benchmark, starting just below PEAR-27B / ours so the gain is visible; a reference
    // bar below the axis start is drawn as a short stub with its value, and a zigzag on the axis marks the cut
    // phone: the four panels as 2 x 2
    const ph = PH(), ids = ['libero', 'dojo', 'pro', 'lab'], V = D.vla || [], w = W(host, 640), top0 = ph ? 40 : 48, bottom0 = ph ? 230 : 262, rowH = bottom0 - top0 + 80;
    const h = ph ? bottom0 + rowH + 50 : bottom0 + 50, svg = frame(host, w, h), ncol = ph ? 2 : ids.length;
    const refCol = vi => vi === 1 ? hatch(svg) : V[vi].col;
    keyTR(svg, host, w, 21, [[OURS, C.ours, 'box'], [PEARN, C.pear, 'box']].concat(V.map((v, vi) => [v.name, refCol(vi), vi === 1 ? 'hatch' : 'box'])));
    const L = 30, gap = 16, x00 = 22, pw = (w - x00 - 6 - gap * (ncol - 1)) / ncol;
    for (let r = 0; r < ids.length / ncol; r++) { const ym = (top0 + bottom0) / 2 + r * rowH;
      el('text', { x: 13, y: ym, transform: `rotate(-90 13 ${ym})`, 'text-anchor': 'middle', class: 'ax' }, svg, ph ? 'avg. success (%)' : 'avg. success (%)'); }
    ids.forEach((id, i) => {
      const top = top0 + Math.floor(i / ncol) * rowH, bottom = bottom0 + Math.floor(i / ncol) * rowH;
      const b = BN[id], x0 = x00 + (i % ncol) * (pw + gap), [sp, so] = D.succ[budget][id], d = so - sp;
      const refs = V.map(v => v.v[id]).filter(v => v != null);
      const lo = Math.max(0, Math.floor((Math.min(sp, so) - 12) / 5) * 5);
      const hi = Math.min(100, Math.ceil((Math.max(sp, so, ...refs.filter(v => v >= lo)) + 6) / 5) * 5);
      const step = [2, 5, 10, 20].find(st => (hi - lo) / st <= 5) || 20, y = scale(lo, hi, bottom, top);
      for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
        el('line', { x1: x0 + L, x2: x0 + pw, y1: y(v), y2: y(v), stroke: C.rule }, svg);
        if (!(lo > 0 && v === lo)) el('text', { x: x0 + L - 5, y: y(v) + 4, 'text-anchor': 'end', class: 'ax' }, svg, v);
      }
      el('line', { x1: x0 + L, x2: x0 + pw, y1: bottom, y2: bottom, stroke: '#c9ccd0' }, svg);
      if (lo > 0) el('path', { d: `M${x0 + L - 8},${bottom + 2} l3,-5 l3,5 l3,-5 l3,5`, fill: 'none', stroke: C.mut, 'stroke-width': 1.3 }, svg);
      // bars sit left in the panel so the green gain right of our value stays inside it
      const bars = V.map((v, vi) => [v.name, v.v[id], refCol(vi), 0, v.note[id] || '']).concat([[PEARN, sp, C.pear, -1, ''], [OURS, so, C.ours, 1, '']]);
      const inner = pw - L - 8, g4 = 4, bw = ph ? Math.min(40, (inner - 4 - g4 * (bars.length - 1)) / bars.length) : Math.min(40, inner * 0.17), x0s = x0 + L + (ph ? 4 : 8);
      bars.forEach(([nm, v, c, side, note], j) => {
        const xb = x0s + j * (bw + g4);
        if (v == null) { el('text', { x: xb + bw / 2, y: bottom - 6, 'text-anchor': 'middle', class: 'ax', 'font-size': 10 }, svg, 'n/a'); return; }
        const below = v < lo, yv = below ? bottom - 6 : y(v), rc = fx(el('rect', Object.assign({ x: xb, y: yv, width: bw, height: bottom - yv, rx: 3, fill: c }, String(c).startsWith('url(') ? HATCH_EDGE : {}), svg), 'by', { t0: i * 0.05 + j * 0.03 });
        const t = el('text', { x: xb + bw / 2, y: yv - 7, 'text-anchor': 'middle', class: 'val', fill: side === 0 ? C.mut : C.ink, 'font-size': ph ? 10.5 : side === 0 ? 11 : 12.5 }, svg, f1(v) + note);
        svg.tipOn(rc, `<b>${nm}</b> · ${b.name}${side ? ` · ${budget} budget` : ''}: ${f1(v)}%${note ? ' (see caption)' : ''}${below ? ' (below this axis start)' : ''}`);
        if (side > 0) el('text', pw < 230 ? { x: xb + bw / 2, y: Math.min(yv, sp < lo ? bottom - 6 : y(sp)) - 24, 'text-anchor': 'middle', class: 'val', fill: d >= 0 ? '#15803d' : C.ink, 'font-size': 13, 'font-weight': 800 }  // narrow panel: the gain above the value
          : { x: xb + bw / 2 + (t.getComputedTextLength() || 30) / 2 + 5, y: yv - 7, class: 'val', fill: d >= 0 ? '#15803d' : C.ink, 'font-size': 15, 'font-weight': 800 }, svg,
          `${d >= 0 ? '+' : '−'}${f1(Math.abs(d))} pp`);
        if (side > 0 && ph) { const gt = svg.lastChild, gw = gt.getComputedTextLength() || 60, cx = Math.min(xb + bw / 2, x0 + pw - gw / 2); gt.setAttribute('x', cx); }
      });
      // the test-setting strip spans the whole panel (user 12-03), the name centred under it
      const cx = x0 + L + (pw - L) / 2;
      el('rect', { x: x0 + L, y: bottom + 10, width: pw - L, height: 4, rx: 2, fill: C[b.scen] }, svg);
      el('text', { x: cx, y: bottom + 32, 'text-anchor': 'middle', class: 'lab' }, svg, b.name);
    });
    scenKey(svg, ids);
  };


  R['f-al'] = host => hbars(host, D.al.map(a => ({ m: a.label, v: a.v, k: a.k === 'ours' ? 'ours' : 'pear', src: '' })), { min: 3, max: 4.25, ticks: [3, 3.25, 3.5, 3.75, 4, 4.25], unit: '', fmt: f2, label: 'acceptance length (axis starts at 3)', left: 360 });

  // user 12-04: both small figures name their axes (prompt length below, the measure on the left) and share the bucket names
  const bucket = t => t.replace(/^<16k$/, '0-16k').replace(/-/g, '–');
  function vbars(host, xs, ys, { max, fmt = f2, unit = '', xlabel = 'prompt length (tokens)', col = C.ours, tip = i => '', valCol = null }) {
    const w = W(host, 300), h = 248, left = 34, bottom = 190, svg = frame(host, w, h), y = scale(0, max, bottom, 20), bw = (w - left - 10) / xs.length;
    niceTicks(max, 4).forEach(v => { el('line', { x1: left, x2: w - 6, y1: y(v), y2: y(v), stroke: C.rule }, svg); el('text', { x: left - 6, y: y(v) + 4, 'text-anchor': 'end', class: 'ax' }, svg, v + unit); });
    xs.forEach((xl, i) => {
      const cw = Math.min(46, bw * 0.64), x = left + i * bw + (bw - cw) / 2, rc = fx(el('rect', { x, y: y(ys[i]), width: cw, height: bottom - y(ys[i]), rx: 4, fill: col }, svg), 'by', { t0: i * 0.04 });
      el('text', Object.assign({ x: x + cw / 2, y: y(ys[i]) - 6, 'text-anchor': 'middle', class: 'val' }, valCol ? { fill: valCol, 'font-weight': 800 } : {}), svg, fmt(ys[i]) + unit);
      el('text', { x: x + cw / 2, y: bottom + 16, 'text-anchor': 'middle', class: 'ax' }, svg, bucket(xl)); svg.tipOn(rc, tip(i));
    });
    el('text', { x: left + (w - left - 10) / 2, y: bottom + 40, 'text-anchor': 'middle', class: 'ax' }, svg, xlabel);
  }
  R['f-alctx'] = host => vbars(host, D.al_ctx.x, D.al_ctx.y, { max: 5, tip: i => `${bucket(D.al_ctx.x[i])}: ${f2(D.al_ctx.y[i])} over ${D.al_ctx.n[i].toLocaleString()} rounds` });
  R['f-dsp'] = host => vbars(host, D.draft_speedup.x, D.draft_speedup.y, { valCol: '#15803d', max: 4, unit: '×', tip: i => `${bucket(D.draft_speedup.x[i])}: ${f2(D.draft_speedup.y[i])}× over autoregressive decoding` });

  R['f-step'] = host => {
    const w = W(host, 300), h = 120, svg = frame(host, w, h), tot = D.step.reduce((a, s) => a + s.ms, 0), x = scale(0, tot, 10, w - 10); let a = 0;
    D.step.forEach((s, i) => { const rc = el('rect', { x: x(a) + (i ? 1 : 0), y: 30, width: x(a + s.ms) - x(a) - (i ? 1 : 0), height: 34, rx: 4, fill: i ? '#2b2d31' : C.ours }, svg);
      el('text', { x: (x(a) + x(a + s.ms)) / 2, y: 52, 'text-anchor': 'middle', class: 'val', fill: '#fff' }, svg, s.ms.toFixed(2));
      el('text', { x: (x(a) + x(a + s.ms)) / 2, y: 84, 'text-anchor': 'middle', class: 'ax' }, svg, s.label); svg.tipOn(rc, `${s.label}: ${s.ms} ms`); a += s.ms; });
    el('text', { x: 10, y: 18, class: 'ax' }, svg, `one launch: ${tot.toFixed(2)} ms`);
  };
  R['f-e2e'] = host => {
    // user 12-03: one solid bar per row (no two-tone range), plain SGLang light grey, no "estimate" marks
    const ph = PH(), rows = D.e2e, w = W(host, 300), left = 10, svg = frame(host, w, 26 + rows.length * 48 + 20), x = scale(0, 1200, left, w - (ph ? 92 : 175));  // phone: the gain on the name's line
    const col = r => r.k === 'ours' ? C.ours : r.k === 'est' ? '#c9ccd0' : C.pear;
    rows.forEach((r, i) => { const y = 30 + i * 48, v = (r.lo + r.hi) / 2;
      el('text', { x: left, y: y - 7, class: 'lab' }, svg, r.label);
      const rc = fx(el('rect', { x: left, y, width: x(v) - left, height: 18, rx: 4, fill: col(r) }, svg), 'bx', { t0: i * 0.05 });
      const vt = el('text', { x: x(v) + 6, y: y + 13, class: 'val', fill: C.ink }, svg, `${int(r.lo)}–${int(r.hi)}`);
      if (r.k === 'ours') { const sp = r.sp;  // user 12-03: the gain, green bold (1.7x = mean of the four per-benchmark ratios, as in the text)
        const parts = [[r.spText || f1(sp) + '×', 1], [' faster']];  // user 12-04: as a chip
        if (ph) chip(svg, w, y - 13, parts, { anchor: 'end', t0: 0.5 }); else chip(svg, x(v) + 14 + (vt.getComputedTextLength() || 60), y + 9, parts, { t0: 0.5 }); }
      svg.tipOn(rc, `${r.label}: ${int(r.lo)}–${int(r.hi)} tok/s, prompts up to 16k, prefill excluded`); });
    const nl = wrap(el('text', { x: left, y: 26 + rows.length * 48 + 14, class: 'ax' }, svg, 'tokens / s per request, prompts up to 16k, prefill excluded'), w - left, 14);
    if (ph) setH(svg, 26 + rows.length * 48 + 20 + (nl - 1) * 14);
  };
  const CTX_COL = { libero: '#2563eb', pro: '#d97706', lab: '#7c3aed', dojo: '#0d9488' };  // validated: CVD and contrast pass (dataviz validator)
  R['f-ctx'] = host => {
    // user 12-04 (four colours on one plot were hard to read): one small panel per benchmark, all in our orange, the
    // value axis from 0 so the slow decline reads at its true size; the fit is a bold line with its value at 0k and at 64k,
    // the measured points small and faint behind it; phone: 2 x 2
    const ph = PH(), XM = 64, K = c => c / 1024, w = W(host, 640), ncol = ph ? 2 : 4, nrow = Math.ceil(D.ctx.series.length / ncol);
    const left = ph ? 52 : 66, gap = ph ? 14 : 24, pw = (w - left - gap * (ncol - 1)) / ncol, ph0 = ph ? 130 : 150, top0 = 34, rowH = ph0 + 64;
    const svg = frame(host, w, top0 + nrow * rowH + 22);
    const S = D.ctx.series.map(s => {
      const meas = s.meas.filter(([c]) => K(c) <= XM + 1e-9), fit = []; let prev = null;
      for (const [c, v] of s.fit) { if (K(c) <= XM) fit.push([K(c), v]); else { if (prev) fit.push([XM, prev[1] + (v - prev[1]) * (XM - K(prev[0])) / (K(c) - K(prev[0]))]); break; } prev = [c, v]; }
      return { b: s.b, meas, fit };
    });
    const hi = Math.ceil(Math.max(...S.flatMap(s => s.meas.map(m => m[1]))) / 500) * 500, DOT = '#ff8a5c';
    S.forEach((s, i) => {
      const r = Math.floor(i / ncol), x0 = left + (i % ncol) * (pw + gap), top = top0 + r * rowH, bottom = top + ph0;
      const X = scale(0, XM, x0, x0 + pw), Y = scale(0, hi, bottom, top + 22);
      el('text', { x: x0, y: top + 6, class: 'lab' }, svg, BN[s.b].name);
      for (let v = 0; v <= hi; v += 500) { el('line', { x1: x0, x2: x0 + pw, y1: Y(v), y2: Y(v), stroke: v ? C.rule : '#c9ccd0' }, svg);
        if (i % ncol === 0) el('text', { x: x0 - 6, y: Y(v) + 4, 'text-anchor': 'end', class: 'ax' }, svg, int(v)); }
      [0, 32, 64].forEach(v => el('text', { x: X(v), y: bottom + 17, 'text-anchor': v ? (v === XM ? 'end' : 'middle') : 'start', class: 'ax' }, svg, v + 'k'));
      s.meas.forEach(([c, v]) => { const d = fx(el('circle', { cx: X(K(c)), cy: Y(v), r: ph ? 2.2 : 2.6, fill: DOT, opacity: .45 }, svg), 'fxpop', { t0: i * 0.05 + K(c) / XM * 0.5 });
        svg.tipOn(d, `${BN[s.b].name} · ${(c / 1024).toFixed(0)}k context: ${int(v)} tok/s (measured)`); });
      const pts = s.fit.map(([c, v]) => [X(c), Y(v)]), len = pts.reduce((a, p, k) => k ? a + Math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]) : 0, 0);
      const f0 = s.fit[0][1], fe = s.fit[s.fit.length - 1][1];
      const pl = fx(el('polyline', { points: pts.map(p => p.join(',')).join(' '), fill: 'none', stroke: C.ours, 'stroke-width': 3.2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, svg), 'fxdraw', { t0: 0.35 + i * 0.05, len });
      svg.tipOn(pl, `<b>${BN[s.b].name}</b> · fit: ${int(f0)} tok/s at 0k, ${int(fe)} at 64k`);
      // the fit's value at both ends, above the line
      fx(el('text', { x: X(0), y: Y(f0) - 10, class: 'val', fill: C.ink }, svg, int(f0)), 'fxv', { t0: 0.6 + i * 0.05 });
      fx(el('text', { x: X(XM), y: Y(fe) - 10, 'text-anchor': 'end', class: 'val', fill: C.ink }, svg, int(fe)), 'fxv', { t0: 0.8 + i * 0.05 });
    });
    const yb = top0 + nrow * rowH;
    el('text', { x: left + (w - left) / 2, y: yb - 14, 'text-anchor': 'middle', class: 'ax' }, svg, 'context length (tokens)');
    const ym = top0 + (nrow * rowH - 40) / 2; el('text', { x: 12, y: ym, transform: `rotate(-90 12 ${ym})`, 'text-anchor': 'middle', class: 'ax' }, svg, 'tokens / s');
    keyTR(svg, host, w, 14, [['measured, every 2k tokens', DOT, 'dot'], ['fit', C.ours, 'line']]);
  };
  R['f-water'] = host => {
    // user 12-04: the axis ends at 5 s so the last three steps (1.8, 1.4, 1.3 s) are visible; the first bar (18.2 s) runs
    // past the end, drawn cut (two white slashes) with its value
    const WT = D.water, max = 5, cut = v => Math.min(v, max), ticks = [0, 1, 2, 3, 4, 5].map(v => ({ v, p: v / max }));
    const lab = 'seconds of thinking per decision, LIBERO, axis cut at 5 s';
    const slash = (svg, x, y, hgt) => fx(el('path', { d: `M${x},${y + hgt + 2} l6,${-hgt - 4} M${x + 7},${y + hgt + 2} l6,${-hgt - 4}`, stroke: '#fff', 'stroke-width': 3, fill: 'none' }, svg), 'fxv', { t0: 0.4 });
    if (PH()) {  // phone: each step's name above its bar
      const w = W(host), x = scale(0, max, L0, w - 100), svg = frame(host, w, 10); let y = 4;
      WT.forEach((s, i) => { const prev = i ? WT[i - 1].s : null, col = i > 1 ? C.ours : C.pear;
        const n = wrap(el('text', { x: 0, y: y + 13, class: 'lab' }, svg, s.label), w); y += 19 + (n - 1) * 15;
        if (prev) fx(el('rect', { x: x(s.s), y, width: x(cut(prev)) - x(s.s), height: 22, rx: 4, fill: C.ours, opacity: .18 }, svg), 'fxfade fxg', { t0: i * 0.05 + 0.4 });
        const rc = fx(el('rect', { x: L0, y, width: x(cut(s.s)) - L0, height: 22, rx: 4, fill: col }, svg), 'bx', { t0: i * 0.05 });
        if (s.s > max) slash(svg, x(max) - 22, y, 22);
        const vt = fx(el('text', { x: x(cut(prev || s.s)) + 6, y: y + 15, class: 'val' }, svg, `${f2(s.s)} s`), 'fxv', { t0: i * 0.05 + 0.45 });
        if (i) el('tspan', { fill: '#15803d', style: 'font-weight:800' }, vt, `  ${(WT[0].s / s.s).toFixed(1)}×`);
        svg.tipOn(rc, `<b>${s.label}</b><br>${f2(s.s)} s · ${s.note}`); y += 34; });
      const n = xAxis(svg, L0, w - 100, y - 6, ticks, v => v + ' s', lab);
      return setH(svg, y + 34 + (n - 1) * 14);
    }
    const w = W(host, 640), left = 440, right = 130, rh = 40, h = 20 + WT.length * rh + 40, x = scale(0, max, left, w - right), svg = frame(host, w, h);
    xAxis(svg, left, w - right, 20 + WT.length * rh, ticks, v => v + ' s', lab);
    WT.forEach((s, i) => { const y = 20 + i * rh + 6, prev = i ? WT[i - 1].s : null, col = i > 1 ? C.ours : C.pear;
      el('text', { x: left - 10, y: y + 16, 'text-anchor': 'end', class: 'lab' }, svg, s.label);
      if (prev) fx(el('rect', { x: x(s.s), y, width: x(cut(prev)) - x(s.s), height: 24, rx: 4, fill: C.ours, opacity: .18 }, svg), 'fxfade fxg', { t0: i * 0.05 + 0.4 });
      const rc = fx(el('rect', { x: left, y, width: x(cut(s.s)) - left, height: 24, rx: 4, fill: col }, svg), 'bx', { t0: i * 0.05 });
      if (s.s > max) slash(svg, x(max) - 24, y, 24);
      const vt = fx(el('text', { x: x(cut(prev || s.s)) + 8, y: y + 16, class: 'val' }, svg, `${f2(s.s)} s`), 'fxv', { t0: i * 0.05 + 0.45 });
      if (i) el('tspan', { fill: '#15803d', style: 'font-weight:800' }, vt, `  ${(WT[0].s / s.s).toFixed(1)}×`);  // user 12-03: the speed-up, green bold
      svg.tipOn(rc, `<b>${s.label}</b><br>${f2(s.s)} s · ${s.note}`); });
  };
  R['f-hz'] = host => {
    // phone: the name above its two bars
    const ph = PH(), rows = D.hz, w = W(host, 640), left = ph ? 14 : 130, right = 70, rh = ph ? 72 : 56, T0 = ph ? 6 : 40, h = T0 + rows.length * rh + 40, max = 1.5, x = scale(0, max, left, w - right), svg = frame(host, w, h);
    keyTR(svg, host, w, 16, [[OURS, C.ours, 'box'], ['Qwen3.8-27B (PEAR), accelerated', C.pear, 'box']]);  // user 12-03: the figure needs a legend
    const nl = xAxis(svg, left, w - right, T0 + rows.length * rh, [0, .5, 1, 1.5].map(v => ({ v, p: v / max })), v => v, 'median decisions per second, first token + thinking');
    if (ph) setH(svg, h + (nl - 1) * 14);
    rows.forEach((r, i) => { const b = BN[r.b], y = T0 + i * rh + (ph ? 20 : 0);
      if (ph) { el('rect', { x: 0, y: y - 18, width: 6, height: 64, rx: 3, fill: C[b.scen] }, svg); el('text', { x: 14, y: y - 4, class: 'lab' }, svg, b.name); }
      else { el('rect', { x: 0, y: y + 4, width: 6, height: 42, rx: 3, fill: C[b.scen] }, svg); el('text', { x: 14, y: y + 29, class: 'lab' }, svg, b.name); }
      [['Qwen3.8-27B (PEAR), accelerated', r.pear, 'pear'], ['FlashRobo-27B', r.ours, 'ours']].forEach(([n, v, k], j) => { const rc = fx(el('rect', { x: left, y: y + 4 + j * 22, width: x(v) - left, height: 18, rx: 4, fill: C[k] }, svg), 'bx', { t0: (i * 2 + j) * 0.04 });
        el('text', { x: x(v) + 6, y: y + 17 + j * 22, class: 'val', fill: k === 'ours' ? C.ours : C.ink }, svg, f2(v) + ' Hz'); svg.tipOn(rc, `<b>${n}</b> · ${b.name}: ${f2(v)} decisions / s`); }); });
    scenKey(svg, rows.map(r => r.b));
  };
  R['f-dl'] = host => {
    const d = D.deadline, w = W(host, 640), h = 280, left = 44, right = 110, bottom = 236, svg = frame(host, w, h), X = scale(0, 300, left, w - right), Y = scale(0, 80, bottom, 14);
    [0, 20, 40, 60, 80].forEach(v => { el('line', { x1: left, x2: w - right, y1: Y(v), y2: Y(v), stroke: C.rule }, svg); el('text', { x: left - 6, y: Y(v) + 4, 'text-anchor': 'end', class: 'ax' }, svg, v + '%'); });
    [0, 60, 120, 180, 240, 300].forEach(v => el('text', { x: X(v), y: bottom + 16, 'text-anchor': 'middle', class: 'ax' }, svg, v + ' s'));
    el('text', { x: (left + w - right) / 2, y: bottom + 34, 'text-anchor': 'middle', class: 'ax' }, svg, 'time limit T (seconds of wall clock)');
    el('line', { x1: X(30), x2: X(30), y1: 14, y2: bottom, stroke: C.ink, 'stroke-dasharray': '3 4' }, svg); el('text', { x: X(30) + 6, y: 26, class: 'ax' }, svg, '30 s');
    [['PEAR-27B', d.PEAR, 'pear'], ['FlashRobo-27B', d.FlashRobo, 'ours']].forEach(([n, ys, k]) => {
      const pts = [[0, 0], ...d.T.map((t, i) => [t, ys[i]])];
      el('polyline', { points: pts.map(([t, v]) => `${X(t)},${Y(v)}`).join(' '), fill: 'none', stroke: C[k], 'stroke-width': 2.6 }, svg);
      d.T.forEach((t, i) => { const c = el('circle', { cx: X(t), cy: Y(ys[i]), r: 3.5, fill: C[k] }, svg); svg.tipOn(c, `<b>${n}</b>: ${ys[i]}% solved within ${t} s`); });
      el('text', { x: X(300) + 8, y: Y(ys[ys.length - 1]) + (k === 'ours' ? -6 : 12), class: 'lab', fill: C[k] }, svg, n);
    });
  };
  // user 12-03: each axis fitted to its bars (not 0-100), so the gaps read at a glance; the axis title says where it starts
  R['f-bl'] = host => hbars(host, D.base_libero, { min: 60, max: 100, ticks: [60, 70, 80, 90, 100], label: 'average success rate (%), axis starts at 60' });
  R['f-ba'] = host => hbars(host, D.base_align, { max: 100 });
  R['f-bp'] = host => hbars(host, D.base_pro, { min: 45, max: 66, ticks: [45, 50, 55, 60, 65], label: 'average success rate (%), axis starts at 45', gain: true });
  R['f-bpt'] = host => hbars(host, D.pro_task, { max: 100, fmt: v => v < 1 ? v.toFixed(2) : f1(v) });
  R['f-bl2'] = host => hbars(host, D.base_lab, { min: 20, max: 35, ticks: [20, 25, 30, 35], label: 'average success rate (%), axis starts at 20', gain: true });
  // Figure 7: time per decoding step, SGLang + DFlash (many small kernels) vs the megakernel (one launch)
  R['f-launch'] = host => {
    // co-authors 12-03: label "SGLang (with DFlash)" (a "+" read like 4.6 + 3.6), and a brace under its bar with the total
    // phone: the names above their bars, the totals under them
    const ph = PH(), L = D.launch, w = W(host, 640), left = ph ? L0 : 235, right = ph ? 14 : 30, max = 9, svg = frame(host, w, ph ? 284 : 240), x = scale(0, max, left, w - right);
    const nl = xAxis(svg, left, w - right, ph ? 236 : 192, [0, 2, 4, 6, 8].map(v => ({ v, p: v / max })), v => v + ' ms', 'milliseconds per decoding step, draft + verify');
    const mk = L.mk_ms, ov = L.sg_ms - L.mk_ms, tot = L.sg_ms, KL = 1.2 / tot;
    if (ph) setH(svg, 284 + (nl - 1) * 14);
    const rows = [{ m: 'SGLang (with DFlash)', sub: `~${L.sg_kernels.toLocaleString()} kernels; ${Math.round(L.short10)}% < 10 µs`, y: ph ? 40 : 28, parts: [[mk, C.pear, 'computation'], [ov, '#c9ccd0', 'kernel launch + sync overhead']] },
                  { m: 'MegaKernel-TP2 (ours)', sub: '1 kernel per step', y: ph ? 160 : 128, parts: [[mk, C.ours, 'one persistent kernel']] }];
    rows.forEach(r => { const y = r.y; let a = 0;
      if (ph) { el('text', { x: 0, y: y - 22, class: 'lab' }, svg, r.m); el('text', { x: 0, y: y - 7, class: 'ax' }, svg, r.sub); }
      else { el('text', { x: left - 10, y: y + 13, 'text-anchor': 'end', class: 'lab' }, svg, r.m);
      el('text', { x: left - 10, y: y + 30, 'text-anchor': 'end', class: 'ax' }, svg, r.sub); }
      // race: both steps start together at the same speed, so the one-kernel step is done first
      r.parts.forEach(([v, c, nm], j) => { const rc = fx(el('rect', { x: x(a) + (j ? 2 : 0), y, width: x(a + v) - x(a) - (j ? 2 : 0), height: 30, rx: 4, fill: c }, svg), 'bx race', { t0: a * KL, dur: v * KL });
        // the label fits inside its segment: full name, else the short one ("overhead"), else a smaller font (user 12-03)
        const segW = x(a + v) - x(a) - 12, short = { 'kernel launch + sync overhead': 'launch + sync overhead', 'one persistent kernel': 'one kernel' }[nm] || nm;
        const tiny = { 'kernel launch + sync overhead': 'overhead', computation: 'compute', 'one persistent kernel': 'one kernel' }[nm] || nm;
        const t = fx(el('text', { x: (x(a) + x(a + v)) / 2, y: y + 20, 'text-anchor': 'middle', class: 'val', fill: j ? C.ink : '#fff', 'font-size': 12.5 }, svg, `${nm} · ${f1(v)} ms`), 'fxv', { t0: (a + v) * KL });
        if ((t.getComputedTextLength() || 0) > segW) { t.textContent = `${short} · ${f1(v)} ms`;
          if ((t.getComputedTextLength() || 0) > segW) t.textContent = `${tiny} · ${f1(v)} ms`;
          const n = t.getComputedTextLength() || 0; if (n > segW) t.style.fontSize = (12.5 * segW / n).toFixed(1) + 'px'; }
        svg.tipOn(rc, `<b>${r.m}</b>: ${nm}, ${f1(v)} ms`); a += v; });
    });
    // the brace under the SGLang bar: both segments are one step's time, summed
    const bx0 = x(0), bx1 = x(tot), by = rows[0].y + 36, bm = (bx0 + bx1) / 2, bh = 9;
    fx(el('path', { d: `M${bx0},${by} q0,${bh} ${bh},${bh} L${bm - bh},${by + bh} q${bh},0 ${bh},${bh} q0,-${bh} ${bh},-${bh} L${bx1 - bh},${by + bh} q${bh},0 ${bh},-${bh}`,
      fill: 'none', stroke: C.ink, 'stroke-width': 1.4 }, svg), 'fxv', { t0: tot * KL });
    fx(shrink(el('text', { x: ph ? w / 2 : bm, y: by + bh * 2 + 17, 'text-anchor': 'middle', class: 'val', fill: C.ink, 'font-size': 13.5, 'font-weight': 700 }, svg,
      `total ${f1(mk)} + ${f1(ov)} = ${f1(tot)} ms per step`), w - 4), 'fxv', { t0: tot * KL });
    fx(el('text', ph ? { x: left, y: rows[1].y + 30 + 19, class: 'val', fill: C.ink, 'font-size': 13.5, 'font-weight': 700 } : { x: x(mk) + 8, y: 128 + 20, class: 'val', fill: C.ink, 'font-size': 13.5, 'font-weight': 700 }, svg, `total ${f1(mk)} ms per step`), 'fxv', { t0: mk * KL });
  };
  R['f-tp'] = host => {
    const w = W(host, 640), h = 210, svg = frame(host, w, h), cfg = [['1 GPU', 1], ['TP2 (measured)', 2], ['TP4 (design)', 4]];
    cfg.forEach(([name, n], i) => {
      const col = (w - 20) / 3, x0 = 10 + i * col, gw = col - 24, cw = (gw - (n - 1) * 6) / n;
      el('text', { x: x0, y: 18, class: 'lab' }, svg, name);
      for (let g = 0; g < n; g++) {
        const x = x0 + g * (cw + 6);
        el('rect', { x, y: 30, width: cw, height: 120, rx: 8, fill: n === 4 ? '#fff' : '#f4f4f2', stroke: n === 4 ? C.ink : 'none', 'stroke-dasharray': n === 4 ? '4 4' : '' }, svg);
        el('rect', { x: x + 5, y: 40, width: cw - 10, height: 40, rx: 5, fill: C.ours, opacity: .85 }, svg);
        el('rect', { x: x + 5, y: 86, width: cw - 10, height: 40, rx: 5, fill: '#2b2d31' }, svg);
        const big = cw > 150, fs = big ? 14 : 12.5, lab = t => n === 1 ? `all ${t}` : `${t} 1/${n}`;
        if (cw > 80) { el('text', { x: x + cw / 2, y: 65, 'text-anchor': 'middle', style: `fill:${C.ink};font:700 ${fs}px Inter,sans-serif` }, svg, lab(big ? 'attention heads' : 'heads'));
          el('text', { x: x + cw / 2, y: 111, 'text-anchor': 'middle', style: `fill:#fff;font:700 ${fs}px Inter,sans-serif` }, svg, lab(big ? 'MLP columns' : 'MLP')); }
        el('text', { x: x + cw / 2, y: 143, 'text-anchor': 'middle', style: `fill:${C.ink};font:600 12.5px 'JetBrains Mono',monospace` }, svg, `GPU ${g}`);
      }
      el('text', { x: x0, y: 174, style: `fill:${C.ink};font:600 13px Inter,sans-serif` }, svg, n === 1 ? 'whole layer on one GPU' : `swaps partial sums with ${n - 1} GPU${n > 2 ? 's' : ''}`);
      el('text', { x: x0, y: 193, style: `fill:${C.mut};font:500 12.5px Inter,sans-serif` }, svg, n === 1 ? 'no exchange' : 'over NVLink, every layer');
    });
  };
  // appendix
  R['f-a256'] = host => R['f-tok'](host, '256k');
  R['f-asweep'] = host => {
    const ids = ['libero', 'dojo', 'pro', 'lab'], w = W(host, 640), h = 260, pw = 150, gap = 10, svg = frame(host, w, h), buds = ['64k', '128k', '256k'];
    ids.forEach((id, i) => { const b = BN[id], x0 = i * (pw + gap) + 4, y = scale(0, 100, 210, 40), xs = [x0 + 25, x0 + pw / 2, x0 + pw - 25];
      el('rect', { x: x0, y: 4, width: pw, height: 5, rx: 2, fill: C[b.scen] }, svg); el('text', { x: x0 + pw / 2, y: 28, 'text-anchor': 'middle', class: 'lab' }, svg, b.name);
      buds.forEach((bud, j) => el('text', { x: xs[j], y: 232, 'text-anchor': 'middle', class: 'ax' }, svg, bud));
      [['pear', 0], ['ours', 1]].forEach(([k, m]) => { const v = buds.map(bud => D.succ[bud][id][m]);
        el('polyline', { points: v.map((vv, j) => `${xs[j]},${y(vv)}`).join(' '), fill: 'none', stroke: C[k], 'stroke-width': 2.5 }, svg);
        v.forEach((vv, j) => { const c = el('circle', { cx: xs[j], cy: y(vv), r: 4.5, fill: C[k] }, svg); svg.tipOn(c, `${k === 'ours' ? 'FlashRobo' : 'PEAR'} · ${b.name} · ${buds[j]}: ${f1(vv)}%`); }); }); });
  };

  function table() {
    const t = document.getElementById('appx-table'); if (!t) return;
    let h = '<table><tr><th>benchmark</th><th>budget</th><th>PEAR success</th><th>FlashRobo success</th><th>PEAR tokens</th><th>FlashRobo tokens</th></tr>';
    D.bench.forEach(b => ['64k', '128k', '256k'].forEach(bud => { const s = D.succ[bud][b.id], k = D.tok[bud][b.id];
      h += `<tr><td>${b.name}</td><td>${bud}</td><td>${f1(s[0])}</td><td>${f1(s[1])}</td><td>${f1(k[0])}k</td><td>${f1(k[1])}k</td></tr>`; }));
    t.innerHTML = h + '</table>';
  }

  // user 12-04 (flat bar colours looked plain): after drawing, every bar in our orange gets an orange -> amber gradient and
  // a soft orange shadow (theme.css .p-ours), PEAR's grey a graphite gradient, the published references' light grey a
  // cool light-grey gradient; key swatches follow. Gradient along the bar's length (left -> right, or bottom -> top).
  const PAINT = { [C.ours]: ['#ff5a1f', '#ff9440', 'ours'], [C.pear]: ['#4b5563', '#6b7280', 'pear'], '#b4b8be': ['#bfc5cd', '#d5d9df', 'ref'] };
  function paint(host) {
    const svg = host && host.querySelector(':scope > svg'); if (!svg) return;
    const ids = {}; let defs = null;
    svg.querySelectorAll('rect').forEach(r => { const p = PAINT[(r.getAttribute('fill') || '').toLowerCase()]; if (!p) return;
      const wd = +r.getAttribute('width'), v = r.classList.contains('by') || (+r.getAttribute('height') > wd * 1.2 && wd > 6) ? 'v' : 'h', key = p[2] + v;  // Fig. 2's bar starts 2 px wide
      if (!ids[key]) { defs = defs || svg.insertBefore(el('defs', {}), svg.firstChild); const id = 'fxpaint' + (++HID) + key;
        const g = el('linearGradient', v === 'v' ? { id, x1: 0, y1: 1, x2: 0, y2: 0 } : { id, x1: 0, y1: 0, x2: 1, y2: 0 }, defs);
        el('stop', { offset: '0%', 'stop-color': p[0] }, g); el('stop', { offset: '100%', 'stop-color': p[1] }, g); ids[key] = `url(#${id})`; }
      r.setAttribute('fill', ids[key]); if (!r.hasAttribute('opacity')) r.classList.add('p-' + p[2]); });  // no shadow on the faint "saved" bands
  }

  function draw() {
    const run = (name, host, arg) => { R[name](host, arg); fin(host); paint(host); };
    document.querySelectorAll('[data-chart]').forEach(host => { if (R[host.dataset.chart]) run(host.dataset.chart, host); });
    document.querySelectorAll('.seg[data-for]').forEach(seg => seg.querySelectorAll('button').forEach(b => b.onclick = () => {
      seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
      run(seg.dataset.for, document.querySelector(`[data-chart="${seg.dataset.for}"]`), b.dataset.v); }));
    // a toggle whose pre-selected button is not the renderer's default (the appendix opens on 256k) draws that budget at once
    document.querySelectorAll('.seg[data-for]').forEach(seg => { const on = seg.querySelector('button.on'), host = document.querySelector(`[data-chart="${seg.dataset.for}"]`);
      if (on && host && R[seg.dataset.for]) run(seg.dataset.for, host, on.dataset.v); });
    table();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', draw); else draw();
  // text widths are measured when drawing: draw again once the web fonts are in, and when the width changes
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => draw());
  let lastW = window.innerWidth, rt = 0;
  window.addEventListener('resize', () => { if (window.innerWidth === lastW) return; lastW = window.innerWidth; clearTimeout(rt); rt = setTimeout(draw, 150); });
})();
