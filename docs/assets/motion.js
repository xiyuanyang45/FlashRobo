/* motion.js (user 12-04): the motion and hover layer of motion.css. The classes are added here only, so without JS the
   page is the static page; with prefers-reduced-motion only the hover glow and the chart highlight stay (no motion). */
(function () {
  const still = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  function hover() {
    $$('.tiles>div, .pnode, .four>div, .four>a, .sc, .principles>div, .card').forEach(e => e.classList.add('fx', 'glow'));
    $$('.links .lk, .codebtn').forEach(e => e.classList.add('fx-btn'));
    // the glow follows the cursor inside the innermost .glow under it
    document.addEventListener('pointermove', ev => {
      const t = ev.target && ev.target.closest && ev.target.closest('.glow'); if (!t) return;
      const r = t.getBoundingClientRect(); t.style.setProperty('--mx', (ev.clientX - r.left) + 'px'); t.style.setProperty('--my', (ev.clientY - r.top) + 'px');
    }, { passive: true });
  }

  function progress() {
    const bar = document.createElement('div'); bar.className = 'progress'; bar.setAttribute('aria-hidden', 'true'); document.body.appendChild(bar);
    let raf = 0;
    const set = () => { raf = 0; const h = document.documentElement.scrollHeight - innerHeight; bar.style.transform = `scaleX(${h > 0 ? Math.min(1, scrollY / h) : 0})`; };
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(set); }, { passive: true }); addEventListener('resize', set); set();
  }

  // children of these groups come in one after another; the other blocks come in on their own
  function reveal() {
    const items = [];
    ['.tiles', '.pipe', '.four', '.scen', '.principles', '.links', '.logos'].forEach(g => $$(g).forEach(p =>
      Array.from(p.children).forEach((c, i) => { c.style.setProperty('--d', Math.min(i * 0.06, 0.4) + 's'); items.push(c); })));
    $$('.card, details.more, .formula, section h2, section h3, .lede, .secd').forEach(e => { if (!items.includes(e) && !e.closest('.four, .tiles, .pipe')) items.push(e); });
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return; const t = e.target; io.unobserve(t); t.classList.add('in');
      const d = parseFloat(t.style.getPropertyValue('--d')) || 0;
      setTimeout(() => t.classList.remove('rv', 'in'), (d + 0.75) * 1000);  // afterwards the hover transitions apply again
    }), { rootMargin: '0px 0px -6% 0px', threshold: 0.06 });
    items.forEach(t => { if (t.getBoundingClientRect().bottom < 0) return; t.classList.add('rv'); io.observe(t); });  // above the view at load: as is
  }

  // headline numbers count up from 0 to their value once (1,000+ / 74.3% / 1.0–1.8 / ~14×), keeping their format
  const NUM = /(\d[\d,]*(?:\.\d+)?)/;
  function countUp(el) {
    const jobs = [], w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    while (w.nextNode()) { const n = w.currentNode, src = n.nodeValue; if (NUM.test(src)) jobs.push({ n, src, parts: src.split(NUM) }); }
    if (!jobs.length) return;
    const fmt = (s, p) => { const dec = (s.split('.')[1] || '').length, v = parseFloat(s.replace(/,/g, '')) * p;
      return s.includes(',') ? v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }) : v.toFixed(dec); };
    let t0 = null; const dur = 1200;
    const step = ts => { if (t0 === null) t0 = ts; const t = Math.min(1, (ts - t0) / dur), p = 1 - Math.pow(1 - t, 3);
      jobs.forEach(j => { j.n.nodeValue = t < 1 ? j.parts.map((s, i) => i % 2 ? fmt(s, p) : s).join('') : j.src; });
      if (t < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
  function counters() {
    const io = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; io.unobserve(e.target); countUp(e.target); }), { threshold: 0.6 });
    $$('.tiles b, .pnode.pout b').forEach(e => io.observe(e));
  }

  function init() {
    hover();
    if (still || !('IntersectionObserver' in window)) return;
    progress(); reveal();
    // the Hz tile is filled in by the page's own script: count once the page has loaded
    if (document.readyState === 'complete') counters(); else addEventListener('load', counters);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
