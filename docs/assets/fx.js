/* fx.js: motion layer (see fx.css). Reveal on scroll, cursor spotlight, count-up numbers, scroll progress, hero glow.
   Nothing here changes content: with JS off or prefers-reduced-motion the page is the static one. */
(function () {
  const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $$ = (s, r) => [...(r || document).querySelectorAll(s)];

  // ---- hero glow + scroll progress (decorative, aria-hidden)
  const bg = document.createElement('div'); bg.className = 'fx-bg'; bg.setAttribute('aria-hidden', 'true');
  bg.innerHTML = '<div class="fx-aura"></div><div class="fx-aura b"></div>';
  document.body.prepend(bg);
  const prog = document.createElement('div'); prog.className = 'fx-prog'; prog.setAttribute('aria-hidden', 'true');
  document.body.appendChild(prog);
  let pq = false;
  const setProg = () => { pq = false; const h = document.documentElement, m = h.scrollHeight - h.clientHeight;
    prog.style.setProperty('--p', m > 0 ? Math.min(1, h.scrollTop / m).toFixed(4) : 0); };
  addEventListener('scroll', () => { if (!pq) { pq = true; requestAnimationFrame(setProg); } }, { passive: true });
  setProg();

  // ---- pipeline arrows pulse one after another
  $$('.pipe>i').forEach((a, k) => a.style.setProperty('--k', k));

  if (reduce) return;
  document.documentElement.classList.add('fx-on');

  // ---- hero entrance
  ['h1.brand', '.tagline', '.byline', '.links'].forEach((s, i) => { const e = document.querySelector(s);
    if (e) { e.classList.add('fx-hero'); e.style.setProperty('--i', i); } });
  $$('.wrap>.tiles>div').forEach((e, i) => { e.classList.add('fx-hero'); e.style.setProperty('--i', 4 + i * .6); });
  // drop the entrance class once it has played, so hover transforms are not held by the animation's fill
  $$('.fx-hero').forEach(e => e.addEventListener('animationend', ev => { if (ev.target === e) e.classList.remove('fx-hero'); }));

  // ---- count-up: the first number in each text node of these elements runs from 0 to its value
  const COUNT = '.tiles b,.pnode em.px,.pnode strong.ptot';
  const countUp = el => {
    if (el.dataset.fxc) return; el.dataset.fxc = '1';
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), jobs = [];
    for (let n; (n = w.nextNode());) {
      const m = n.nodeValue.match(/\d[\d,]*(?:\.\d+)?/); if (!m) continue;
      const raw = m[0], val = parseFloat(raw.replace(/,/g, '')), dec = (raw.split('.')[1] || '').length, comma = raw.includes(',');
      const pre = n.nodeValue.slice(0, m.index), post = n.nodeValue.slice(m.index + raw.length);
      jobs.push(t => { let x = (val * t).toFixed(dec); if (comma) x = Number(x).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
        n.nodeValue = pre + (t >= 1 ? raw : x) + post; });
    }
    if (!jobs.length) return;
    el.classList.add('fx-num');
    const t0 = performance.now(), D = 1300;
    const f = now => { const t = Math.min(1, (now - t0) / D), e = 1 - Math.pow(1 - t, 3); jobs.forEach(j => j(e)); if (t < 1) requestAnimationFrame(f); };
    requestAnimationFrame(f);
  };

  // ---- reveal on scroll
  const R = ['section h2', 'section .headrow', 'section h3.sub', '.lederow', 'section p.lede', '.tldr', '.toc', '.card', '.pipe>.pnode',
    '.four>*', '.cards3>*', '.scen>.sc', '.principles>div', '.formula', '.obj', '.vd-h', '.cmpwrap>*', '.bib', 'details.secd', '.osp', '.contact'].join(',');
  const all = $$(R).filter(e => !e.closest('.fx-hero'));
  const set = new Set(all);
  const targets = all.filter(e => { for (let p = e.parentElement; p; p = p.parentElement) if (set.has(p)) return false; return true; });
  const io = new IntersectionObserver(es => es.forEach(en => {
    if (!en.isIntersecting) return; const e = en.target; e.classList.add('fx-in'); io.unobserve(e);
    // after the reveal, hand the element back to its normal (hover) styles; headings keep .fx-in for their underline
    setTimeout(() => { e.classList.remove('fx-r'); if (!e.querySelector('h2') && !e.matches('h2')) e.classList.remove('fx-in'); }, 1300);
    $$(COUNT, e).concat(e.matches(COUNT) ? [e] : []).forEach(c => setTimeout(() => countUp(c), 150));
  }), { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
  targets.forEach(e => {
    const sib = [...e.parentElement.children].filter(x => targets.includes(x));
    e.style.setProperty('--d', Math.min(6, sib.indexOf(e))); e.classList.add('fx-r'); io.observe(e);
  });
  // the five headline numbers count once the page (and the Hz fact) is ready
  // (registered after the page's own DOMContentLoaded handler, which fills in the Hz value first)
  const tiles = () => setTimeout(() => $$('.wrap>.tiles b').forEach(countUp), 300);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', tiles); else tiles();
  // pipeline numbers in case the pipeline itself is not a reveal target
  const io2 = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) { countUp(en.target); io2.unobserve(en.target); } }), { threshold: .5 });
  $$('.pnode em.px,.pnode strong.ptot').forEach(e => io2.observe(e));
})();
