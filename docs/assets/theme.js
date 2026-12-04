/* theme.js: motion and interaction for theme.css. Reveal-on-scroll, the hero backdrop, the logo sheen, a cursor spotlight on
   cards, count-up headline numbers, a sliding pill under the chosen toggle button, the reading-progress bar, a back-to-top
   button, and .chart.in so charts.js's marks animate once a figure scrolls into view. Pure enhancement: the page reads
   the same without it (the head's inline script drops html.fx-js again if this file never runs). */
(function () {
  const root = document.documentElement;
  root.classList.add('fx-js'); window.FX = true;
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  function init() {
    // hero backdrop
    const aura = document.createElement('div'); aura.className = 'fx-aura'; aura.setAttribute('aria-hidden', 'true');
    aura.innerHTML = '<i></i><i></i><i></i>'; document.body.prepend(aura);

    // logo sheen: a light band sweeps across the logo's letters (the logo SVG as the mask); http(s) only, as a file:// page
    // cannot use the image as a mask and the band would show as a plain rectangle
    const logo = document.querySelector('h1.brand img');
    if (logo && /^https?:/.test(location.protocol)) {
      const w = document.createElement('span'); w.className = 'fx-logo';
      w.style.marginLeft = '-.08em'; logo.style.marginLeft = '0';  // the wrapper takes the logo's offset (index.html: h1.brand img) so the mask lines up
      logo.parentNode.insertBefore(w, logo); w.appendChild(logo);
      const s = document.createElement('span'); s.className = 'fx-sheen'; s.setAttribute('aria-hidden', 'true');
      const url = 'url("' + (logo.currentSrc || logo.src) + '")'; s.style.webkitMaskImage = url; s.style.maskImage = url;
      const f = document.createElement('span'); f.className = 'fx-flash'; f.setAttribute('aria-hidden', 'true'); f.style.webkitMaskImage = url; f.style.maskImage = url;
      w.appendChild(f); w.appendChild(s);
    }

    // reveal on scroll; siblings come in one after another
    const R = ['.vd-h', 'details.cmpbox', 'section.sec > h2', '.headrow', '#tldr .tldr', '.pipe > .pnode', '.pipe > i', 'figure.card', 'figure.fig',
      '.formula', '.four > div', '.cards3 > a', '.gsub', '.osp', '.os-h', '#cite > h2', '#cite .bib', '.tiles > div', 'h1.small', '.wrap > section > h2', '.tbl'];
    const els = [...new Set($$(R.join(',')))];
    const seen = new Map();
    els.forEach(e => { const p = e.parentElement, n = seen.get(p) || 0; seen.set(p, n + 1);
      e.classList.add('fx-r'); e.style.setProperty('--d', Math.min(n, 8) * 0.07 + 's'); });
    const show = e => { e.classList.add('in');
      if (e.matches('.tiles > div')) countUp(e.querySelector('b'));
      // the reveal delay only applies to coming in: afterwards hovers react at once
      setTimeout(() => e.style.setProperty('--d', '0s'), 1400); };
    if (!('IntersectionObserver' in window) || reduce) els.forEach(show);
    else {
      const io = new IntersectionObserver(es => es.forEach(x => { if (x.isIntersecting) { show(x.target); io.unobserve(x.target); } }), { rootMargin: '0px 0px -6% 0px', threshold: 0.08 });
      els.forEach(e => io.observe(e));
    }

    // charts animate when they come into view (charts.js tags the marks)
    const charts = $$('.chart');
    if (!('IntersectionObserver' in window) || reduce) charts.forEach(c => c.classList.add('in'));
    else { const co = new IntersectionObserver(es => es.forEach(x => { if (x.isIntersecting) { x.target.classList.add('in'); co.unobserve(x.target); } }), { threshold: 0.28 });
      charts.forEach(c => co.observe(c)); }

    // cursor spotlight
    const spots = $$('.tiles > div, figure.card, .formula, .four > div, .cards3 > a, .pnode, #cite .bib');
    spots.forEach(e => e.classList.add('fx-spot'));
    let raf = 0, last = null;
    document.addEventListener('pointermove', ev => { if (ev.pointerType !== 'mouse') return; last = ev;
      if (!raf) raf = requestAnimationFrame(() => { raf = 0; const t = last.target.closest && last.target.closest('.fx-spot'); if (!t) return;
        const r = t.getBoundingClientRect(); t.style.setProperty('--mx', (last.clientX - r.left) + 'px'); t.style.setProperty('--my', (last.clientY - r.top) + 'px'); }); }, { passive: true });

    // sliding pill under the chosen button of each toggle (budget toggles, baseline toggles)
    $$('.seg, .cmp-tog').forEach(c => {
      if (getComputedStyle(c).position === 'static') c.style.position = 'relative';
      const pill = document.createElement('span'); pill.className = 'fx-pill'; pill.setAttribute('aria-hidden', 'true'); c.prepend(pill); c.classList.add('fx-slide');
      const place = () => { const b = c.querySelector(':scope > button.on'); if (!b || !b.offsetWidth) { pill.style.opacity = 0; return; }
        pill.style.opacity = 1; pill.style.width = b.offsetWidth + 'px'; pill.style.height = b.offsetHeight + 'px';
        pill.style.transform = `translate(${b.offsetLeft}px, ${b.offsetTop}px)`; };
      pill.style.transition = 'none'; place(); requestAnimationFrame(() => requestAnimationFrame(() => { pill.style.transition = ''; }));  // no slide on the first placement
      new MutationObserver(place).observe(c, { subtree: true, attributes: true, attributeFilter: ['class'] });
      if ('ResizeObserver' in window) new ResizeObserver(place).observe(c);
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(place);
    });

    // reading progress + back to top
    const bar = document.createElement('div'); bar.className = 'fx-progress'; bar.setAttribute('aria-hidden', 'true'); document.body.appendChild(bar);
    const top = document.createElement('button'); top.type = 'button'; top.className = 'fx-top'; top.setAttribute('aria-label', 'Back to top'); top.title = 'Back to top';
    top.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    top.addEventListener('click', () => window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' })); document.body.appendChild(top);
    let sr = 0;
    const onScroll = () => { sr = 0; const h = root.scrollHeight - innerHeight, y = scrollY;
      bar.style.transform = `scaleX(${h > 0 ? Math.min(1, y / h) : 0})`; top.classList.toggle('on', y > innerHeight * 1.2); };
    addEventListener('scroll', () => { if (!sr) sr = requestAnimationFrame(onScroll); }, { passive: true }); onScroll();
  }

  // count-up: every number in the tile's title rises from 0 to its value (same decimals and thousands separators)
  function countUp(b) {
    if (!b || reduce || b.dataset.counted) return; b.dataset.counted = '1';
    const re = /\d[\d,]*(?:\.\d+)?/g, nodes = [];
    const walk = n => { if (n.nodeType === 3) { if (re.test(n.data)) nodes.push([n, n.data]); re.lastIndex = 0; } else n.childNodes.forEach(walk); };
    walk(b); if (!nodes.length) return;
    const fmt = (v, m) => { const dec = (m.split('.')[1] || '').length, s = v.toFixed(dec);
      return m.includes(',') ? s.replace(/^\d+/, d => (+d).toLocaleString('en-US')) : s; };
    const t0 = performance.now(), T = 1300, ease = p => 1 - Math.pow(1 - p, 3);
    const step = now => { const p = Math.min(1, (now - t0) / T), k = ease(p);
      nodes.forEach(([n, orig]) => { n.data = p < 1 ? orig.replace(re, m => fmt(parseFloat(m.replace(/,/g, '')) * k, m)) : orig; });
      if (p < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }

  // after the page's own DOMContentLoaded work (cards, the Hz headline number), so the counted text is final
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
