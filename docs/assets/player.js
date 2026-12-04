/* player.js: one demo card per <div class="demo" data-ep="ID">, built from window.EPS[ID] (extract_eps.py).
   Card = Observation (desk view + wrist camera videos; the opaque "native, 1x" / 2x switch at the card's top right), the reasoning box (the model's own text, streamed at the
   measured 2x B300 decode speed of retime_pages2.py), the turn's JSON action, and five pills: this turn's tok/s and
   policy frequency (left), the episode's average frequency and reasoning / execution shares (right).
   Timing as the 1080p replay pages: a turn = 0.3 s first token + its think tokens at the per-0.5 s measured speed
   (tr.seg) + its recorded motion at the simulator's 20 Hz (one H.264 video per camera); turn 1 is the prefilled prompt (shown whole, no clock). */
(function () {
  // each episode carries its simulator's control rate (e.hz: LIBERO 20, RoboLab 15, RoboDojo 25) and camera names (e.cams)
  const TTFT = 0.3, EXEC = 1.5, HOLD = 2.5, CAM = ['Desk view', 'Wrist camera'];
  const segAt = (tr, s) => { const S = tr.seg; let i = 0; while (i + 1 < S.length && S[i + 1][0] <= s) i++; return S[i]; };
  const execOf = (tr, hz) => (tr.nm ? tr.nm / (hz || 20) : EXEC);
  const int = v => Math.round(v).toLocaleString('en-US');

  function stats(e) {
    let th = 0, ex = 0;
    e.turns.forEach((tr, k) => { if (k) th += TTFT + tr.ths; ex += execOf(tr, e.hz); });
    return { avg: (e.turns.length - 1) / th, rs: th / (th + ex), ex: ex / (th + ex) };
  }
  window.epStats = stats;

  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  function jsonHTML(src) {
    const re = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(true|false|null)|([{}\[\],:])/g;
    let out = '', last = 0, m;
    while ((m = re.exec(src))) {
      out += esc(src.slice(last, m.index)); last = re.lastIndex;
      if (m[1]) out += m[2] ? '<span class="jk">' + esc(m[1]) + '</span><span class="jp">' + m[2] + '</span>' : '<span class="js">' + esc(m[1]) + '</span>';
      else if (m[3]) out += '<span class="jn">' + m[3] + '</span>';
      else if (m[4]) out += '<span class="jn">' + m[4] + '</span>';
      else out += '<span class="jp">' + m[5] + '</span>';
    }
    return out + esc(src.slice(last));
  }

  class Card {
    constructor(host, e) {
      this.e = e; this.ctrlHz = e.hz || 20; this.rate = 2; this.t = 0; this.k = -1; this.chars = -1; this.visible = true; this.ready = false;
      host.classList.add('env-' + (e.suite || '').split(' ')[0].toLowerCase().replace(/[^a-z-]/g, ''));
      this.sched = []; let s = 0;
      e.turns.forEach((tr, k) => {
        const lead = k ? TTFT : 0, th = k ? tr.ths : 0, ex = execOf(tr, e.hz);
        this.sched.push({ start: s, t0: s + lead, t1: s + lead + th, end: s + lead + th + ex }); s += lead + th + ex;
      });
      this.total = s; this.S = stats(e);
      host.innerHTML =
        '<div class="pc-task"></div>' +
        '<div class="pc">' +
        '<div class="pc-head"><span class="pc-h">Observation</span>' +
        '<div class="pc-speed" role="group" aria-label="Playback speed"><button type="button" data-r="1">native, 1×</button><button type="button" data-r="2" class="on">2×</button></div></div>' +
        '<div class="pc-cams cams-' + e.vids.length + '">' + e.vids.map((v, j) => '<div class="pc-cam"><video muted playsinline preload="auto" data-mp4="' + v + '" data-webm="' + v.replace(/\.mp4$/, '.webm') + '"></video><span class="pc-lab">' + ((e.cams || CAM)[j] || '') + '</span></div>').join('') + '</div>' +
        '<div class="pc-reason"><div class="pc-rh"><span class="pc-h">VLM reasoning</span><span class="pc-rbar"><i></i></span></div><div class="pc-text"></div><pre class="pc-json"></pre></div>' +
        '<div class="pc-pills"><div class="pc-l"><span class="pill p-tps"><b></b> tok/s</span><span class="pill p-hz"><b></b> Hz</span></div>' +
        '<div class="pc-r"><span class="pill p-avg">avg <b></b> Hz</span><span class="pill p-rs">reasoning <b></b>%</span><span class="pill p-ex">execution <b></b>%</span></div></div>' +
        '</div>';
      const q = c => host.querySelector(c);
      // the task as short goals, each object with its (static) icon
      const part = o => (o.icon ? '<img class="pc-ico" alt="" src="assets/icons/' + o.icon + '.png">' : '') +
        '<span>' + esc(o.text) + '</span>';
      q('.pc-task').innerHTML = '<span class="pc-tl">Task:</span>' + (e.goals || []).map(g =>
        '<span class="pc-goal">' + part(g.from) + '<i>→</i>' + part(g.to) + '</span>').join('');
      this.rbar = q('.pc-rbar i');
      this.vids = [...host.querySelectorAll('.pc-cams video')]; this.text = q('.pc-text'); this.json = q('.pc-json');
      this.tps = q('.p-tps b'); this.hz = q('.p-hz b');
      q('.p-avg b').textContent = this.S.avg.toFixed(2);
      q('.p-rs b').textContent = Math.round(100 * this.S.rs);
      q('.p-ex b').textContent = Math.round(100 * this.S.ex);
      host.querySelectorAll('.pc-speed button').forEach(b => b.addEventListener('click', () => {
        this.rate = +b.dataset.r; host.querySelectorAll('.pc-speed button').forEach(x => x.classList.toggle('on', x === b));
      }));
      new IntersectionObserver(es => es.forEach(x => { this.visible = x.isIntersecting; }), { rootMargin: '200px' }).observe(host);
      this.render();
    }
    pauseAll() { this.vids.forEach(v => { if (!v.paused) v.pause(); }); }
    showTurn(k) {
      const tr = this.e.turns[k]; this.k = k; this.chars = -1;
      this.json.innerHTML = jsonHTML(tr.action); this.json.classList.remove('on');
      this.hz.textContent = k ? (1 / (TTFT + tr.ths)).toFixed(2) : '–';
    }
    tick(dt) {
      this.t += dt * this.rate;
      if (this.t > this.total + HOLD) this.t = 0;
      this.render();
    }
    render() {
      const t = Math.min(this.t, this.total);
      let k = this.sched.findIndex(x => t < x.end); if (k < 0) k = this.sched.length - 1;
      if (k !== this.k) this.showTurn(k);
      const x = this.sched[k], tr = this.e.turns[k];
      let g = tr.tokens, v = t < x.t0 ? tr.vprev : tr.vlast;
      if (x.t1 > x.t0 && t >= x.t0 && t < x.t1 && tr.seg.length) {
        const s = t - x.t0, sg = segAt(tr, s); g = Math.min(tr.tokens, sg[1] + sg[2] * (s - sg[0])); v = sg[2];
      } else if (t < x.t0) g = 0;
      const n = Math.round((tr.tokens ? g / tr.tokens : 1) * tr.think.length);
      if (n !== this.chars) { this.text.textContent = tr.think.slice(0, n); this.text.scrollTop = this.text.scrollHeight; this.chars = n; }
      this.json.classList.toggle('on', t >= x.t1);
      this.rbar.style.width = (100 * (tr.tokens ? g / tr.tokens : 1)) + '%';
      this.tps.textContent = (this.e.tpsPrefix || '') + int(v);  // e.tpsPrefix '~': an approximate replay speed (comparison page)
      // the cameras: turn k's observation (video frame base) while it thinks, then its motion frames at the
      // simulator's control rate (this.ctrlHz); the videos play by themselves through a motion and are only re-aimed when they drift
      const HZ = this.ctrlHz, fi = (!tr.nm || t < x.t1) ? tr.base : tr.base + 1 + Math.min(tr.nm - 1, Math.floor((t - x.t1) * HZ));
      const want = (fi + 0.5) / HZ, moving = tr.nm > 0 && t >= x.t1 && t < x.end && this.t < this.total;
      this.vids.forEach(v => {
        if (v.readyState < 1) return;
        if (moving) {
          if (v.playbackRate !== this.rate) v.playbackRate = this.rate;
          if (v.paused) { v.currentTime = want; const p = v.play(); if (p) p.catch(() => {}); v._at = -1; }
          else if (Math.abs(v.currentTime - want) > 0.2) v.currentTime = want;
        } else {
          if (!v.paused) v.pause();
          if (v._at !== fi) { v.currentTime = want; v._at = fi; }
        }
      });
    }
  }

  const cards = [];
  window.PLAYER_CARDS = cards;  // the comparison page restarts a pair of cards together when its model toggle switches
  // Every camera video is downloaded whole before anything plays (a slow network then never stalls a card mid-motion):
  // fetched into memory with a progress bar (#demo-loader), handed to its <video> as a blob URL, and all cards start
  // together once every video has decoded its first frame. Without fetch (file:// pages) the videos load by src.
  function loadAll(videos, onProgress) {
    const probe = document.createElement('video');
    const ext = probe.canPlayType('video/mp4; codecs="avc1.640028"') ? 'mp4' : 'webm';
    // each distinct file is downloaded once, however many cards show it (the theme-variant page repeats the episodes)
    const urls = [...new Set(videos.map(v => v.dataset[ext]))];
    const got = urls.map(() => 0), size = urls.map(() => 0);
    const report = () => { const t = size.reduce((a, b) => a + b, 0); onProgress(t ? got.reduce((a, b) => a + b, 0) / t : 0); };
    const ready = v => new Promise(res => { if (v.readyState >= 2) return res(); v.addEventListener('loadeddata', res, { once: true }); v.addEventListener('error', res, { once: true }); });
    const blobs = urls.map(async (url, i) => {
      try {
        const r = await fetch(url); if (!r.ok || !r.body) throw new Error(r.status);
        size[i] = +r.headers.get('Content-Length') || 1; const rd = r.body.getReader(), parts = [];
        for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got[i] += value.length; report(); }
        got[i] = size[i]; report();
        return URL.createObjectURL(new Blob(parts, { type: 'video/' + ext }));
      } catch (err) { size[i] = got[i] = 1; report(); return url; }
    });
    return Promise.all(videos.map(async v => { v.src = await blobs[urls.indexOf(v.dataset[ext])]; v.load(); await ready(v); }));
  }
  // A group of cards gets its own loader bar and starts once its videos are in: the page's main grid at once, each
  // collapsed <details class="more"> section only when it is first opened (nothing of it is downloaded before)
  function startGroup(group, before, label) {
    const box = document.createElement('div');
    box.className = 'demo-loader'; if (!before.closest('details')) box.id = 'demo-loader';
    box.innerHTML = '<span>' + label + '</span><i><b></b></i><em>0%</em>';
    before.parentNode.insertBefore(box, before);
    const host = before.closest('details') || document.body; host.classList.add('demos-loading');
    return loadAll(group.flatMap(c => c.vids), f => { box.querySelector('b').style.width = (100 * f) + '%'; box.querySelector('em').textContent = Math.round(100 * f) + '%'; })
      .then(() => { host.classList.remove('demos-loading'); box.classList.add('done'); group.forEach(c => { c.t = 0; c.render(); c.ready = true; }); });
  }
  window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.demo[data-ep]').forEach(h => { const e = (window.EPS || {})[h.dataset.ep]; if (e) { const c = new Card(h, e); c.host = h; cards.push(c); } });
    let last = null;
    const frame = ts => {
      const dt = last === null ? 0 : Math.min(0.1, (ts - last) / 1000); last = ts;
      cards.forEach(c => { if (c.ready && c.visible) c.tick(dt); else c.pauseAll(); });
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    const main = cards.filter(c => !c.host.closest('details.more')), grid = document.getElementById('demos');
    if (grid && main.length) startGroup(main, grid, 'Loading demos').then(() => document.dispatchEvent(new CustomEvent('demos-ready', { detail: main })));
    const startDetails = d => {
      if (!d.open || d.dataset.started) return; d.dataset.started = '1';
      const group = cards.filter(c => d.contains(c.host)), g = d.querySelector('.grid');
      if (group.length && g) startGroup(group, g, 'Loading ' + (d.dataset.name || 'demos'));
    };
    document.querySelectorAll('details.more').forEach(d => { d.addEventListener('toggle', () => startDetails(d)); startDetails(d); });
  });
})();
