// Pitch Lab, step 4: the owner labeler (calibrate.js) adapted for contributors. Same one-window layout, click-first-then-name,
// fixed to-scale map, 4x loupe, marker style and shortcuts (LabelCore). Changes (spec 1.7): camera-relative names, no
// dead-ball corners or Flip, Easy/All map filter, live contributor feedback (PitchLabCore), skip reasons, swap, Done card.
// All text goes in with textContent. Uses the app object PL (pitch_lab_app.js) for frames, navigation and storage.
(function (root) {
  'use strict';
  const $ = id => document.getElementById(id), LC = root.LabelCore, PC = root.PitchLabCore, Draw = root.PitchDraw;
  const SVGNS = 'http://www.w3.org/2000/svg';
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const svgEl = (tag, attrs, text) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs || {}) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
  const nameOf = n => PC.labName(n), cap = PC.capital;
  const I18n = root.PitchI18n, tt = (key, p) => I18n.t(key, p);
  // The skip reasons are DATA (they go into sampler.json in English); only their display is translated.
  const SKIP_REASONS = ["Can't see enough lines", 'Too blurry', 'Replay, close-up or graphics', "Can't tell which lines they are", 'Camera is behind a goal', 'Other'];
  const skipText = r => I18n.t('sk.r.' + SKIP_REASONS.indexOf(r));
  const WORDS = { 'spot on': 'w.spot', close: 'w.close', 'check this one': 'w.check' };   // per-point words from PitchLabCore are English data
  const COACH_TARGET = ['vwrap', 'loupeBox', 'pickBox', 'doneBtn'];
  let PL = null, f = null, catalogList = [], image = new Image(), size = { width: 1, height: 1 };
  let zoom = 'fit', selected = null, hover = null, armed = null, pending = null, loupeAt = null, keyBuf = null, keyTimer = null, spaceDown = false;
  let a = null, swap = null, fb = null, after = false, skipping = false, coach = -1, lastTouch = Date.now(), fitBox = '';
  let easyOnly = true;
  const canvas = () => $('image'), marks = () => $('marks'), viewport = () => $('viewport');
  const pointByName = n => f.state.points.find(p => p.name === n);
  const active = () => PL && PL.screen === 'label';

  function init(app) {
    PL = app;
    catalogList = PC.LAB_NAMES.map(name => ({ name }));
    try { easyOnly = localStorage.getItem('pitchlab:mapAll') !== '1'; } catch (e) { easyOnly = true; }
    buildDiagram(); wire();
    I18n.onChange(() => {   // language switched: static text is done by PitchI18n; redo what this screen draws itself
      buildDiagram();
      if (!f) return;
      recompute(); renderAll();
      if (after) renderAfter();
    });
  }
  // ---- open a frame (index into PL.frames, or the practice frame)
  function open(frame) {
    f = frame; selected = null; hover = null; armed = null; pending = null; loupeAt = null; resetKey(); after = false; skipping = false;
    zoom = 'fit'; fitBox = '';
    $('afterCard').hidden = true; $('skipBox').hidden = true;
    image = new Image();
    image.onload = () => { size = { width: f.width, height: f.height }; const c = canvas(), m = marks(); c.width = m.width = f.width; c.height = m.height = f.height; c.getContext('2d').drawImage(image, 0, 0); applyZoom('fit'); changedView(); };
    image.src = f.url;
    size = { width: f.width, height: f.height };
    $('practiceBadge').hidden = !f.practice; $('practiceEnd').hidden = !f.practice;
    for (const id of ['skipBtn', 'swapBtn', 'prevBtn', 'nextBtn']) $(id).hidden = !!f.practice;
    if (!f.practice && PL.tutorialPending()) showCoach(0); else hideCoach();
    recompute(); renderAll();
  }
  function recompute() {
    a = PC.assess(f.state.points, PL.catalog);
    swap = PC.swapHint(f.state.points, PL.catalog, a);
    if (!f.dismissed) f.dismissed = [];
    const near = pending ? f.state.points.findIndex(p => Math.hypot(p.pixel.x - pending.pixel.x, p.pixel.y - pending.pixel.y) < PC.T.nearPx) + 1 : 0;
    fb = PC.feedback(f.state.points, a, { pending: !!pending, nearIndex: near, swap, dismissed: new Set(f.dismissed) });
    if (f.m && fb.kind === 'warn' && !f.m.warnings.includes(fb.id)) f.m.warnings.push(fb.id);
    if (f.status === 'done' && !PC.doneCheck(f.state.points, a).ok) f.status = 'todo';   // edits can undo a finished frame
  }
  function changed(kind) {
    lastTouch = Date.now();
    if (kind && f.m) f.m[kind] = (f.m[kind] || 0) + 1;
    recompute(); renderAll(); if (!f.practice) PL.save();
  }

  // ---- zoom and drawing (calibrate.js)
  function scale() { return zoom === 'fit' ? Math.min(1, ($('vwrap').clientWidth - 6) / size.width, ($('vwrap').clientHeight - 6) / size.height) : zoom; }
  function applyZoom(next, anchor) {
    const vp = viewport(), before = scale(), rect = vp.getBoundingClientRect();
    zoom = next === 'fit' ? 'fit' : Math.min(8, Math.max(0.1, next));
    const after_ = scale(), w = Math.round(size.width * after_) + 'px', h = Math.round(size.height * after_) + 'px';
    for (const c of [canvas(), marks()]) { c.style.width = w; c.style.height = h; }
    if (zoom === 'fit') I18n.set($('zoomLabel'), 'lb.zoomLabel', { pct: Math.round(after_ * 100) }); else { I18n.set($('zoomLabel'), null); $('zoomLabel').textContent = Math.round(after_ * 100) + '%'; }
    if (anchor) { vp.scrollLeft = (anchor.x + vp.scrollLeft - rect.left) * after_ / before - (anchor.x - rect.left); vp.scrollTop = (anchor.y + vp.scrollTop - rect.top) * after_ / before - (anchor.y - rect.top); }
    drawMarks();
  }
  function marker(c, p, k, o) {   // small centre dot with a gap, thin arms, dark halo; state also shown by ring/label
    const g = 4 * k, arm = 11 * k, x = p.x, y = p.y;
    const strokes = [[x - g - arm, y, x - g, y], [x + g, y, x + g + arm, y], [x, y - g - arm, x, y - g], [x, y + g, x, y + g + arm]];
    for (const [w, col] of [[3.2 * k, 'rgba(0,0,0,.85)'], [1.3 * k, o.colour]]) {
      c.lineWidth = w; c.strokeStyle = col; c.beginPath();
      for (const s of strokes) { c.moveTo(s[0], s[1]); c.lineTo(s[2], s[3]); }
      c.stroke();
    }
    c.fillStyle = 'rgba(0,0,0,.85)'; c.beginPath(); c.arc(x, y, 2.4 * k, 0, 6.2832); c.fill();
    c.fillStyle = o.colour; c.beginPath(); c.arc(x, y, 1.5 * k, 0, 6.2832); c.fill();
    if (o.ring) {
      for (const [w, col] of [[3.2 * k, 'rgba(0,0,0,.85)'], [1.6 * k, o.colour]]) {
        c.lineWidth = w; c.strokeStyle = col; c.setLineDash(o.dashed ? [4 * k, 3 * k] : []); c.beginPath(); c.arc(x, y, g + arm + 3 * k, 0, 6.2832); c.stroke();
      }
      c.setLineDash([]);
    }
    if (o.label) {
      c.font = 'bold ' + Math.round(14 * k) + 'px system-ui,sans-serif'; c.textBaseline = 'alphabetic';
      const w = c.measureText(o.label).width, off = (g + arm) * 0.8;
      let tx = x + off; const ty = Math.max(16 * k, y - off);
      if (tx + w + 2 * k > c.canvas.width) tx = Math.max(2 * k, x - off - w);
      c.fillStyle = 'rgba(0,0,0,.78)'; c.fillRect(tx - 2 * k, ty - 14 * k, w + 4 * k, 18 * k);
      c.fillStyle = o.colour === '#46e07a' ? '#c9ffd8' : o.colour; c.fillText(o.label, tx, ty);
    }
  }
  function drawMarks() {
    if (!f) return;
    const m = marks(), ctx = m.getContext('2d'), k = 1 / scale();
    ctx.clearRect(0, 0, m.width, m.height);
    if (after && a.matrix) Draw.drawOverlay(ctx, a.matrix, size.width, size.height, k);   // the frame's own fit, after Done only
    f.state.points.forEach((p, i) => {
      const isWorst = p.name === a.worst, isSel = p.name === selected, show = isSel || p.name === hover;
      const colour = isWorst ? '#ff5a6a' : isSel ? '#33d6ff' : p.obstructed ? '#ffa43a' : '#46e07a';
      let label = String(i + 1) + (p.obstructed ? tt('mk.hidden') : '') + (isWorst ? tt('mk.check') : '');
      if (show) label += ' ' + nameOf(p.name);
      marker(ctx, p.pixel, k, { colour, ring: isSel || p.obstructed || isWorst, dashed: p.obstructed && !isSel, label });
    });
    if (pending) marker(ctx, pending.pixel, k, { colour: '#ffe14d', ring: true, dashed: true, label: '? ' + tt(pending.obstructed ? 'mk.pending.hidden' : 'mk.pending') });
    drawLoupe();
  }
  function drawLoupe() {
    const loupe = $('loupe'), lctx = loupe.getContext('2d'), L = loupe.width, LZ = 4;
    lctx.imageSmoothingEnabled = false; lctx.fillStyle = '#000'; lctx.fillRect(0, 0, L, L);
    if (!loupeAt || !image.naturalWidth) { lctx.fillStyle = '#c2d0de'; lctx.font = '13px system-ui'; lctx.fillText(tt('lb.loupe.move'), 18, L / 2); return; }
    const r = LC.loupeRect(loupeAt, L, LZ);
    lctx.drawImage(image, r.sx, r.sy, r.side, r.side, 0, 0, L, L);
    const dot = (p, colour) => { const q = { x: (p.x - r.sx) * LZ, y: (p.y - r.sy) * LZ }; if (q.x < -10 || q.y < -10 || q.x > L + 10 || q.y > L + 10) return; lctx.lineWidth = 3; lctx.strokeStyle = 'rgba(0,0,0,.85)'; lctx.beginPath(); lctx.arc(q.x, q.y, 7, 0, 6.2832); lctx.stroke(); lctx.lineWidth = 1.5; lctx.strokeStyle = colour; lctx.stroke(); };
    for (const p of f.state.points) dot(p.pixel, p.name === a.worst ? '#ff5a6a' : p.name === selected ? '#33d6ff' : '#46e07a');
    if (pending) dot(pending.pixel, '#ffe14d');
    const c = L / 2, gap = 5, arm = 16;
    for (const [w, col] of [[3, 'rgba(0,0,0,.9)'], [1, '#ffffff']]) {
      lctx.lineWidth = w; lctx.strokeStyle = col; lctx.beginPath();
      lctx.moveTo(c - gap - arm, c); lctx.lineTo(c - gap, c); lctx.moveTo(c + gap, c); lctx.lineTo(c + gap + arm, c);
      lctx.moveTo(c, c - gap - arm); lctx.lineTo(c, c - gap); lctx.moveTo(c, c + gap); lctx.lineTo(c, c + gap + arm); lctx.stroke();
    }
  }

  // ---- the map: owner's to-scale layout (LabelCore.pitchLayout), camera at the bottom, without in-goal strips or dead-ball corners
  function buildDiagram() {
    const svg = $('diagram'); svg.replaceChildren();
    const lay = LC.pitchLayout(null, false), P = lay.map;
    svg.setAttribute('viewBox', '-9 -6 118 82');
    const text = (x, y, str, size, extra) => svg.append(svgEl('text', Object.assign({ x, y, fill: '#c2d0de', 'font-size': size, 'text-anchor': 'middle' }, extra || {}), str));
    svg.append(svgEl('rect', { x: 0, y: 0, width: 100, height: 70, fill: '#12301f' }));
    for (const l of lay.lines) if (!l.schematic && Math.min(l.x1, l.x2) >= 0 && Math.max(l.x1, l.x2) <= 100)
      svg.append(svgEl('line', Object.assign({ x1: l.x1, y1: l.y1, x2: l.x2, y2: l.y2, stroke: '#b8d6c8', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke' }, l.dashed ? { 'stroke-dasharray': '4 3' } : {})));
    [0, 5, 22, 40, 50, 60, 78, 95, 100].forEach((x, i) => { const q = P(x, -2.2); text(q.x, q.y, String(i + 1), 3, { fill: '#9fb2c6' }); });
    [0, 5, 15, 55, 65, 70].forEach((y, i) => text(-3.4, y + 1, String(i + 1), 3, { fill: '#9fb2c6' }));
    text(-7, 35, tt('dg.left'), 3.2, { transform: 'rotate(-90 -7 35)' }); text(107, 35, tt('dg.right'), 3.2, { transform: 'rotate(90 107 35)' });
    for (const cell of lay.cells) {
      if (cell.kind === 'dead_ball') continue;
      const g = svgEl('g', { class: 'cell', tabindex: '0', role: 'button', 'data-name': cell.name, 'aria-label': cap(nameOf(cell.name)) });
      g.append(svgEl('title', {}, cap(nameOf(cell.name))));
      g.append(svgEl('circle', { cx: cell.x, cy: cell.y, r: 2.7, fill: 'transparent' }));
      const at = cell.x, bt = cell.y, attr = { fill: 'none', stroke: '#d6f5e2', 'stroke-width': 1.6, 'vector-effect': 'non-scaling-stroke', class: 'dot' };
      g.append(cell.kind === 'goal_post' ? svgEl('polygon', Object.assign({ points: [[at - 2.8, bt], [at, bt - 2.8], [at + 2.8, bt], [at, bt + 2.8]].map(p => p.join(',')).join(' ') }, attr))
        : svgEl('circle', Object.assign({ cx: at, cy: bt, r: 2.1 }, attr)));
      g.addEventListener('click', () => pick(cell.name));
      g.addEventListener('keydown', ev => { if (ev.key === 'Enter' && !ev.ctrlKey && !ev.metaKey && !after) { ev.preventDefault(); ev.stopPropagation(); pick(cell.name); } });   // Ctrl+Enter stays "Done"; Enter on the after-frame card means Next
      const tip = () => { $('diagramTip').textContent = f && pointByName(cell.name) ? tt('dg.placed', { name: cap(nameOf(cell.name)) }) : cap(nameOf(cell.name)); };
      g.addEventListener('pointerenter', tip); g.addEventListener('focus', tip);
      g.addEventListener('pointerleave', () => { I18n.set($('diagramTip'), 'dg.legend'); });
      svg.append(g);
    }
    I18n.set($('diagramTip'), 'dg.legend');
  }
  function updateDiagram() {
    $('easyBtn').setAttribute('aria-pressed', String(easyOnly)); $('allBtn').setAttribute('aria-pressed', String(!easyOnly));
    for (const g of $('diagram').querySelectorAll('g.cell')) {
      const n = g.getAttribute('data-name'), p = pointByName(n), dot = g.querySelector('.dot');
      g.classList.toggle('dim', easyOnly && !PC.EASY.has(n));
      dot.setAttribute('fill', p ? (p.name === selected ? '#33d6ff' : p.obstructed ? '#ffa43a' : '#46e07a') : 'none');
      dot.setAttribute('stroke', p ? '#06210f' : n === armed ? '#ffe14d' : '#d6f5e2');
      dot.setAttribute('stroke-width', n === armed ? 3 : p ? 1.4 : 1.6);
      g.setAttribute('aria-pressed', p ? 'true' : 'false');
    }
    const kb = keyBuf === 'g' ? tt('hint.g') : keyBuf ? tt('hint.col', { n: keyBuf }) : '';
    $('pickHint').textContent = kb || (pending ? tt('hint.pending') : armed ? tt('hint.armed', { name: nameOf(armed) }) : tt('hint.idle'));
  }
  function renderMatches() {
    const q = $('search').value.trim(), list = $('matchList');
    if (!q) { list.hidden = true; list.replaceChildren(); return; }
    const names = PC.filterNames(new Set(f.state.points.map(p => p.name)), q, 6);
    list.replaceChildren(...names.map(n => { const b = el('button', cap(nameOf(n))); b.type = 'button'; b.onclick = () => { pick(n); $('search').value = ''; renderMatches(); }; return b; }));
    if (!names.length) list.replaceChildren(el('div', tt('mt.none'), 'muted'));
    list.hidden = false;
  }

  // ---- placing: click the image first (pending marker), then the name
  function place(name, pixel, obstructed) {
    const at = f.state.points.findIndex(p => p.name === name);
    if (at >= 0) { notice(() => tt('n.already', { name: cap(nameOf(name)), n: at + 1 }), 'warn'); return false; }
    const r = LC.addPoint(f.state, catalogList, name, pixel, size, obstructed);
    if (!r.ok) { notice(() => (/^Choose a crossing/.test(r.error) ? tt('lc.choose') : /outside the image/.test(r.error) ? tt('lc.outside') : tt('n.already', { name: cap(nameOf(name)), n: at + 1 })), 'warn'); return false; }
    if (f.practice) PL.practiceCheck(f, name);
    if (coach === 1 || coach === 2) showCoach(3);
    return true;
  }
  function pick(name) {
    if (!f || after) return;
    if (pending) {
      if (!place(name, pending.pixel, pending.obstructed)) { renderAll(); return; }
      pending = null; selected = name; changed(); return;
    }
    const p = pointByName(name);
    if (p) { selected = name; armed = null; loupeAt = p.pixel; notice(() => tt('n.selected', { name: cap(nameOf(name)) }), 'warn'); renderAll(); return; }
    armed = armed === name ? null : name; renderAll();
  }
  let noticeText = null;
  function notice(text, kind) { noticeText = text ? { text, kind: kind || 'info' } : null; renderFeedback(); }   // text may be a function: redone when the language changes
  function cancelPending() { if (pending || armed || keyBuf) { pending = null; armed = null; resetKey(); notice(''); recompute(); renderAll(); } }
  function resetKey() { keyBuf = null; clearTimeout(keyTimer); }
  function doNudge(act) {
    if (after) return;
    if (coach === 1) showCoach(2);
    if (pending) { pending.pixel = LC.nudge(pending.pixel, act.dx, act.dy, act.shift, size); loupeAt = pending.pixel; drawMarks(); return; }
    const p = selected && pointByName(selected); if (!p) return;
    const px = LC.nudge(p.pixel, act.dx, act.dy, act.shift, size);
    if (LC.movePoint(f.state, p.name, px, size)) { loupeAt = px; if (fb && fb.point === p.name) f.m.moves_after_hint++; changed('nudges'); }
  }
  function toggleHidden() {
    if (pending) { pending.obstructed = !pending.obstructed; renderAll(); return; }
    if (selected && LC.toggleObstructed(f.state, selected)) changed();
  }

  // ---- renderers
  function renderPoints() {
    const body = $('points'); body.replaceChildren(); $('count').textContent = String(f.state.points.length);
    if (!f.state.points.length) { const tr = el('tr'), td = el('td', tt('pt.none'), 'muted'); td.colSpan = 5; tr.append(td); body.append(tr); }
    f.state.points.forEach((p, i) => {
      const worst = p.name === a.worst, tr = el('tr', undefined, (worst ? 'worst ' : '') + (p.name === selected ? 'selected' : ''));
      const name = el('td', nameOf(p.name), 'name'); name.title = p.name; name.onclick = () => { selected = p.name; armed = null; loupeAt = p.pixel; renderAll(); };
      const word = a.words[p.name] || '', w = el('td', worst ? tt('pt.worst') : word ? tt(WORDS[word]) : '', 'word' + (word === 'spot on' ? ' spot' : ''));
      if (a.loo[p.name] !== undefined && a.loo[p.name] !== null && word) w.title = tt('pt.loo', { m: (Math.round(a.loo[p.name] * 10) / 10).toFixed(1) });
      const hid = el('button', tt(p.obstructed ? 'pt.hidden' : 'pt.H')); hid.type = 'button'; hid.setAttribute('aria-pressed', String(p.obstructed)); hid.title = tt('pt.hide.title');
      hid.onclick = () => { LC.toggleObstructed(f.state, p.name); changed(); };
      const del = el('button', 'x'); del.type = 'button'; del.title = tt('pt.del.title'); del.setAttribute('aria-label', tt('pt.del.aria', { n: i + 1 }));
      del.onclick = () => { LC.deletePoint(f.state, p.name); if (selected === p.name) selected = null; changed('deletes'); };
      const c1 = el('td'), c2 = el('td'); c1.append(hid); c2.append(del);
      tr.append(el('td', String(i + 1)), name, w, c1, c2); body.append(tr);
    });
    const sel = body.querySelector('tr.selected'); if (sel) {   // scroll only the points panel
      const box = $('pointsScroll');
      if (sel.offsetTop < box.scrollTop) box.scrollTop = sel.offsetTop;
      else if (sel.offsetTop + sel.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = sel.offsetTop + sel.offsetHeight - box.clientHeight;
    }
  }
  function renderFeedback() {
    if (!f) return;
    const msg = $('checkMessage'), show = noticeText || fb;
    msg.textContent = show ? (typeof show.text === 'function' ? show.text() : show.text) : ''; msg.className = show ? show.kind : '';
    msg.setAttribute('role', noticeText && noticeText.kind === 'alert' ? 'alert' : 'status');
    $('swapRow').hidden = !(!noticeText && fb && fb.id === 'swap');
    $('checkCaveat').textContent = f.state.points.length >= 5 && a.spanning ? PC.CAVEAT : '';
  }
  function renderBar() {
    const idx = PL.frames.indexOf(f), n = PL.frames.length, handled = PL.frames.filter(x => x.status !== 'todo').length;
    $('sbFrame').textContent = f.practice ? tt('sb.practice') : tt('sb.frame', { n: idx + 1, total: n });
    $('sbHandled').textContent = f.practice ? tt('sb.right', { n: PL.practice.right || 0 }) : tt('sb.handled', { n: handled, total: n });
    const k = f.state.points.length;
    $('sbPoints').textContent = k >= 6 ? tt('sb.pts.ok', { n: k }) : I18n.tn('sb.pts', k);
    const showLeft = !f.practice && idx > 0;
    $('sbLeft').hidden = $('sbLeftSep').hidden = !showLeft;
    if (showLeft) $('sbLeft').textContent = tt('sb.left', { n: PC.minutesLeft(PL.frames.filter(x => x.status === 'todo').length, PL.frames.filter(x => x.status === 'done').map(x => x.m.active_seconds)) });
  }
  function renderControls() {
    $('undo').disabled = !f.state.undo.length;
    const idx = PL.frames.indexOf(f);
    $('prevBtn').disabled = idx <= 0; $('nextBtn').disabled = idx < 0 || idx >= PL.frames.length - 1;
    $('swapBtn').disabled = !PL.canSwap(f); $('swapBtn').title = PL.canSwap(f) ? tt('lb.swap.title') : PL.swapBlockReason();
    $('finishBtn').hidden = f.practice || !PL.frames.some(x => x.status === 'done');
    $('doneBtn').textContent = tt(f.practice ? 'lb.done.practice' : 'lb.done');
  }
  function renderAll() {
    if (!f) return;
    renderPoints(); renderFeedback(); renderControls(); renderBar(); updateDiagram(); renderMatches();
    const box = $('vwrap').clientWidth + 'x' + $('vwrap').clientHeight;
    if (zoom === 'fit' && box !== fitBox) { fitBox = box; applyZoom('fit'); } else drawMarks();
  }
  function changedView() { fitBox = ''; renderAll(); }

  // ---- Done, after-frame card, skip, navigation
  async function done() {
    if (after) { next(); return; }
    if (pending) { notice(() => tt('n.pending'), 'warn'); return; }
    if (f.practice) { PL.endPractice(); return; }
    const d = PC.doneCheck(f.state.points, a);
    if (!d.ok) { notice(() => PC.doneCheck(f.state.points, a).message, 'alert'); return; }
    if (d.askFifth) {
      const r = await PL.ask(tt('a5.title'), [tt('a5.body')], [['add', tt('a5.add'), true], ['anyway', tt('a5.anyway')]]);
      if (r !== 'anyway') return;
      f.m.done_at_4 = true;
    }
    if (coach >= 0) { PL.tutorialDone('completed'); hideCoach(); }
    f.status = 'done'; notice('');
    PL.frameDone(f, a);
    showAfter();
  }
  function renderAfter() {   // the words on the after-frame card (also redone when the language changes)
    const g = PC.gradeText(a, f.state.points), idx = PL.frames.indexOf(f), doneCount = PL.frames.filter(x => x.status === 'done').length;
    $('afterTitle').textContent = tt('af.title', { sym: a.grade === 'check' ? '!' : '✓', n: idx + 1, grade: g.title });
    $('afterMeta').textContent = tt('af.meta', { n: f.state.points.length, s: Math.round(f.m.active_seconds) });
    $('afterText').textContent = g.text + (a.grade === 'check' ? '' : ' ' + tt('af.check'));
    const avg = PL.frames.filter(x => x.status === 'done').reduce((s, x) => s + x.m.active_seconds, 0) / Math.max(1, doneCount);
    $('afterExtra').textContent = doneCount % 4 === 0 ? tt('af.extra', { n: doneCount, total: PL.frames.length, avg: avg < 60 ? tt('af.avg.under') : tt('af.avg.min', { n: Math.round(avg / 60) }) }) : '';
    $('afterNext').textContent = tt(PL.nextTodo(f) ? 'af.next' : 'af.all');
  }
  function showAfter() {
    after = true; selected = null; armed = null;
    renderAfter();
    $('afterFix').classList.toggle('primary', a.grade === 'check');
    $('afterNext').classList.toggle('primary', a.grade !== 'check');
    $('afterCard').hidden = false; renderAll();
    $(a.grade === 'check' ? 'afterFix' : 'afterNext').focus({ preventScroll: true });
  }
  function fix() { after = false; $('afterCard').hidden = true; renderAll(); }
  function next() { const n = PL.nextTodo(f); if (n) PL.openFrame(n); else PL.show('results'); }
  function showSkip() {
    if (after || f.practice) return;
    skipping = true; I18n.set($('skipTitle'), 'sk.title');
    const box = $('skipReasons'); box.replaceChildren(); $('skipOther').hidden = true; $('skipOther').value = '';
    SKIP_REASONS.forEach((r, i) => { const b = I18n.mk('button', 'sk.r.' + i); b.type = 'button'; b.onclick = () => skipWith(r); box.append(b); });
    I18n.set($('skipCancel'), 'sk.keep'); $('skipBox').hidden = false; box.firstChild.focus({ preventScroll: true });
  }
  function skipWith(reason) {
    pending = null; f.status = 'skipped'; f.skipReason = reason; PL.save();
    I18n.set($('skipTitle'), 'sk.done', { reason: () => skipText(reason) });
    const box = $('skipReasons'); box.replaceChildren();
    if (reason === 'Other') { $('skipOther').hidden = false; $('skipOther').oninput = () => { f.skipOther = $('skipOther').value.slice(0, 300); PL.save(); }; }
    const sw = I18n.mk('button', 'sk.swap', null, 'primary'); sw.type = 'button'; sw.disabled = !PL.canSwap(f); sw.title = PL.canSwap(f) ? '' : PL.swapBlockReason();
    sw.onclick = () => { $('skipBox').hidden = true; skipping = false; PL.swapFrame(f); };
    const just = I18n.mk('button', 'sk.just'); just.type = 'button'; just.onclick = () => { $('skipBox').hidden = true; skipping = false; next(); };
    box.append(sw, just); I18n.set($('skipCancel'), 'sk.undo');
    renderBar();
  }
  function closeSkip() { if (f.status === 'skipped') { f.status = 'todo'; f.skipReason = ''; PL.save(); } $('skipBox').hidden = true; skipping = false; renderAll(); }
  async function leaveTo(go) {   // E-PT-2: never lose a marker without asking
    if (pending) {
      const r = await PL.ask(tt('lv.title'), [tt('lv.body')], [['name', tt('lv.name'), true], ['drop', tt('lv.drop')]]);
      if (r !== 'drop') return;
      pending = null;
    }
    go();
  }
  function step(d) { const i = PL.frames.indexOf(f) + d; if (!f.practice && PL.frames[i]) leaveTo(() => PL.openFrame(PL.frames[i])); }

  // ---- tutorial coach marks (first labelled frame; ? shows them again)
  function showCoach(i) {
    coach = i; I18n.set($('coachText'), 'coach.n', { i: i + 1, text: () => tt('coach.' + i) }); $('coach').hidden = false;
    document.querySelectorAll('.coachTarget').forEach(e => e.classList.remove('coachTarget'));
    $(COACH_TARGET[i]).classList.add('coachTarget');
    I18n.set($('coachNext'), i === 3 ? 'coach.got' : 'coach.next');
  }
  function hideCoach() { coach = -1; $('coach').hidden = true; document.querySelectorAll('.coachTarget').forEach(e => e.classList.remove('coachTarget')); }

  // ---- input
  function key(ev) {
    if (!f) return;
    const t = ev.target || {};
    const typing = LC.typingTarget(t.tagName, t.type, t.isContentEditable);
    if (LC.pageScrollKey({ key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, metaKey: ev.metaKey, altKey: ev.altKey, targetTag: t.tagName, targetType: t.type, isContentEditable: t.isContentEditable,
      inScroller: !!(t.closest && t.closest('#side,#checkBox,dialog')) })) ev.preventDefault();
    if (typing || ev.altKey) return;
    lastTouch = Date.now();
    if (after) {   // after-frame card: Enter = next, E = fix
      if (ev.key === 'Enter' || (ev.key === 'Enter' && ev.ctrlKey)) { ev.preventDefault(); next(); }
      else if (ev.key.toLowerCase() === 'e') { ev.preventDefault(); fix(); }
      return;
    }
    if (skipping) { if (ev.key === 'Escape') { ev.preventDefault(); closeSkip(); } return; }
    if (ev.key === 'Escape' && coach >= 0 && !pending) { ev.preventDefault(); PL.tutorialDone('skipped'); hideCoach(); return; }
    const act = LC.shortcut({ key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, metaKey: ev.metaKey, altKey: ev.altKey, shiftKey: ev.shiftKey, targetTag: t.tagName, targetType: t.type, isContentEditable: t.isContentEditable });
    if (!act) return;
    if (act.action === 'pan') { spaceDown = true; ev.preventDefault(); return; }
    if (ev.repeat && act.action !== 'nudge') { ev.preventDefault(); return; }
    ev.preventDefault();
    switch (act.action) {
      case 'undo': if (LC.undo(f.state)) { if (selected && !pointByName(selected)) selected = null; changed('undo'); } break;
      case 'cancel': cancelPending(); break;
      case 'delete': if (selected && LC.deletePoint(f.state, selected)) { selected = null; changed('deletes'); } break;
      case 'nudge': doNudge(act); break;
      case 'hidden': toggleHidden(); break;
      case 'unusable': showSkip(); break;
      case 'zoomIn': applyZoom(scale() * 1.25); break;
      case 'zoomOut': applyZoom(scale() * 0.8); break;
      case 'next': step(1); break;
      case 'prev': step(-1); break;
      case 'submit': done(); break;
      case 'help': PL.help(); break;
      case 'digit': digit(act.digit); break;
    }
  }
  function digit(d) {
    if (!pending && keyBuf === null) { if (d === '0') applyZoom('fit'); else if (d === '1') applyZoom(1); return; }
    if (d === '0') { applyZoom('fit'); return; }
    const r = PC.keyPick(keyBuf, d);
    clearTimeout(keyTimer);
    if (r.state === 'wait') { keyBuf = r.letter || r.col; keyTimer = setTimeout(() => { resetKey(); updateDiagram(); }, 2500); updateDiagram(); }
    else if (r.state === 'pick') { keyBuf = null; pick(r.name); }
    else { keyBuf = null; notice(() => tt('n.keys'), 'warn'); updateDiagram(); }
  }
  function wire() {
    const nearest = (ev, maxPx) => {
      const rect = canvas().getBoundingClientRect(); let best = null, bestD = maxPx;
      for (const p of f.state.points) { const d = Math.hypot(rect.left + p.pixel.x * rect.width / size.width - ev.clientX, rect.top + p.pixel.y * rect.height / size.height - ev.clientY); if (d <= bestD) { bestD = d; best = p; } }
      return best;
    };
    canvas().addEventListener('pointerdown', ev => { const vp = viewport(); canvas()._down = { x: ev.clientX, y: ev.clientY, sl: vp.scrollLeft, st: vp.scrollTop, pan: ev.button === 1 || spaceDown }; });
    window.addEventListener('pointermove', ev => {
      if (!active() || !f) return;
      const d = canvas()._down, vp = viewport();
      if (d && d.pan) { vp.scrollLeft = d.sl - (ev.clientX - d.x); vp.scrollTop = d.st - (ev.clientY - d.y); return; }
      const px = LC.toNative(ev.clientX, ev.clientY, canvas().getBoundingClientRect(), size.width, size.height);
      if (px) { loupeAt = px; const h = nearest(ev, 12); hover = h ? h.name : null; drawMarks(); }
      else if (hover) { hover = null; drawMarks(); }
    });
    window.addEventListener('pointerup', ev => {
      const d = canvas()._down; canvas()._down = null; lastTouch = Date.now();
      if (!active() || !d || d.pan || ev.button !== 0 || after || skipping) return;
      if (Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 4) return;   // a drag, not a click
      const pixel = LC.toNative(ev.clientX, ev.clientY, canvas().getBoundingClientRect(), size.width, size.height);
      if (!pixel) { notice(() => tt('n.outside'), 'warn'); return; }
      loupeAt = pixel; notice('');
      if (armed) { const name = armed; armed = null; if (place(name, pixel, false)) { selected = name; changed(); } else renderAll(); return; }
      const near = nearest(ev, 9);
      if (near && !pending) { selected = near.name; renderAll(); return; }
      pending = { pixel, obstructed: pending ? pending.obstructed : false }; selected = null; resetKey();
      if (coach === 0) showCoach(1);
      recompute(); renderAll();
    });
    window.addEventListener('keyup', ev => { if (ev.code === 'Space' && active()) { spaceDown = false; ev.preventDefault(); } });
    $('search').addEventListener('input', renderMatches);
    $('search').addEventListener('keydown', ev => {
      if (ev.key === 'Enter') { const names = PC.filterNames(new Set(f.state.points.map(p => p.name)), $('search').value, 1); if (names.length) { pick(names[0]); $('search').value = ''; renderMatches(); $('search').blur(); } ev.stopPropagation(); }
      else if (ev.key === 'Escape') { $('search').value = ''; renderMatches(); $('search').blur(); }
    });
    for (const id of ['loupe', 'zoomBar', 'afterCard', 'skipBox', 'coach']) $(id).addEventListener('wheel', ev => ev.preventDefault(), { passive: false });
    viewport().addEventListener('wheel', ev => { if (!ev.ctrlKey) return; ev.preventDefault(); applyZoom(scale() * (ev.deltaY < 0 ? 1.25 : 0.8), { x: ev.clientX, y: ev.clientY }); }, { passive: false });
    // Safari sends trackpad pinch as gesture events, not ctrl+wheel; without this the whole page zooms.
    let pinchFrom = 1;
    viewport().addEventListener('gesturestart', ev => { ev.preventDefault(); pinchFrom = scale(); });
    viewport().addEventListener('gesturechange', ev => { ev.preventDefault(); applyZoom(pinchFrom * ev.scale, { x: ev.clientX, y: ev.clientY }); });
    window.addEventListener('resize', () => { if (active() && zoom === 'fit') { fitBox = ''; renderAll(); } });
    $('zoomIn').onclick = () => applyZoom(scale() * 1.25); $('zoomOut').onclick = () => applyZoom(scale() * 0.8);
    $('zoomFit').onclick = () => applyZoom('fit'); $('zoom100').onclick = () => applyZoom(1);
    $('undo').onclick = () => { if (LC.undo(f.state)) { if (selected && !pointByName(selected)) selected = null; changed('undo'); } };
    $('prevBtn').onclick = () => step(-1); $('nextBtn').onclick = () => step(1);
    $('skipBtn').onclick = showSkip; $('skipCancel').onclick = closeSkip;
    $('swapBtn').onclick = () => leaveTo(() => PL.swapFrame(f));
    $('finishBtn').onclick = () => leaveTo(() => PL.finishNow());
    $('practiceEnd').onclick = () => PL.endPractice();
    $('doneBtn').onclick = done; $('afterNext').onclick = next; $('afterFix').onclick = fix;
    $('swapYes').onclick = () => {   // rename only: the click itself never moves
      const p = swap && pointByName(swap.from); if (!p) return;
      f.state.undo.push(JSON.stringify(f.state.points));   // one undo step, same snapshot format as LabelCore
      p.name = swap.to; selected = swap.to; f.m.swap_hints_accepted++; changed('renames');
    };
    $('swapNo').onclick = () => { if (swap) { f.dismissed.push('swap:' + swap.from); f.m.swap_hints_declined++; changed(); } };
    $('easyBtn').onclick = () => setEasy(true); $('allBtn').onclick = () => setEasy(false);
    $('whichEnd').onclick = () => PL.help('whichEnd');
    $('coachNext').onclick = () => { if (coach >= 3) { PL.tutorialDone('completed'); hideCoach(); } else showCoach(coach + 1); };
    $('coachSkip').onclick = () => { PL.tutorialDone('skipped'); hideCoach(); };
    ['pointermove', 'keydown', 'wheel'].forEach(t => window.addEventListener(t, () => { lastTouch = Date.now(); }, { passive: true }));
    setInterval(() => {   // active seconds: tab visible, touched in the last 30 s, not on the after-frame card
      if (!active() || !f || f.practice) return;
      if (LC.countsAsWorking(document.visibilityState, Date.now(), lastTouch, after || skipping)) { f.m.active_seconds += 1; if (f.m.active_seconds % 10 === 0) PL.save(); }
      renderBar();
    }, 1000);
  }
  function setEasy(v) { easyOnly = v; try { localStorage.setItem('pitchlab:mapAll', v ? '0' : '1'); } catch (e) { /* storage may be blocked */ } updateDiagram(); }
  root.PitchLabel = { init, open, key, hasPending: () => !!pending, current: () => f, refresh: () => { if (f) { recompute(); renderAll(); } },
    showCoach: () => showCoach(0), state: () => ({ frame: f && f.id, points: f ? f.state.points.map(p => ({ name: p.name, x: p.pixel.x, y: p.pixel.y })) : [], pending: !!pending, after, feedback: fb && fb.text, grade: a && a.grade }) };
})(window);
