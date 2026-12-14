'use strict';
// Calibration page. All text goes in with textContent (or title/aria attributes); nothing from the server is parsed as HTML.
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const matchId = params.get('match'), setId = params.get('set'), frameId = params.get('frame');
const SVGNS = 'http://www.w3.org/2000/svg';
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function svgEl(tag, attrs, text) { const e = document.createElementNS(SVGNS, tag); for (const k in attrs || {}) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; }
let noticeId = 'pickerNotice';
function notify(msg, cls, reloadButton) {
  const box = $(noticeId); box.textContent = msg; box.className = cls || 'muted'; box.title = msg;   // long text is clamped in the fixed-height notice; the title holds all of it
  if (reloadButton && msg) { const b = el('button', 'Reload'); b.onclick = () => location.reload(); box.append(b); }
}
async function api(path, options) {
  let r;
  try { r = await fetch(path, options); } catch (e) { const err = new Error(String(e.message || e)); err.status = null; throw err; }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(data.error || ('HTTP ' + r.status)); e.status = r.status; e.details = data.details; throw e; }
  return data;
}
const send = (method, path, body) => api(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const base = '/api/matches/' + encodeURIComponent(matchId || '');
const frameLink = (set, frame) => '/calibrate?match=' + encodeURIComponent(matchId) + '&set=' + encodeURIComponent(set) + '&frame=' + encodeURIComponent(frame);
const friendly = e => LabelCore.friendlyError(e.status === null ? null : e.status, e.message);
const STATUS_TEXT = { not_started: 'o not started', in_progress: '~ in progress', submitted: 'ok submitted', not_usable: 'x not usable (submitted)' };
const clockTime = d => d.toLocaleTimeString([], { hour12: false });

// ---------------------------------------------------------------- frame list
async function showPicker() {
  $('picker').hidden = false;
  const match = await api(base);
  $('who').textContent = match.id + ' - ' + match.role + ' (locked) - ' + match.filmer + ' / ' + match.ground;
  const box = $('sets'); box.replaceChildren();
  let resume = null;
  for (const s of match.sets) {
    const detail = await api(base + '/sets/' + encodeURIComponent(s.id));
    const next = LabelCore.nextUnfinished(detail.frames, null);
    if (next && !resume) resume = { set: s, frame: next };
    const card = el('section', undefined, 'card');
    const done = detail.frames.filter(f => f.status === 'submitted' || f.status === 'not_usable').length;
    card.append(el('h2', s.label + (s.grading ? ' [grading, blind]' : '') + (s.development_only ? ' [development only]' : '')));
    card.append(el('p', done + ' of ' + detail.frames.length + ' frames submitted' + (s.grading ? '. Every frame here is blind: no lines, no hints, no model output until you submit.' : '.'), 'muted'));
    if (s.purpose) card.append(el('p', s.purpose, 'muted'));
    if (s.restrictions.length) card.append(el('p', 'Restrictions: ' + s.restrictions.join(', '), 'warn'));
    const table = el('table'), head = el('tr');
    for (const h of ['Frame', 'Time (s)', 'Status', 'Points', 'Seconds']) head.append(el('th', h));
    table.append(head);
    for (const f of detail.frames) {
      const tr = el('tr'), a = el('a', 'frame ' + f.frame_index);
      a.href = frameLink(s.id, f.frame_id);
      const first = el('td'); first.append(a);
      tr.append(first, el('td', f.time_seconds.toFixed(2)), el('td', STATUS_TEXT[f.status] || f.status, 'status-' + f.status), el('td', String(f.points)), el('td', String(f.seconds_spent)));
      table.append(tr);
    }
    card.append(table); box.append(card);
  }
  const row = $('continueRow'); row.replaceChildren();
  if (resume) { const a = el('a', 'Continue: next unfinished frame (' + resume.set.label + ', frame ' + resume.frame.frame_index + ')', 'big'); a.href = frameLink(resume.set.id, resume.frame.frame_id); a.className = 'big'; row.append(a); }
  else row.append(el('span', match.sets.length ? 'Every frame is submitted. Use Finish below to write them to the corpus.' : 'No frames sampled yet. Open "Set up" below to sample some.', 'muted'));
  $('sampleForm').onsubmit = async ev => {
    ev.preventDefault(); notify('Sampling frames (reads the video; may take a minute)...');
    try {
      const r = await send('POST', base + '/sets', { type: 'sample_window', set_id: $('s_id').value, label: $('s_label').value, purpose: $('s_purpose').value,
        start_seconds: Number($('s_start').value), end_seconds: Number($('s_end').value), step_seconds: Number($('s_step').value) });
      notify('Sampled ' + r.frames + ' frames.', 'ok'); await showPicker();
    } catch (e) { notify(friendly(e), 'error'); }
  };
  $('applyReview').onclick = reviewApply;
  for (const side of ['a', 'b']) {   // show what is recorded now
    const d = match['in_goal_depth_' + side + '_m'];
    $('d_' + side + '_u').checked = !d.known; $('d_' + side + '_v').value = d.known ? d.value : ''; $('d_' + side + '_s').value = d.known ? d.source : '';
  }
  $('depthForm').onsubmit = async ev => {
    ev.preventDefault();
    const body = {};
    for (const side of ['a', 'b']) body['in_goal_depth_' + side + '_m'] = $('d_' + side + '_u').checked ? 'unknown' : { value: Number($('d_' + side + '_v').value), source: $('d_' + side + '_s').value };
    try { await send('PATCH', base, body); $('depthResult').textContent = 'Saved. Reload any open frame page to see the new diagram.'; $('depthResult').className = 'ok'; }
    catch (e) { $('depthResult').textContent = 'Not saved: ' + e.message + '. A known depth needs a positive number and a source.'; $('depthResult').className = 'error'; }
  };
}

function applyLines(box, lines) { box.replaceChildren(...lines.map(t => el('p', t))); }
async function reviewApply() {
  const dialog = $('applyDialog'), body = $('applyBody'), go = $('applyGo');
  go.disabled = true; applyLines(body, ['Checking what would be written...']); dialog.showModal();
  $('applyCancel').onclick = () => dialog.close();
  try {
    const r = await send('POST', base + '/apply', { dry_run: true });
    const lines = ['Frames to write: ' + r.frames + (r.unusable_frames ? ' (' + r.unusable_frames + ' of them marked "pitch not usable")' : '') + '.',
      'Points to write: ' + r.points + '.',
      r.skipped_unsubmitted + ' started frame(s) are not submitted yet and will be left out.',
      r.backup_would_be_made ? 'A backup of the current corpus file is made first.' : 'There is no corpus file yet, so no backup is needed.',
      'Corpus file: ' + r.corpus];
    if (!r.frames) lines.push('Nothing to apply yet. Submit some frames first.');
    applyLines(body, lines); go.disabled = !r.frames;
    go.onclick = async () => {
      go.disabled = true;
      try {
        const done = await send('POST', base + '/apply', { confirm: true });
        dialog.close(); $('applyResult').className = 'ok';
        $('applyResult').textContent = 'Applied: ' + done.applied_frames + ' frame(s) written, ' + done.anchors + ' in the corpus now' + (done.backup ? '; backup made.' : '.');
        await showPicker();
      } catch (e) { applyLines(body, ['Apply refused. Nothing was written.', friendly(e)].concat(refusalDetails(e))); }
    };
  } catch (e) { applyLines(body, ['Apply cannot go ahead. Nothing was written.', friendly(e)].concat(refusalDetails(e))); }
}
function refusalDetails(e) {
  const d = e.details; if (!d) return [];
  return Array.isArray(d) ? d : Object.keys(d).map(k => k + ': ' + [].concat(d[k]).join('; '));
}

// ---------------------------------------------------------------- calibration
async function showWorkspace() {
  noticeId = 'notice';
  const frameUrl = base + '/sets/' + encodeURIComponent(setId) + '/frames/' + encodeURIComponent(frameId);
  let view = await api(frameUrl);
  const catalogInfo = await api(base + '/catalog'), catalog = catalogInfo.points, byName = {};
  for (const c of catalog) byName[c.name] = c;
  const depthNow = { a: catalogInfo.in_goal_depth.a.known ? catalogInfo.in_goal_depth.a.value : null, b: catalogInfo.in_goal_depth.b.known ? catalogInfo.in_goal_depth.b.value : null };
  let detail = await api(base + '/sets/' + encodeURIComponent(setId));
  document.body.classList.add('ws'); $('workspace').hidden = false;
  const size = { width: view.frame.width, height: view.frame.height };
  const state = LabelCore.newState(view.draft.points);
  const minPoints = view.min_points;
  let revision = view.draft.revision, zoom = 'fit', selected = null, hover = null, armed = null, pending = null, loupeAt = null;
  let dirty = false, pendingSeconds = 0, lastTouch = Date.now(), saving = Promise.resolve(), spaceDown = false, keyBuf = null, keyTimer = null;
  let modalOpen = false, leaving = false, shown = view.draft.seconds_spent, lastSaved = view.draft.revision > 0 ? new Date(view.draft.saved_at) : null;
  let pitchUsable = view.draft.pitch_usable, reason = view.draft.unusable_reason || '';
  const image = new Image(), canvas = $('image'), marks = $('marks'), viewport = $('viewport'), ctx2 = canvas.getContext('2d'), mctx = marks.getContext('2d');
  const loupe = $('loupe'), lctx = loupe.getContext('2d'), LZ = 4;
  const nameOf = LabelCore.plainName;

  const locked = () => view.draft.submitted;
  const order = () => detail.frames, here = () => order().findIndex(f => f.frame_id === frameId);
  const neighbour = d => order()[here() + d] || null;
  const submittedCount = () => order().filter(f => f.status === 'submitted' || f.status === 'not_usable').length;
  const unfinished = () => LabelCore.nextUnfinished(order(), frameId);
  const pointByName = n => state.points.find(p => p.name === n);
  const posKnown = n => !byName[n] || byName[n].position_known !== false;   // dead-ball corners with no measured depth: saved, but not in the check
  const countingNow = () => state.points.filter(p => posKnown(p.name)).length;

  // ---- zoom and drawing
  function scale() { return zoom === 'fit' ? Math.min(1, ($('vwrap').clientWidth - 6) / size.width, ($('vwrap').clientHeight - 6) / size.height) : zoom; }   // from the fixed wrapper, never from a viewport that may be showing scrollbars
  function applyZoom(next, anchor) {
    const before = scale(), rect = viewport.getBoundingClientRect();
    zoom = next === 'fit' ? 'fit' : Math.min(8, Math.max(0.1, next));
    const after = scale(), w = Math.round(size.width * after) + 'px', h = Math.round(size.height * after) + 'px';
    for (const c of [canvas, marks]) { c.style.width = w; c.style.height = h; }
    $('zoomLabel').textContent = zoom === 'fit' ? 'fit (' + Math.round(after * 100) + '%)' : Math.round(after * 100) + '%';
    if (anchor) { viewport.scrollLeft = (anchor.x + viewport.scrollLeft - rect.left) * after / before - (anchor.x - rect.left); viewport.scrollTop = (anchor.y + viewport.scrollTop - rect.top) * after / before - (anchor.y - rect.top); }
    drawMarks();
  }
  function drawBase() { if (!image.naturalWidth) return; canvas.width = size.width; canvas.height = size.height; marks.width = size.width; marks.height = size.height; ctx2.drawImage(image, 0, 0); }
  // Marker: small centre dot with a gap, thin arms (dark halo for contrast). State is also shown by shape/text, not colour alone.
  function marker(c, p, k, o) {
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
        c.lineWidth = w; c.strokeStyle = col; c.setLineDash(o.dashed ? [4 * k, 3 * k] : []); c.beginPath(); c.arc(x, y, (g + arm + 3 * k), 0, 6.2832); c.stroke();
      }
      c.setLineDash([]);
    }
    if (o.label) {
      c.font = 'bold ' + Math.round(14 * k) + 'px system-ui,sans-serif'; c.textBaseline = 'alphabetic';
      const w = c.measureText(o.label).width, off = (g + arm) * 0.8;
      let tx = x + off, ty = Math.max(16 * k, y - off);   // keep the label inside the image: flip to the left near the right edge
      if (tx + w + 2 * k > c.canvas.width) tx = Math.max(2 * k, x - off - w);
      c.fillStyle = 'rgba(0,0,0,.78)'; c.fillRect(tx - 2 * k, ty - 14 * k, w + 4 * k, 18 * k);
      c.fillStyle = o.colour === '#46e07a' ? '#c9ffd8' : o.colour; c.fillText(o.label, tx, ty);
    }
  }
  function drawMarks() {
    mctx.clearRect(0, 0, size.width, size.height);
    const worst = view.check.status === 'checked' ? view.check.worst : null, k = 1 / scale();
    state.points.forEach((p, i) => {
      const isWorst = p.name === worst, isSel = p.name === selected, show = isSel || p.name === hover;
      const colour = isWorst ? '#ff5a6a' : isSel ? '#33d6ff' : p.obstructed ? '#ffa43a' : '#46e07a';
      let label = String(i + 1) + (p.obstructed ? ' hidden' : '') + (isWorst ? ' check this one' : '');
      if (!posKnown(p.name)) label += ' ?pos';
      if (show) label += ' ' + nameOf(p.name) + (posKnown(p.name) ? '' : ' (position unknown)');
      marker(mctx, p.pixel, k, { colour, ring: isSel || p.obstructed, dashed: p.obstructed && !isSel, label });
    });
    if (pending) marker(mctx, pending.pixel, k, { colour: '#ffe14d', ring: true, dashed: true, label: '? ' + (pending.obstructed ? 'hidden, ' : '') + 'pick a name' });
    drawLoupe();
  }
  function drawLoupe() {
    const L = loupe.width;
    lctx.imageSmoothingEnabled = false; lctx.fillStyle = '#000'; lctx.fillRect(0, 0, L, L);
    const at = loupeAt; if (!at || !image.naturalWidth) { lctx.fillStyle = '#c2d0de'; lctx.font = '13px system-ui'; lctx.fillText('Move over the image', 22, L / 2); return; }
    const r = LabelCore.loupeRect(at, L, LZ);
    lctx.drawImage(image, r.sx, r.sy, r.side, r.side, 0, 0, L, L);
    const worst = view.check.status === 'checked' ? view.check.worst : null;
    const toL = p => ({ x: (p.x - r.sx) * LZ, y: (p.y - r.sy) * LZ });
    const dot = (p, colour) => { const q = toL(p); if (q.x < -10 || q.y < -10 || q.x > L + 10 || q.y > L + 10) return; lctx.lineWidth = 3; lctx.strokeStyle = 'rgba(0,0,0,.85)'; lctx.beginPath(); lctx.arc(q.x, q.y, 7, 0, 6.2832); lctx.stroke(); lctx.lineWidth = 1.5; lctx.strokeStyle = colour; lctx.stroke(); };
    for (const p of state.points) dot(p.pixel, p.name === worst ? '#ff5a6a' : p.name === selected ? '#33d6ff' : p.obstructed ? '#ffa43a' : '#46e07a');
    if (pending) dot(pending.pixel, '#ffe14d');
    const c = L / 2, gap = 5, arm = 16;   // centre cross with a gap, so the pixel itself stays visible
    for (const [w, col] of [[3, 'rgba(0,0,0,.9)'], [1, '#ffffff']]) {
      lctx.lineWidth = w; lctx.strokeStyle = col; lctx.beginPath();
      lctx.moveTo(c - gap - arm, c); lctx.lineTo(c - gap, c); lctx.moveTo(c + gap, c); lctx.lineTo(c + gap + arm, c);
      lctx.moveTo(c, c - gap - arm); lctx.lineTo(c, c - gap); lctx.moveTo(c, c + gap); lctx.lineTo(c, c + gap + arm); lctx.stroke();
    }
  }

  // ---- pitch diagram: true-scale top-down field (A left, B right unless flipped). Fixed for every frame; placed points are filled.
  let flip = localStorage.getItem('flip:' + matchId) === '1';
  const SHAPE_ATTR = { fill: 'none', stroke: '#d6f5e2', 'stroke-width': 1.6, 'vector-effect': 'non-scaling-stroke' };
  const LEGEND = 'Dot: crossing. Diamond: goal post. Square: dead-ball corner.';
  function buildDiagram() {
    const svg = $('diagram'); svg.replaceChildren();
    const lay = LabelCore.pitchLayout(depthNow, flip), v = lay.view, P = lay.map;
    svg.setAttribute('viewBox', v.x + ' ' + v.y + ' ' + v.w + ' ' + v.h);
    const text = (x, y, str, size, extra) => svg.append(svgEl('text', Object.assign({ x, y, fill: '#c2d0de', 'font-size': size, 'text-anchor': 'middle' }, extra || {}), str));
    for (const s of lay.strips) {
      svg.append(svgEl('rect', { x: s.x, y: s.y, width: s.w, height: s.h, fill: s.known ? '#0e2a1e' : '#1b2630', stroke: 'none' }));
      const cx = s.x + s.w / 2, cy = s.y + s.h / 2;
      text(cx, cy, s.label, 3.1, { transform: 'rotate(-90 ' + cx + ' ' + cy + ')', fill: s.known ? '#9fd9b6' : '#e8c27a' });
    }
    const box = lay.pitchBox;
    svg.append(svgEl('rect', { x: box.x, y: box.y, width: box.w, height: box.h, fill: '#12301f' }));
    for (const l of lay.lines) svg.append(svgEl('line', Object.assign({ x1: l.x1, y1: l.y1, x2: l.x2, y2: l.y2, stroke: l.schematic ? '#c9a45a' : '#b8d6c8', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke' },
      l.dashed || l.schematic ? { 'stroke-dasharray': l.schematic ? '2 3' : '4 3' } : {})));
    // labels: sides, ends, and the numbers the keyboard picks use (1-9 along the pitch, 1-6 across)
    const topY = v.y + 2.8, botY = v.y + v.h - 1.8, mid = P(50, 0).x;   // label rows stay at the screen top/bottom when flipped
    text(mid, topY, lay.flip ? 'Touchline B' : 'Touchline A', 3.8); text(mid, botY, lay.flip ? 'Touchline A' : 'Touchline B', 3.8);
    for (const [name, gx] of [['Goal line A', 0], ['Goal line B', 100]]) {   // ends, written above the touchline at their own end
      const q = { x: P(gx, 0).x, y: topY }, anchor = (gx === 0) !== lay.flip ? 'start' : 'end';
      text(q.x, q.y, name, 3.8, { 'text-anchor': anchor });
    }
    LabelCore.DIAGRAM_X.forEach((n, i) => { const q = P([0, 5, 22, 40, 50, 60, 78, 95, 100][i], -2.4); text(q.x, q.y, String(i + 1), 3, { fill: '#9fb2c6' }); });
    [0, 5, 15, 55, 65, 70].forEach((y, i) => { const q = P(-lay.strips[0].w - 3.2, y); text(q.x, q.y + 0.9, String(i + 1), 3, { fill: '#9fb2c6' }); });
    for (const cell of lay.cells) {
      const g = svgEl('g', { class: 'cell', tabindex: '0', role: 'button', 'data-name': cell.name, 'aria-label': nameOf(cell.name) + (cell.schematic ? ' (position not measured)' : '') });
      g.append(svgEl('title', {}, nameOf(cell.name) + (cell.schematic ? ' - position unknown (in-goal depth not measured)' : '')));
      g.append(svgEl('circle', { cx: cell.x, cy: cell.y, r: 2.7, fill: 'transparent' }));
      const at = cell.x, bt = cell.y;
      const shape = cell.kind === 'goal_post' ? svgEl('polygon', Object.assign({ points: [[at - 2.8, bt], [at, bt - 2.8], [at + 2.8, bt], [at, bt + 2.8]].map(p => p.join(',')).join(' ') }, SHAPE_ATTR))
        : cell.kind === 'dead_ball' ? svgEl('rect', Object.assign({ x: at - 2.1, y: bt - 2.1, width: 4.2, height: 4.2 }, SHAPE_ATTR))
        : svgEl('circle', Object.assign({ cx: at, cy: bt, r: 2.1 }, SHAPE_ATTR));
      shape.setAttribute('class', 'dot'); g.append(shape);
      g.addEventListener('click', () => pick(cell.name));
      g.addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); ev.stopPropagation(); pick(cell.name); } });
      const tip = () => { $('diagramTip').textContent = nameOf(cell.name) + (pointByName(cell.name) ? ' (placed)' : '') + (cell.schematic ? ' - position unknown' : ''); };
      g.addEventListener('pointerenter', tip); g.addEventListener('focus', tip);
      g.addEventListener('pointerleave', () => { $('diagramTip').textContent = LEGEND; });
      svg.append(g);
    }
    $('diagramTip').textContent = LEGEND;
    $('flipBtn').setAttribute('aria-pressed', String(flip));
    updateDiagram();
  }
  function updateDiagram() {
    for (const g of $('diagram').querySelectorAll('g.cell')) {
      const n = g.getAttribute('data-name'), p = pointByName(n), dot = g.querySelector('.dot');
      dot.setAttribute('fill', p ? (p.name === selected ? '#33d6ff' : p.obstructed ? '#ffa43a' : '#46e07a') : 'none');
      dot.setAttribute('stroke', p ? '#06210f' : n === armed ? '#ffe14d' : '#d6f5e2');
      dot.setAttribute('stroke-width', n === armed ? 3 : p ? 1.4 : 1.6);
      if (p && !posKnown(n)) dot.setAttribute('stroke-dasharray', '2 1.5'); else dot.removeAttribute('stroke-dasharray');
      g.setAttribute('aria-pressed', p ? 'true' : 'false');
    }
    const kb = typeof keyBuf === 'string' ? (keyBuf === 'g' ? 'Goal post: now 1-4 (1 = A, 2 = B at goal line A; 3 = C, 4 = D at goal line B).' : 'Dead-ball corner: now 1 = end A / touchline A, 2 = end A / touchline B, 3 = end B / touchline A, 4 = end B / touchline B.')
      : keyBuf ? 'Line ' + keyBuf + ' along the pitch. Now a digit 1-6 for the line across.' : '';
    $('pickHint').textContent = locked() ? '' : kb
      || (pending ? 'Pick its name: click the diagram, use keys, or filter. Esc cancels.'
      : armed ? 'Next click on the image places: ' + nameOf(armed) + ' (Esc cancels)' : 'Click the image first, then pick the name here.');
  }
  function renderMatches() {
    const q = $('search').value.trim(), list = $('matchList');
    if (!q || locked()) { list.hidden = true; list.replaceChildren(); return; }
    const names = LabelCore.filterCrossings(state, q, 6, catalog);
    list.replaceChildren(...names.map(n => { const b = el('button', nameOf(n)); b.type = 'button'; b.title = n; b.onclick = () => { pick(n); $('search').value = ''; renderMatches(); }; return b; }));
    if (!names.length) list.replaceChildren(el('div', 'No unplaced crossing matches that.', 'muted'));
    list.hidden = false;
  }

  // ---- placing: click the image first (pending marker, page only), then pick the name
  function pick(name) {
    if (locked()) { notify('This frame is locked, so nothing can be added.', 'warn'); return; }
    if (pointByName(name)) { selected = name; armed = null; loupeAt = pointByName(name).pixel; notify(nameOf(name) + ' is already placed. It is selected: Delete removes it, arrow keys move it.', 'warn'); renderAll(); return; }
    if (pending) {
      const r = LabelCore.addPoint(state, catalog, name, pending.pixel, size, pending.obstructed);
      if (!r.ok) { notify(r.error, 'warn'); return; }
      pending = null; selected = name; notify(nameOf(name) + ' placed. Click the next crossing.', 'ok'); changed(); return;
    }
    armed = armed === name ? null : name; notify(armed ? 'Now click that crossing on the image.' : '', 'muted'); renderAll();
  }
  function cancelPending() { if (pending || armed || keyBuf) { pending = null; armed = null; resetKey(); notify('Cancelled. Nothing was saved.', 'muted'); renderAll(); } }
  function resetKey() { keyBuf = null; clearTimeout(keyTimer); }
  function doNudge(a) {
    if (locked()) return;
    if (pending) { pending.pixel = LabelCore.nudge(pending.pixel, a.dx, a.dy, a.shift, size); loupeAt = pending.pixel; drawMarks(); return; }
    const p = selected && pointByName(selected); if (!p) return;
    const px = LabelCore.nudge(p.pixel, a.dx, a.dy, a.shift, size);
    if (LabelCore.movePoint(state, p.name, px, size)) { loupeAt = px; changed(); }
  }
  function toggleHidden() {
    if (locked()) return;
    if (pending) { pending.obstructed = !pending.obstructed; renderAll(); return; }
    if (selected && LabelCore.toggleObstructed(state, selected)) changed();
  }

  // ---- renderers
  function renderPoints() {
    const errors = LabelCore.errorsByName(view.check), checked = view.check.status === 'checked', worst = checked ? view.check.worst : null;
    const head = $('pointsHead'), body = $('points'); head.replaceChildren(); body.replaceChildren(); $('count').textContent = String(state.points.length);
    const hr = el('tr'); for (const h of ['#', 'Name'].concat(checked ? ['Off by (m)'] : [], ['Hidden', ''])) hr.append(el('th', h)); head.append(hr);
    if (!state.points.length) { const tr = el('tr'), td = el('td', 'No points yet.', 'muted'); td.colSpan = 4; tr.append(td); body.append(tr); }
    state.points.forEach((p, i) => {
      const tr = el('tr', undefined, (p.name === worst ? 'worst ' : '') + (p.name === selected ? 'selected' : ''));
      const name = el('td', nameOf(p.name), 'name'); name.title = p.name; name.onclick = () => { selected = p.name; armed = null; loupeAt = p.pixel; renderAll(); };
      if (p.name === worst) name.append(el('div', 'check this one', 'error'));
      if (!posKnown(p.name)) name.append(el('div', 'position unknown: saved, not used in the check', 'warn'));
      tr.append(el('td', String(i + 1)), name);
      if (checked) { const e = errors[p.name], v = e && (e.loo_error_m !== null ? e.loo_error_m : e.fit_residual_m); tr.append(el('td', v === null || v === undefined ? '-' : v.toFixed(2))); }
      const hid = el('button', p.obstructed ? 'hidden' : 'H'); hid.type = 'button'; hid.disabled = locked(); hid.setAttribute('aria-pressed', String(p.obstructed)); hid.title = 'Hidden by a player (H)';
      hid.onclick = () => { LabelCore.toggleObstructed(state, p.name); changed(); };
      const del = el('button', 'x'); del.type = 'button'; del.disabled = locked(); del.title = 'Delete this point'; del.setAttribute('aria-label', 'Delete point ' + (i + 1));
      del.onclick = () => { LabelCore.deletePoint(state, p.name); if (selected === p.name) selected = null; changed(); };
      const c1 = el('td'), c2 = el('td'); c1.append(hid); c2.append(del); tr.append(c1, c2); body.append(tr);
    });
    const sel = body.querySelector('tr.selected'); if (sel) {   // scroll only the points panel (scrollIntoView would also move the page)
      const box = $('pointsScroll'), head = box.querySelector('thead') ? box.querySelector('thead').offsetHeight : 0;
      if (sel.offsetTop - head < box.scrollTop) box.scrollTop = Math.max(0, sel.offsetTop - head);
      else if (sel.offsetTop + sel.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = sel.offsetTop + sel.offsetHeight - box.clientHeight;
    }
  }
  function renderCheck() {
    const c = view.check;
    $('checkMessage').textContent = (pending ? 'A marker is waiting for its name (not saved). ' : '') + (c.summary || c.message);
    $('checkMessage').className = c.status === 'checked' ? 'warn' : '';
    $('checkCaveat').textContent = c.caveat || '';
    $('checkMath').hidden = !c.explain; $('checkExplain').textContent = c.explain || '';
  }
  function renderBar() {
    const idx = here();
    $('sbFrame').textContent = 'Frame ' + (idx + 1) + ' of ' + order().length + ' (' + view.frame.time_seconds.toFixed(1) + ' s)';
    $('sbSubmitted').textContent = submittedCount() + ' submitted';
    const counting = countingNow(), extra = state.points.length - counting;
    $('sbPoints').textContent = state.points.length + ' point' + (state.points.length === 1 ? '' : 's') + (extra || minPoints ? ' (' + (extra ? counting + ' count' : '') + (extra && minPoints ? ', ' : '') + (minPoints ? 'min ' + minPoints : '') + ')' : '');
    $('sbPoints').title = extra ? counting + ' points count towards the check (' + extra + ' with unknown position are left out); the minimum is ' + minPoints : 'the minimum is ' + minPoints;
    $('sbSaved').textContent = locked() ? 'Locked' : dirty ? 'Saving...' : lastSaved ? 'Saved ' + clockTime(lastSaved) : 'Not saved yet';
    $('sbTimer').textContent = LabelCore.clock(shown) + ' on this frame';
    $('blindBadge').textContent = view.blind ? '■ BLIND' + (view.blind_forced ? ' (required)' : '') : '○ Not blind';
    $('blindBadge').className = 'badge' + (view.blind ? ' blind' : '');
    const nu = unfinished(); $('nextUnfinished').hidden = !nu; if (nu) $('nextUnfinished').href = frameLink(setId, nu.frame_id);
    $('backLink').href = '/calibrate?match=' + encodeURIComponent(matchId);
  }
  const BLIND_TEXT = 'Blind: no lines, no hints, no model output. After you submit you see how far each point is off, and you cannot change it. This keeps the test honest.';
  function renderStatic() {
    $('who').textContent = view.match.id + ' - ' + view.match.role + ' (locked) - ' + view.match.ground;
    $('blindText').textContent = BLIND_TEXT;
    $('blindNote').hidden = !view.blind || locked() || localStorage.getItem('blindNoteHidden') === '1';
    $('blindHelp').textContent = view.blind ? BLIND_TEXT + ' This frame is blind' + (view.blind_forced ? ' because it belongs to a held-out test match or a grading set.' : '.') : 'This frame is not blind: per-point errors show live. No grid or suggestions are drawn.';
    document.title = 'Frame ' + view.frame.frame_index + ' - pitch calibration';
  }
  function renderBanner() {
    $('blindNote').hidden = !view.blind || locked() || localStorage.getItem('blindNoteHidden') === '1';
    const b = $('banner'); b.replaceChildren(); b.hidden = !locked(); if (!locked()) return;
    b.className = view.blind_forced ? 'locked' : '';
    const t = view.draft.submitted_at ? clockTime(new Date(view.draft.submitted_at)) : '';
    b.append(el('strong', 'Submitted' + (t ? ' at ' + t : '') + '. '), document.createTextNode(view.blind_forced ? 'Locked: blind frames cannot be edited or reopened. ' : 'You can still reopen it with the Reopen button. '));
    const nu = unfinished(), a = el('a', nu ? 'Next unfinished frame →' : 'Back to the frame list'); a.href = nu ? frameLink(setId, nu.frame_id) : '/calibrate?match=' + encodeURIComponent(matchId); b.append(a);
  }
  function renderControls() {
    $('unusable').checked = pitchUsable === false; $('unusable').disabled = locked(); $('reason').value = reason; $('reason').disabled = locked(); $('reason').hidden = pitchUsable !== false;
    const target = pending ? pending.obstructed : selected && pointByName(selected) ? pointByName(selected).obstructed : false;
    $('hiddenBox').checked = !!target; $('hiddenBox').disabled = locked() || !(pending || selected);
    $('submit').disabled = locked(); $('undo').disabled = locked();
    $('prevBtn').disabled = !neighbour(-1); $('nextBtn').disabled = !neighbour(1);
    $('reopen').hidden = !(locked() && !view.blind_forced);
    $('stack').style.cursor = locked() ? 'not-allowed' : 'crosshair';
  }
  let fitBox = '';
  function renderAll() {
    renderPoints(); renderCheck(); renderControls(); renderBar(); renderBanner(); updateDiagram(); renderMatches();
    const box = $('vwrap').clientWidth + 'x' + $('vwrap').clientHeight;   // banner/check text can change the image area: re-fit
    if (zoom === 'fit' && box !== fitBox) { fitBox = box; applyZoom('fit'); } else drawMarks();
  }

  // ---- saving (the pending marker is never part of a save)
  function save() {
    saving = saving.then(async () => {
      if (locked() || (!dirty && pendingSeconds < 1)) return;
      const delta = pendingSeconds; pendingSeconds = 0; const wasDirty = dirty; dirty = false;
      try {
        view = await send('PUT', frameUrl + '/draft', { points: state.points, pitch_usable: pitchUsable, unusable_reason: reason, seconds_delta: delta, base_revision: revision, image_sha256: view.frame.image_sha256 });
        revision = view.draft.revision; lastSaved = new Date();
        renderCheck(); renderPoints(); renderControls(); renderBar(); drawMarks();
      } catch (e) {
        pendingSeconds += delta; dirty = dirty || wasDirty;
        notify('Not saved. ' + friendly(e), 'error', e.status === 409); renderBar();
      }
    });
    return saving;
  }
  function changed() { dirty = true; lastTouch = Date.now(); renderAll(); save(); }
  function flushOnLeave() {   // keepalive save while the page unloads (unload cannot await anything)
    if (locked() || !(dirty || pendingSeconds >= 1)) return;
    fetch(frameUrl + '/draft', { method: 'PUT', keepalive: true, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ points: state.points, pitch_usable: pitchUsable, unusable_reason: reason, seconds_delta: pendingSeconds, base_revision: revision, image_sha256: view.frame.image_sha256 }) }).catch(() => {});
    dirty = false; pendingSeconds = 0;
  }
  async function go(href) {
    if (pending && !confirm('You have a marker that has no name yet. If you leave, it is lost. Leave anyway?')) return;
    leaving = true; await save(); location.href = href;
  }

  // ---- pointer
  const nearest = (ev, maxPx) => {
    const rect = canvas.getBoundingClientRect(); let best = null, bestD = maxPx;
    for (const p of state.points) { const d = Math.hypot(rect.left + p.pixel.x * rect.width / size.width - ev.clientX, rect.top + p.pixel.y * rect.height / size.height - ev.clientY); if (d <= bestD) { bestD = d; best = p; } }
    return best;
  };
  canvas.addEventListener('pointerdown', ev => { canvas._down = { x: ev.clientX, y: ev.clientY, sl: viewport.scrollLeft, st: viewport.scrollTop, pan: ev.button === 1 || spaceDown }; });
  window.addEventListener('pointermove', ev => {
    const d = canvas._down;
    if (d && d.pan) { viewport.scrollLeft = d.sl - (ev.clientX - d.x); viewport.scrollTop = d.st - (ev.clientY - d.y); return; }
    const px = LabelCore.toNative(ev.clientX, ev.clientY, canvas.getBoundingClientRect(), size.width, size.height);
    if (px) { loupeAt = px; const h = nearest(ev, 12); hover = h ? h.name : null; drawMarks(); }
    else if (hover) { hover = null; drawMarks(); }
  });
  window.addEventListener('pointerup', ev => {
    const d = canvas._down; canvas._down = null; lastTouch = Date.now();
    if (!d || d.pan || ev.button !== 0) return;
    if (Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 4) return; // a drag, not a click
    if (locked()) { notify('This frame is locked, so nothing can be added.', 'warn'); return; }
    const pixel = LabelCore.toNative(ev.clientX, ev.clientY, canvas.getBoundingClientRect(), size.width, size.height);   // the exact pointer position
    if (!pixel) return;
    loupeAt = pixel;
    if (armed) {   // a name was picked first: this click uses it, then the choice is cleared
      const name = armed, r = LabelCore.addPoint(state, catalog, name, pixel, size, false);
      armed = null;
      if (!r.ok) { notify(r.error, 'warn'); renderAll(); return; }
      selected = name; notify(nameOf(name) + ' placed.', 'ok'); changed(); return;
    }
    const near = nearest(ev, 9);
    if (near && !pending) { selected = near.name; notify('Selected ' + nameOf(near.name) + '. Arrow keys move it, Delete removes it.', 'muted'); renderAll(); return; }
    pending = { pixel, obstructed: pending ? pending.obstructed : false }; selected = null; resetKey();
    notify('Marker placed (not saved yet). Now pick its name on the pitch diagram.', 'muted'); renderAll();
  });

  // ---- keyboard
  window.addEventListener('keydown', ev => {
    if (modalOpen) return;
    const act = LabelCore.shortcut({ key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, metaKey: ev.metaKey, altKey: ev.altKey, shiftKey: ev.shiftKey,
      targetTag: ev.target && ev.target.tagName, targetType: ev.target && ev.target.type, isContentEditable: ev.target && ev.target.isContentEditable });
    if (LabelCore.pageScrollKey({ key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, metaKey: ev.metaKey, altKey: ev.altKey, targetTag: ev.target && ev.target.tagName,
      targetType: ev.target && ev.target.type, isContentEditable: ev.target && ev.target.isContentEditable, inScroller: !!(ev.target && ev.target.closest && ev.target.closest('#side,#checkBox,dialog')) })) ev.preventDefault();
    if (!act) return;
    lastTouch = Date.now();
    if (act.action === 'pan') { spaceDown = true; ev.preventDefault(); return; }
    if (ev.repeat && act.action !== 'nudge') { ev.preventDefault(); return; }
    ev.preventDefault();
    switch (act.action) {
      case 'undo': if (!locked() && LabelCore.undo(state)) { if (selected && !pointByName(selected)) selected = null; changed(); } break;
      case 'cancel': cancelPending(); break;
      case 'delete': if (!locked() && selected && LabelCore.deletePoint(state, selected)) { selected = null; changed(); } break;
      case 'nudge': doNudge(act); break;
      case 'hidden': toggleHidden(); break;
      case 'unusable': if (!locked()) { $('unusable').checked = !$('unusable').checked; $('unusable').onchange(); } break;
      case 'zoomIn': applyZoom(scale() * 1.25); break;
      case 'zoomOut': applyZoom(scale() * 0.8); break;
      case 'next': if (neighbour(1)) go(frameLink(setId, neighbour(1).frame_id)); break;
      case 'prev': if (neighbour(-1)) go(frameLink(setId, neighbour(-1).frame_id)); break;
      case 'submit': openSubmit(); break;
      case 'help': $('helpDialog').showModal(); break;
      case 'digit': digit(act.digit); break;
    }
  });
  function digit(d) {
    if (!pending && keyBuf === null) { if (d === '0') applyZoom('fit'); else if (d === '1') applyZoom(1); return; }
    if (d === '0') { applyZoom('fit'); return; }
    const r = LabelCore.keyPick(keyBuf, d);
    clearTimeout(keyTimer);
    if (r.state === 'wait') { keyBuf = r.letter || r.col; keyTimer = setTimeout(() => { resetKey(); updateDiagram(); }, 2500); updateDiagram(); }
    else if (r.state === 'pick') { keyBuf = null; pick(r.name); }
    else { keyBuf = null; notify('Keys: a digit 1-9 then 1-6 for a crossing, G then 1-4 for a goal post, D then 1-4 for a dead-ball corner.', 'warn'); updateDiagram(); }
  }
  window.addEventListener('keyup', ev => {
    if (ev.code !== 'Space') return;
    if (LabelCore.typingTarget(ev.target && ev.target.tagName, ev.target && ev.target.type, ev.target && ev.target.isContentEditable)) return;
    spaceDown = false; ev.preventDefault();   // a focused button must not be clicked by the pan key
  });
  $('search').addEventListener('input', renderMatches);
  $('search').addEventListener('keydown', ev => {
    if (ev.key === 'Enter') { const names = LabelCore.filterCrossings(state, $('search').value, 1, catalog); if (names.length) { pick(names[0]); $('search').value = ''; renderMatches(); $('search').blur(); } }
    else if (ev.key === 'Escape') { $('search').value = ''; renderMatches(); $('search').blur(); }
  });

  for (const id of ['loupe', 'overlays', 'zoomBar']) $(id).addEventListener('wheel', ev => ev.preventDefault(), { passive: false });   // nothing here may scroll the page
  viewport.addEventListener('wheel', ev => { if (!ev.ctrlKey) return; ev.preventDefault(); applyZoom(scale() * (ev.deltaY < 0 ? 1.25 : 0.8), { x: ev.clientX, y: ev.clientY }); }, { passive: false });
  window.addEventListener('resize', () => { if (zoom === 'fit') applyZoom('fit'); });
  $('zoomIn').onclick = () => applyZoom(scale() * 1.25); $('zoomOut').onclick = () => applyZoom(scale() * 0.8);
  $('zoomFit').onclick = () => applyZoom('fit'); $('zoom100').onclick = () => applyZoom(1);
  $('undo').onclick = () => { if (LabelCore.undo(state)) { if (selected && !pointByName(selected)) selected = null; changed(); } };
  $('hiddenBox').onchange = toggleHidden;
  $('unusable').onchange = () => { pitchUsable = $('unusable').checked ? false : null; changed(); };
  $('reason').onchange = () => { reason = $('reason').value; changed(); };
  $('prevBtn').onclick = () => { if (neighbour(-1)) go(frameLink(setId, neighbour(-1).frame_id)); };
  $('nextBtn').onclick = () => { if (neighbour(1)) go(frameLink(setId, neighbour(1).frame_id)); };
  for (const id of ['backLink', 'nextUnfinished']) $(id).addEventListener('click', ev => { ev.preventDefault(); go($(id).href); });
  $('banner').addEventListener('click', ev => { const a = ev.target.closest && ev.target.closest('a'); if (a) { ev.preventDefault(); go(a.href); } });
  $('flipBtn').onclick = () => { flip = !flip; localStorage.setItem('flip:' + matchId, flip ? '1' : '0'); buildDiagram(); };
  $('helpBtn').onclick = () => $('helpDialog').showModal();
  $('helpClose').onclick = () => $('helpDialog').close();
  $('blindHide').onclick = () => { localStorage.setItem('blindNoteHidden', '1'); $('blindNote').hidden = true; };
  for (const d of document.querySelectorAll('dialog')) { d.addEventListener('close', () => { modalOpen = false; }); d.addEventListener('cancel', () => { modalOpen = false; }); }
  const showModalTracked = dlg => { modalOpen = true; HTMLDialogElement.prototype.showModal.call(dlg); };
  for (const id of ['helpDialog', 'submitDialog']) { const d = $(id); d.showModal = () => showModalTracked(d); }

  // ---- submit (confirm dialog first; blind frames lock for good)
  function openSubmit() {
    if (locked()) return;
    if (pending) { notify('A marker has no name yet. Pick its name on the diagram, or press Esc to cancel it, then submit.', 'warn'); return; }
    const unusable = pitchUsable === false;
    if (!unusable && minPoints && countingNow() < minPoints) { notify('Place at least ' + minPoints + ' points with a known position (you have ' + countingNow() + '; dead-ball corners without a measured depth do not count) or tick "Pitch not usable" before submitting.', 'warn'); return; }
    const lines = [unusable ? 'This frame will be recorded as "pitch not usable", with no points.' : 'You are submitting ' + state.points.length + ' points' + (countingNow() < state.points.length ? ' (' + countingNow() + ' count for the check; the others have an unknown position).' : '.')];
    if (view.blind_forced) lines.push('This locks the frame for good. Blind frames cannot be edited or reopened. After you submit you will see how far each point is off.');
    else if (view.blind) lines.push('This frame is blind because you asked for it. Errors show after you submit.');
    else lines.push('You can reopen it later if you need to.');
    $('submitBody').replaceChildren(...lines.map(t => el('p', t)));
    $('submitDialog').showModal(); $('submitGo').focus({ preventScroll: true });
  }
  $('submit').onclick = openSubmit;
  $('submitCancel').onclick = () => $('submitDialog').close();
  $('submitGo').onclick = async () => {
    $('submitDialog').close(); $('submitGo').disabled = true;
    try {
      await save();
      view = await send('POST', frameUrl + '/submit', { base_revision: revision, seconds_delta: pendingSeconds });
      pendingSeconds = 0; revision = view.draft.revision; lastSaved = new Date(); selected = null; armed = null;
      detail = await api(base + '/sets/' + encodeURIComponent(setId));
      const nu = unfinished();
      notify('Submitted and locked.' + (nu ? ' Press "Next unfinished frame" when you are ready.' : ' That was the last unfinished frame.'), 'ok'); renderAll();
    } catch (e) { notify('Could not submit. ' + friendly(e), 'error', e.status === 409); }
    finally { $('submitGo').disabled = false; }
  };
  $('reopen').onclick = async () => {
    try { view = await send('POST', frameUrl + '/reopen', {}); revision = view.draft.revision; detail = await api(base + '/sets/' + encodeURIComponent(setId)); notify('Reopened. You can edit it again.', 'ok'); renderAll(); }
    catch (e) { notify(friendly(e), 'error'); }
  };

  // Seconds spent: counts only while the tab is visible and the owner touched the page in the last 30 s.
  ['pointermove', 'keydown', 'wheel'].forEach(t => window.addEventListener(t, () => { lastTouch = Date.now(); }, { passive: true }));
  setInterval(() => {
    if (LabelCore.countsAsWorking(document.visibilityState, Date.now(), lastTouch, locked())) { pendingSeconds += 1; shown += 1; }
    renderBar();
    if (pendingSeconds >= 15) save();
  }, 1000);
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') save(); });
  window.addEventListener('beforeunload', ev => { if (pending && !leaving) { ev.preventDefault(); ev.returnValue = ''; } });
  window.addEventListener('pagehide', flushOnLeave);
  window.addEventListener('pageshow', ev => { if (ev.persisted) location.reload(); });

  buildDiagram(); renderStatic(); renderAll(); applyZoom('fit');
  image.onload = () => { drawBase(); applyZoom('fit'); renderAll(); };
  image.onerror = () => notify('The image failed to load. Its file may have changed on disk (see the server window). Reload to try again.', 'error', true);
  image.src = view.frame.image_url;
}

(async () => {
  try {
    if (!matchId) { notify('Open this page from the home page (a match is needed).', 'warn'); return; }
    if (setId && frameId) await showWorkspace(); else await showPicker();
  } catch (e) { notify(friendly(e), 'error'); }
})();
