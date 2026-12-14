// Pure click-state logic for the calibration page (no DOM), so it can be tested with node.
(function (root) {
  'use strict';
  function newState(points) { return { points: (points || []).map(p => ({ name: p.name, pixel: { x: p.pixel.x, y: p.pixel.y }, obstructed: !!p.obstructed })), undo: [] }; }
  function snapshot(state) { return JSON.stringify(state.points); }
  function remember(state) { state.undo.push(snapshot(state)); if (state.undo.length > 200) state.undo.shift(); }
  // Screen click -> native image pixel. rect is the canvas bounding rect; the canvas is drawn at native size and
  // scaled by CSS, so the ratio of native size to on-screen size converts exactly. Null when outside the image.
  function toNative(clientX, clientY, rect, width, height) {
    if (!rect.width || !rect.height) return null;
    const x = (clientX - rect.left) * width / rect.width, y = (clientY - rect.top) * height / rect.height;
    if (!(x >= 0 && x < width && y >= 0 && y < height)) return null;
    return { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 };
  }
  function used(state) { return new Set(state.points.map(p => p.name)); }
  function availableNames(catalog, state, query) {
    const taken = used(state), q = (query || '').trim().toLowerCase();
    return catalog.filter(c => !taken.has(c.name) && (!q || c.name.toLowerCase().includes(q)));
  }
  function addPoint(state, catalog, name, pixel, size, obstructed) {
    if (!catalog.some(c => c.name === name)) return { ok: false, error: 'Choose a crossing on the pitch diagram first.' };
    if (used(state).has(name)) return { ok: false, error: plainName(name) + ' is already placed. Delete that point first if you want to click it again.' };
    if (!pixel || !(pixel.x >= 0 && pixel.x < size.width && pixel.y >= 0 && pixel.y < size.height)) return { ok: false, error: 'That click is outside the image.' };
    remember(state);
    state.points.push({ name, pixel: { x: pixel.x, y: pixel.y }, obstructed: !!obstructed });
    return { ok: true };
  }
  function deletePoint(state, name) {
    const i = state.points.findIndex(p => p.name === name);
    if (i < 0) return false;
    remember(state); state.points.splice(i, 1); return true;
  }
  function toggleObstructed(state, name) {
    const p = state.points.find(p => p.name === name);
    if (!p) return false;
    remember(state); p.obstructed = !p.obstructed; return true;
  }
  function undo(state) {
    if (!state.undo.length) return false;
    state.points = JSON.parse(state.undo.pop()); return true;
  }
  // Server-computed errors keyed by name (only present when the server revealed them).
  function errorsByName(check) {
    const out = {};
    if (check && check.status === 'checked') for (const r of check.points) out[r.name] = r;
    return out;
  }

  // ---- fixed pitch diagram: drawn at true scale from pitch_geometry's numbers, identical for every frame (it never depends
  // on the frame, the draft or the check, so it cannot hint at a likely or missing crossing). A is on the left, B on the right.
  const DIAGRAM_X = ['goal_line_a', 'five_m_a', 'twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b', 'five_m_b', 'goal_line_b'];
  const DIAGRAM_Y = ['touchline_a', 'five_m_touch_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'five_m_touch_b', 'touchline_b'];
  const X_METRES = [0, 5, 22, 40, 50, 60, 78, 95, 100], Y_METRES = [0, 5, 15, 55, 65, 70];   // same as pitch_geometry X_LINES / Y_LINES
  const X_DASHED = [false, true, false, true, false, true, false, true, false];               // 5 m and 10 m lines are dashed
  const Y_DASHED = [false, true, true, true, true, false];
  const PITCH_L = 100, PITCH_W = 70, SCHEMATIC_DEPTH = 10, POST_Y = [32.2, 37.8];            // goal posts 5.6 m apart, centred
  const POSTS = ['goal_post_a', 'goal_post_b', 'goal_post_c', 'goal_post_d'];                 // a,b at goal line A; c,d at goal line B
  const DEAD_BALL = ['dead_ball_line_a_x_touchline_a', 'dead_ball_line_a_x_touchline_b', 'dead_ball_line_b_x_touchline_a', 'dead_ball_line_b_x_touchline_b'];
  const X_LABEL = {
    goal_line_a: 'goal line A', five_m_a: '5 m line at end A', twenty_two_a: '22 m line at end A', ten_m_a: '10 m line on the A side of halfway',
    halfway: 'halfway line', ten_m_b: '10 m line on the B side of halfway', twenty_two_b: '22 m line at end B', five_m_b: '5 m line at end B', goal_line_b: 'goal line B',
    dead_ball_line_a: 'dead-ball line at end A', dead_ball_line_b: 'dead-ball line at end B'
  };
  const Y_LABEL = {
    touchline_a: 'touchline A', five_m_touch_a: '5 m line in from touchline A', fifteen_m_touch_a: '15 m line in from touchline A',
    fifteen_m_touch_b: '15 m line in from touchline B', five_m_touch_b: '5 m line in from touchline B', touchline_b: 'touchline B'
  };
  const POST_LABEL = {
    goal_post_a: 'goal post A base (goal line A, touchline A side)', goal_post_b: 'goal post B base (goal line A, touchline B side)',
    goal_post_c: 'goal post C base (goal line B, touchline A side)', goal_post_d: 'goal post D base (goal line B, touchline B side)'
  };
  function crossingName(col, row) { return DIAGRAM_X[col] + '_x_' + DIAGRAM_Y[row]; }
  // All 62 names the diagram offers: 54 crossings (row by row), 4 goal posts, 4 dead-ball corners. No arguments: nothing can change it.
  function diagramCells() {
    const cells = [];
    for (let row = 0; row < DIAGRAM_Y.length; row++) for (let col = 0; col < DIAGRAM_X.length; col++)
      cells.push({ name: crossingName(col, row), kind: 'crossing', col, row });
    POSTS.forEach((name, i) => cells.push({ name, kind: 'goal_post', col: i, row: 0 }));
    DEAD_BALL.forEach((name, i) => cells.push({ name, kind: 'dead_ball', col: i, row: 0 }));
    return cells;
  }
  function plainName(name) {
    if (POST_LABEL[name]) return POST_LABEL[name];
    const parts = String(name).split('_x_');
    if (parts.length === 2 && X_LABEL[parts[0]] && Y_LABEL[parts[1]]) return X_LABEL[parts[0]] + ' x ' + Y_LABEL[parts[1]];
    return String(name).replace(/_/g, ' ');
  }
  // Geometry for the SVG, in metres. depth = {a, b}: in-goal depth in metres, or null when not measured (then a SCHEMATIC strip
  // is drawn and flagged; the number is a drawing aid only and is never stored). flip rotates the picture 180 degrees (display only:
  // names, order and the set of cells are unchanged). Returns plain data plus map() for placing labels.
  function pitchLayout(depth, flip) {
    const da = depth && depth.a > 0 ? depth.a : SCHEMATIC_DEPTH, db = depth && depth.b > 0 ? depth.b : SCHEMATIC_DEPTH;
    const view = { x: -da - 6, y: -9, w: PITCH_L + da + db + 12, h: PITCH_W + 17 };
    const mx = x => flip ? 2 * view.x + view.w - x : x, my = y => flip ? 2 * view.y + view.h - y : y;
    const known = { a: !!(depth && depth.a > 0), b: !!(depth && depth.b > 0) }, d = { a: da, b: db };
    const lines = [], cells = [];
    const seg = (x1, y1, x2, y2, dashed, schematic) => lines.push({ x1: mx(x1), y1: my(y1), x2: mx(x2), y2: my(y2), dashed: !!dashed, schematic: !!schematic });
    X_METRES.forEach((x, i) => seg(x, 0, x, PITCH_W, X_DASHED[i]));
    Y_METRES.forEach((y, i) => seg(0, y, PITCH_L, y, Y_DASHED[i]));
    for (const side of ['a', 'b']) {   // in-goal strips: the dead-ball line and the two touch-in-goal lines
      const far = side === 'a' ? -d.a : PITCH_L + d.b, goal = side === 'a' ? 0 : PITCH_L, s = !known[side];
      seg(far, 0, far, PITCH_W, false, s); seg(far, 0, goal, 0, false, s); seg(far, PITCH_W, goal, PITCH_W, false, s);
    }
    for (const c of diagramCells()) {
      let x, y, schematic = false;
      if (c.kind === 'crossing') { x = X_METRES[c.col]; y = Y_METRES[c.row]; }
      else if (c.kind === 'goal_post') { x = c.col < 2 ? 0 : PITCH_L; y = POST_Y[c.col % 2]; }
      else { const side = c.col < 2 ? 'a' : 'b'; x = side === 'a' ? -d.a : PITCH_L + d.b; y = c.col % 2 ? PITCH_W : 0; schematic = !known[side]; }
      cells.push({ name: c.name, kind: c.kind, col: c.col, row: c.row, x: mx(x), y: my(y), schematic });
    }
    const strips = ['a', 'b'].map(side => {
      const x0 = side === 'a' ? -d.a : PITCH_L, x1 = side === 'a' ? 0 : PITCH_L + d.b;
      const sx = Math.min(mx(x0), mx(x1)), sw = Math.abs(mx(x1) - mx(x0));
      return { side, x: sx, y: Math.min(my(0), my(PITCH_W)), w: sw, h: PITCH_W, known: known[side], depth: known[side] ? d[side] : null,
        label: known[side] ? 'in-goal ' + d[side] + ' m' : 'in-goal (depth not measured)' };
    });
    return { view, flip: !!flip, lines, cells, strips, map: (x, y) => ({ x: mx(x), y: my(y) }), pitchBox: { x: Math.min(mx(0), mx(PITCH_L)), y: Math.min(my(0), my(PITCH_W)), w: PITCH_L, h: PITCH_W } };
  }
  // Keyboard pick for the pending marker. Digit 1-9 (line along the pitch) then 1-6 (line across) = a crossing;
  // G then 1-4 = goal post A-D; D then 1-4 = dead-ball corner (A/touchline A, A/touchline B, B/touchline A, B/touchline B).
  // Returns {state:'wait', col|letter}, {state:'pick', name} or {state:'reset'}.
  function keyPick(buffer, key) {
    const k = String(key).toLowerCase();
    if (buffer === null || buffer === undefined) {
      if (k === 'g' || k === 'd') return { state: 'wait', letter: k };
      return /^[1-9]$/.test(k) ? { state: 'wait', col: Number(k) } : { state: 'reset' };
    }
    if (typeof buffer === 'string') {
      const n = /^[1-4]$/.test(k) ? Number(k) : 0;
      if (!n) return { state: 'reset' };
      return { state: 'pick', name: buffer === 'g' ? POSTS[n - 1] : DEAD_BALL[n - 1] };
    }
    return /^[1-6]$/.test(k) ? { state: 'pick', name: crossingName(buffer - 1, Number(k) - 1) } : { state: 'reset' };
  }
  // Filter box: matches plain names and the underlying names; placed crossings are left out.
  function filterCrossings(state, query, limit, catalog) {
    const taken = used(state), words = (query || '').toLowerCase().split(/[\s_]+/).filter(Boolean);
    const names = catalog ? catalog.map(c => c.name) : diagramCells().map(c => c.name), out = [];
    for (const name of names) {
      if (taken.has(name)) continue;
      const hay = (plainName(name) + ' ' + name.replace(/_/g, ' ')).toLowerCase();
      if (words.every(w => hay.includes(w))) out.push(name);
    }
    if (words.length) out.sort((a, b) => plainName(a).length - plainName(b).length);   // shorter name = more specific match (sort is stable)
    return limit ? out.slice(0, limit) : out;
  }

  // ---- pending marker and nudging (all page-only state; nothing here is saved)
  function nudge(pixel, dx, dy, shift, size) {
    const step = shift ? 5 : 1;
    const x = Math.min(size.width - 0.01, Math.max(0, pixel.x + dx * step)), y = Math.min(size.height - 0.01, Math.max(0, pixel.y + dy * step));
    return { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 };
  }
  function movePoint(state, name, pixel, size) {
    const p = state.points.find(q => q.name === name);
    if (!p || !(pixel.x >= 0 && pixel.x < size.width && pixel.y >= 0 && pixel.y < size.height)) return false;
    if (p.pixel.x === pixel.x && p.pixel.y === pixel.y) return false;
    remember(state); p.pixel = { x: pixel.x, y: pixel.y }; return true;
  }
  // Source rectangle for the loupe: a square of (loupeSize / zoom) native pixels centred on `pixel` (may overhang the image).
  function loupeRect(pixel, loupeSize, zoom) {
    const side = loupeSize / zoom;
    return { sx: pixel.x - side / 2, sy: pixel.y - side / 2, side };
  }

  // ---- shortcuts. Ignored while typing in a text box; a focused button does NOT block them.
  const TEXT_INPUT = new Set(['text', 'search', 'number', 'email', 'url', 'tel', 'password', 'date', 'time']);
  function typingTarget(tag, type, editable) {
    tag = String(tag || '').toUpperCase();
    if (editable || tag === 'TEXTAREA' || tag === 'SELECT') return true;
    return tag === 'INPUT' && TEXT_INPUT.has(String(type || 'text').toLowerCase());
  }
  // ev: {key, code, ctrlKey, metaKey, altKey, shiftKey, targetTag, targetType, isContentEditable}. Returns {action, ...} or null.
  function shortcut(ev) {
    if (typingTarget(ev.targetTag, ev.targetType, ev.isContentEditable) || ev.altKey) return null;
    const key = ev.key, lower = String(key).toLowerCase(), mod = ev.ctrlKey || ev.metaKey;
    if (mod) {
      if (lower === 'z') return { action: 'undo' };
      if (key === 'Enter') return { action: 'submit' };
      return null; // Ctrl+wheel, Ctrl+R etc. stay with the browser
    }
    if (ev.code === 'Space' || key === ' ') return { action: 'pan' };
    const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (arrows[key]) return { action: 'nudge', dx: arrows[key][0], dy: arrows[key][1], shift: !!ev.shiftKey };
    if (key === 'Escape') return { action: 'cancel' };
    if (key === 'Delete') return { action: 'delete' };
    if (/^[0-9]$/.test(key) || /^[gd]$/i.test(key)) return { action: 'digit', digit: key.toLowerCase() };
    if (key === '+' || key === '=') return { action: 'zoomIn' };
    if (key === '-' || key === '_') return { action: 'zoomOut' };
    if (key === '?') return { action: 'help' };
    const letters = { z: 'undo', h: 'hidden', u: 'unusable', n: 'next', p: 'prev', '[': 'prev', ']': 'next' };
    if (letters[lower]) return { action: letters[lower] };
    return null;
  }

  // Keys whose browser default would scroll something. The page itself must never scroll, so the app cancels them
  // unless the user is typing or is inside a panel that scrolls on its own (the side column, the check text, a dialog).
  const SCROLL_KEYS = new Set([' ', 'Spacebar', 'PageUp', 'PageDown', 'Home', 'End', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']);
  function pageScrollKey(ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return false;
    if (!SCROLL_KEYS.has(ev.key) && ev.code !== 'Space') return false;
    if (typingTarget(ev.targetTag, ev.targetType, ev.isContentEditable)) return false;
    return !ev.inScroller || ev.key === ' ' || ev.code === 'Space';
  }

  // ---- progress helpers
  function nextUnfinished(frames, currentId) {
    const todo = f => f.status === 'not_started' || f.status === 'in_progress';
    const at = frames.findIndex(f => f.frame_id === currentId);
    for (let i = 1; i <= frames.length; i++) { const f = frames[(at + i + frames.length) % frames.length]; if (f.frame_id !== currentId && todo(f)) return f; }
    return null;
  }
  // Seconds only count while the tab is visible, the page was touched in the last 30 s, and the frame is not locked.
  function countsAsWorking(visibility, now, lastTouch, locked) { return visibility === 'visible' && now - lastTouch < 30000 && !locked; }
  function clock(seconds) { const s = Math.max(0, Math.round(seconds)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }
  function friendlyError(status, message) {
    const m = String(message || '');
    if (status === undefined || status === null) return 'Could not reach the app. Check that its server window is still running. Your earlier points are already saved on disk.';
    if (status === 409 && /revision mismatch/.test(m)) return 'This frame was changed in another tab or window. Press Reload. Your points are safe on disk.';
    if (status === 409 && /locked|already submitted/.test(m)) return 'This frame was already submitted and is locked, so nothing more was saved.';
    if (status === 409) return 'The saved copy does not match this page (' + m + '). Press Reload.';
    if (status === 422 && /need at least/.test(m)) return m.replace(/^need/, 'Place') + ' before you submit.';
    if (status === 422) return 'The app refused those points: ' + m + '. Fix or delete the point it mentions, then try again.';
    if (status === 403) return 'Not allowed: ' + m + '.';
    if (status === 413 || status === 400 || status === 415) return 'The app could not read that request (' + m + '). Reload the page and try again.';
    return 'Something went wrong (' + m + '). Try again; if it repeats, tell the developer.';
  }
  const api = { newState, toNative, availableNames, addPoint, deletePoint, toggleObstructed, undo, errorsByName,
    DIAGRAM_X, DIAGRAM_Y, POSTS, DEAD_BALL, SCHEMATIC_DEPTH, crossingName, diagramCells, plainName, pitchLayout, keyPick, filterCrossings,
    nudge, movePoint, loupeRect, typingTarget, shortcut, pageScrollKey, nextUnfinished, countsAsWorking, clock, friendlyError };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.LabelCore = api;
  if (typeof document !== 'undefined' && root.history) {   // the page never scrolls: no restored position, and any stray scroll is undone
    if ('scrollRestoration' in root.history) root.history.scrollRestoration = 'manual';
    const pin = () => { for (const e of [document.scrollingElement, document.documentElement, document.body]) if (e && (e.scrollTop || e.scrollLeft)) { e.scrollTop = 0; e.scrollLeft = 0; } };
    root.addEventListener('scroll', pin, true); root.addEventListener('load', pin);
  }
})(typeof window !== 'undefined' ? window : globalThis);
