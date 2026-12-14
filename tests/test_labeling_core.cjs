// Dependency-free tests for the calibration page's click-state logic (same style as test_pitch_dashboard.cjs).
// Run: node tests/test_labeling_core.cjs
const fs = require('fs');
const vm = require('vm');
const assert = require('node:assert/strict');
const context = vm.createContext({ console, Math, JSON, Set });
context.globalThis = context;
vm.runInContext(fs.readFileSync('src/videoanalyst/labeling_app/static/core.js', 'utf8'), context);
const core = vm.runInContext('LabelCore', context);
const eq = (actual, expected) => assert.deepEqual(JSON.parse(JSON.stringify(actual)), expected); // results come from another vm realm
const catalog = [{ name: 'a' }, { name: 'b' }, { name: 'c' }];
const size = { width: 1920, height: 1080 };
const state = core.newState([]);

// Native pixel mapping: the canvas is scaled by CSS; clicks convert back to native pixels exactly.
const rect = { left: 100, top: 50, width: 960, height: 540 };
eq(core.toNative(100, 50, rect, 1920, 1080), { x: 0, y: 0 });
eq(core.toNative(580, 320, rect, 1920, 1080), { x: 960, y: 540 });
eq(core.toNative(100 + 960 * 0.5 + 0.25, 50 + 270.25, rect, 1920, 1080), { x: 960.5, y: 540.5 });
assert.equal(core.toNative(1060, 100, rect, 1920, 1080), null, 'right edge is outside (x < width)');
assert.equal(core.toNative(99, 100, rect, 1920, 1080), null);
assert.equal(core.toNative(100, 50, { left: 0, top: 0, width: 0, height: 0 }, 1920, 1080), null);

// Add, duplicate prevention, out-of-image, unknown name.
assert.equal(core.addPoint(state, catalog, 'a', { x: 10, y: 20 }, size).ok, true);
assert.match(core.addPoint(state, catalog, 'a', { x: 30, y: 40 }, size).error, /already placed/);
assert.match(core.addPoint(state, catalog, 'b', { x: 1920, y: 5 }, size).error, /outside/);
assert.match(core.addPoint(state, catalog, 'zzz', { x: 5, y: 5 }, size).error, /Choose a crossing/);
eq(core.availableNames(catalog, state).map(c => c.name), ['b', 'c'], 'placed names leave the picker');
eq(core.availableNames(catalog, state, 'C').map(c => c.name), ['c']);

// Obstructed toggle, delete, undo all the way back.
core.addPoint(state, catalog, 'b', { x: 50, y: 60 }, size);
assert.equal(core.toggleObstructed(state, 'b'), true);
assert.equal(state.points[1].obstructed, true);
assert.equal(core.deletePoint(state, 'a'), true);
eq(state.points.map(p => p.name), ['b']);
assert.equal(core.deletePoint(state, 'a'), false);
core.undo(state); eq(state.points.map(p => p.name), ['a', 'b'], 'undo restores a deleted point');
core.undo(state); assert.equal(state.points[1].obstructed, false, 'undo reverts the obstructed toggle');
core.undo(state); eq(state.points.map(p => p.name), ['a']);
core.undo(state); eq(state.points, []);
assert.equal(core.undo(state), false);

// Re-click after delete is allowed; server errors are only mapped when the server revealed them.
core.addPoint(state, catalog, 'a', { x: 1, y: 1 }, size); core.deletePoint(state, 'a');
assert.equal(core.addPoint(state, catalog, 'a', { x: 2, y: 2 }, size).ok, true);
eq(core.errorsByName({ status: 'hidden_until_submit', n: 5 }), {});
eq(core.errorsByName({ status: 'no_check_possible', n: 4 }), {});
assert.equal(core.errorsByName({ status: 'checked', points: [{ name: 'a', loo_error_m: 1 }] }).a.loo_error_m, 1);

// ---- M1 polish -------------------------------------------------------------------------------------------
// Pending marker flow: the page holds a pixel only; naming it is what creates a saved point (never before). Hidden-by-player rides along.
const pstate = core.newState([]);
const pending = { pixel: { x: 100.5, y: 200.25 }, obstructed: true };
eq(pstate.points, []);                                   // a pending marker is not in the state that gets saved
const names54 = core.diagramCells().map(c => c.name);
assert.equal(core.addPoint(pstate, names54.map(name => ({ name })), names54[0], pending.pixel, size, pending.obstructed).ok, true);
eq(pstate.points[0], { name: names54[0], pixel: { x: 100.5, y: 200.25 }, obstructed: true });
assert.equal(core.addPoint(pstate, [{ name: 'a' }], 'a', { x: 1, y: 1 }, size).ok, true);
assert.equal(pstate.points[1].obstructed, false, 'obstructed defaults to false');
const failing = core.newState([]);
assert.equal(core.addPoint(failing, catalog, 'a', { x: -1, y: 5 }, size).ok, false);
assert.equal(failing.undo.length, 0, 'a refused placement leaves no undo step');

// Diagram: fixed 9 x 6 map of all 54 names, plain-English names, same for every frame (takes no frame or state input).
assert.equal(core.DIAGRAM_X.length, 9); assert.equal(core.DIAGRAM_Y.length, 6);
assert.equal(names54.length, 62); assert.equal(new Set(names54).size, 62, '54 crossings + 4 goal posts + 4 dead-ball corners');
assert.equal(core.diagramCells().filter(c => c.kind === 'crossing').length, 54);
eq(core.POSTS, ['goal_post_a', 'goal_post_b', 'goal_post_c', 'goal_post_d']);
assert.equal(core.DEAD_BALL.length, 4);
eq(core.diagramCells(), JSON.parse(JSON.stringify(core.diagramCells())));
assert.equal(core.diagramCells.length, 0, 'diagramCells takes no arguments: nothing can make it highlight likely or missing crossings');
assert.equal(core.crossingName(4, 2), 'halfway_x_fifteen_m_touch_a');
assert.equal(core.crossingName(0, 0), 'goal_line_a_x_touchline_a');
assert.equal(core.crossingName(8, 5), 'goal_line_b_x_touchline_b');
assert.equal(core.plainName('five_m_a_x_fifteen_m_touch_b'), '5 m line at end A x 15 m line in from touchline B');
assert.equal(core.plainName('halfway_x_touchline_a'), 'halfway line x touchline A');
assert.equal(core.plainName('dead_ball_line_a_x_touchline_a'), 'dead-ball line at end A x touchline A');
assert.equal(core.plainName('goal_post_c'), 'goal post C base (goal line B, touchline A side)');
assert.equal(core.plainName('some_unknown_name'), 'some unknown name', 'unknown names fall back to readable text');
for (const n of names54) assert.ok(core.plainName(n) && !core.plainName(n).includes('_'), n);
assert.equal(new Set(names54.map(core.plainName)).size, 62, 'plain names are unique');

// Keyboard pick: digit 1-9 (along), digit 1-6 (across).
eq(core.keyPick(null, '5'), { state: 'wait', col: 5 });
eq(core.keyPick(5, '3'), { state: 'pick', name: 'halfway_x_fifteen_m_touch_a' });
eq(core.keyPick(9, '6'), { state: 'pick', name: 'goal_line_b_x_touchline_b' });
eq(core.keyPick(1, '1'), { state: 'pick', name: 'goal_line_a_x_touchline_a' });
eq(core.keyPick(5, '7'), { state: 'reset' }); eq(core.keyPick(null, '0'), { state: 'reset' }); eq(core.keyPick(5, 'x'), { state: 'reset' });
const reach = new Set(); for (let c = 1; c <= 9; c++) for (let r = 1; r <= 6; r++) reach.add(core.keyPick(c, String(r)).name);
assert.equal(reach.size, 54, 'two digits reach every one of the 54 crossings');
eq(core.keyPick(null, 'g'), { state: 'wait', letter: 'g' }); eq(core.keyPick(null, 'D'), { state: 'wait', letter: 'd' });
eq(core.keyPick('g', '1'), { state: 'pick', name: 'goal_post_a' }); eq(core.keyPick('g', '4'), { state: 'pick', name: 'goal_post_d' });
eq(core.keyPick('d', '1'), { state: 'pick', name: 'dead_ball_line_a_x_touchline_a' }); eq(core.keyPick('d', '4'), { state: 'pick', name: 'dead_ball_line_b_x_touchline_b' });
eq(core.keyPick('g', '5'), { state: 'reset' }); eq(core.keyPick('d', 'x'), { state: 'reset' });
const picks = new Set(reach); for (let n = 1; n <= 4; n++) { picks.add(core.keyPick('g', String(n)).name); picks.add(core.keyPick('d', String(n)).name); }
eq([...picks].sort(), JSON.parse(JSON.stringify(names54)).sort());   // every one of the 62 names has exactly one key route

// Filter: plain or snake_case words, placed crossings excluded, short names first, catalog extras (dead-ball) reachable.
const fstate = core.newState([]);
assert.equal(core.filterCrossings(fstate, '').length, 62);
assert.ok(core.filterCrossings(fstate, 'goal post c').includes('goal_post_c'));
assert.equal(core.filterCrossings(fstate, 'post').length, 4);
assert.equal(core.filterCrossings(fstate, 'dead-ball').length, 4);
assert.equal(core.filterCrossings(fstate, 'dead ball').length, 4);
assert.equal(core.filterCrossings(fstate, 'halfway touchline b')[0], 'halfway_x_touchline_b');
assert.ok(core.filterCrossings(fstate, 'five_m_a_x_touchline_a').includes('five_m_a_x_touchline_a'));
core.addPoint(fstate, names54.map(name => ({ name })), 'halfway_x_touchline_b', { x: 5, y: 5 }, size);
assert.ok(!core.filterCrossings(fstate, 'halfway touchline b').includes('halfway_x_touchline_b'));
eq(core.filterCrossings(fstate, 'zzz'), []);
eq(core.filterCrossings(fstate, 'halfway', 2).length, 2);
eq(core.filterCrossings(fstate, 'dead ball', 5, [{ name: 'dead_ball_line_a_x_touchline_a' }]), ['dead_ball_line_a_x_touchline_a']);

// Nudging: 1 px, Shift = 5 px, clamped inside the image, and moving a placed point is one undo step.
eq(core.nudge({ x: 10, y: 10 }, 1, 0, false, size), { x: 11, y: 10 });
eq(core.nudge({ x: 10, y: 10 }, 0, -1, true, size), { x: 10, y: 5 });
eq(core.nudge({ x: 0, y: 0 }, -1, -1, true, size), { x: 0, y: 0 });
assert.ok(core.nudge({ x: 1919.5, y: 1079.9 }, 1, 1, true, size).x < 1920 && core.nudge({ x: 1919.5, y: 1079.9 }, 1, 1, true, size).y < 1080);
const nstate = core.newState([{ name: 'a', pixel: { x: 50, y: 50 }, obstructed: false }]);
assert.equal(core.movePoint(nstate, 'a', { x: 51, y: 50 }, size), true);
assert.equal(core.movePoint(nstate, 'a', { x: 51, y: 50 }, size), false, 'no-op move adds no undo step');
assert.equal(core.movePoint(nstate, 'a', { x: 5000, y: 50 }, size), false, 'cannot nudge outside the image');
assert.equal(core.movePoint(nstate, 'zzz', { x: 1, y: 1 }, size), false);
core.undo(nstate); eq(nstate.points[0].pixel, { x: 50, y: 50 });

// Loupe: 4x means a square of loupeSize/4 native pixels centred on the exact pixel.
eq(core.loupeRect({ x: 100, y: 60 }, 160, 4), { sx: 80, sy: 40, side: 40 });
eq(core.loupeRect({ x: 3, y: 2 }, 200, 4), { sx: -22, sy: -23, side: 50 });

// Shortcut guard: ignored in text boxes, NOT blocked by a focused button, never captures browser chords.
const key = (k, extra) => Object.assign({ key: k, code: '', ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, targetTag: 'BODY', targetType: '', isContentEditable: false }, extra || {});
eq(core.shortcut(key('z')), { action: 'undo' }); eq(core.shortcut(key('z', { ctrlKey: true })), { action: 'undo' });
eq(core.shortcut(key('Enter', { ctrlKey: true })), { action: 'submit' });
assert.equal(core.shortcut(key('Enter')), null, 'plain Enter is not a shortcut (it activates a focused button)');
eq(core.shortcut(key('Escape')), { action: 'cancel' }); eq(core.shortcut(key('Delete')), { action: 'delete' });
eq(core.shortcut(key('ArrowLeft')), { action: 'nudge', dx: -1, dy: 0, shift: false });
eq(core.shortcut(key('ArrowDown', { shiftKey: true })), { action: 'nudge', dx: 0, dy: 1, shift: true });
eq(core.shortcut(key('h')), { action: 'hidden' }); eq(core.shortcut(key('H')), { action: 'hidden' }); eq(core.shortcut(key('u')), { action: 'unusable' });
eq(core.shortcut(key('n')), { action: 'next' }); eq(core.shortcut(key(']')), { action: 'next' });
eq(core.shortcut(key('p')), { action: 'prev' }); eq(core.shortcut(key('[')), { action: 'prev' });
eq(core.shortcut(key('+')), { action: 'zoomIn' }); eq(core.shortcut(key('-')), { action: 'zoomOut' });
eq(core.shortcut(key('g')), { action: 'digit', digit: 'g' }); eq(core.shortcut(key('D')), { action: 'digit', digit: 'd' });
eq(core.shortcut(key('?')), { action: 'help' }); eq(core.shortcut(key('7')), { action: 'digit', digit: '7' });
eq(core.shortcut(key(' ', { code: 'Space' })), { action: 'pan' });
for (const target of [{ targetTag: 'INPUT', targetType: 'text' }, { targetTag: 'INPUT', targetType: 'search' }, { targetTag: 'INPUT', targetType: 'number' },
  { targetTag: 'INPUT', targetType: '' }, { targetTag: 'TEXTAREA' }, { targetTag: 'SELECT' }, { targetTag: 'DIV', isContentEditable: true }]) {
  for (const k of ['z', 'n', 'h', 'u', '5', ' ', 'ArrowLeft', 'Delete']) assert.equal(core.shortcut(key(k, target)), null, k + ' in ' + JSON.stringify(target));
  assert.equal(core.shortcut(key('z', Object.assign({ ctrlKey: true }, target))), null, 'Ctrl+Z while typing is the text box\'s own undo');
}
eq(core.shortcut(key(' ', { code: 'Space', targetTag: 'BUTTON' })), { action: 'pan' });          // a focused button does not block Space
eq(core.shortcut(key('z', { targetTag: 'BUTTON' })), { action: 'undo' });
eq(core.shortcut(key('n', { targetTag: 'A' })), { action: 'next' });
eq(core.shortcut(key('h', { targetTag: 'INPUT', targetType: 'checkbox' })), { action: 'hidden' });  // checkboxes are not text boxes
eq(core.shortcut(key('n', { targetTag: 'svg' })), { action: 'next' });
assert.equal(core.shortcut(key('z', { altKey: true })), null);
assert.equal(core.shortcut(key('r', { ctrlKey: true })), null, 'Ctrl+R stays with the browser');
assert.equal(core.shortcut(key('w', { metaKey: true })), null);
assert.equal(core.shortcut(key('q')), null);
assert.equal(core.typingTarget('input', 'text', false), true); assert.equal(core.typingTarget('button', '', false), false);

// Progress helpers.
const list = [{ frame_id: 'f1', status: 'submitted' }, { frame_id: 'f2', status: 'in_progress' }, { frame_id: 'f3', status: 'not_usable' }, { frame_id: 'f4', status: 'not_started' }];
assert.equal(core.nextUnfinished(list, 'f1').frame_id, 'f2');
assert.equal(core.nextUnfinished(list, 'f2').frame_id, 'f4', 'skips the current frame');
assert.equal(core.nextUnfinished(list, 'f4').frame_id, 'f2', 'wraps around');
assert.equal(core.nextUnfinished(list, null).frame_id, 'f2');
assert.equal(core.nextUnfinished([{ frame_id: 'a', status: 'submitted' }, { frame_id: 'b', status: 'not_usable' }], 'a'), null);
assert.equal(core.nextUnfinished([{ frame_id: 'a', status: 'in_progress' }], 'a'), null, 'the current frame is never its own next');
assert.equal(core.countsAsWorking('visible', 10000, 1000, false), true);
assert.equal(core.countsAsWorking('hidden', 10000, 9999, false), false, 'a hidden tab never counts');
assert.equal(core.countsAsWorking('visible', 40000, 1000, false), false, 'idle for 30 s or more does not count');
assert.equal(core.countsAsWorking('visible', 10000, 9000, true), false, 'a locked frame does not count');
assert.equal(core.clock(0), '0:00'); assert.equal(core.clock(201), '3:21'); assert.equal(core.clock(59.6), '1:00'); assert.equal(core.clock(-5), '0:00');

// Plain-English messages say what happened and what to do.
assert.match(core.friendlyError(409, 'draft changed elsewhere (revision mismatch); reload the page'), /another tab.*Reload.*safe on disk/);
assert.match(core.friendlyError(409, 'this frame was submitted and is locked'), /locked/);
assert.match(core.friendlyError(422, 'need at least 4 points, or mark the pitch not usable'), /^Place at least 4 points/);
assert.match(core.friendlyError(422, 'point 2 (x): pixel must be finite'), /Fix or delete the point/);
assert.match(core.friendlyError(null, 'Failed to fetch'), /server window.*saved on disk/);
assert.match(core.friendlyError(403, 'this frame is not available to the app'), /Not allowed/);
assert.match(core.friendlyError(500, 'internal error'), /Try again/);
// ---- true-scale pitch layout --------------------------------------------------------------------------------
const lay0 = core.pitchLayout({ a: null, b: null }, false), layA = core.pitchLayout({ a: 8, b: 12 }, false), layF = core.pitchLayout({ a: null, b: 9 }, true), layP = core.pitchLayout({ a: null, b: 9 }, false);
assert.equal(core.pitchLayout.length, 2, 'the picture depends only on the in-goal depths and the flip flag, never on a frame, draft or check');
for (const lay of [lay0, layA, layF]) {
  assert.equal(lay.cells.length, 62); assert.equal(new Set(lay.cells.map(c => c.name)).size, 62);
  eq(lay.cells.map(c => c.name).sort(), JSON.parse(JSON.stringify(names54)).sort());
}
const cell = (lay, n) => lay.cells.find(c => c.name === n);
eq([cell(lay0, 'halfway_x_touchline_a').x, cell(lay0, 'halfway_x_touchline_a').y], [50, 0]);
eq([cell(lay0, 'twenty_two_b_x_fifteen_m_touch_b').x, cell(lay0, 'twenty_two_b_x_fifteen_m_touch_b').y], [78, 55]);
eq([cell(lay0, 'goal_post_a').x, cell(lay0, 'goal_post_a').y], [0, 32.2]); eq([cell(lay0, 'goal_post_d').x, cell(lay0, 'goal_post_d').y], [100, 37.8]);
eq([cell(lay0, 'goal_post_c').x, cell(lay0, 'goal_post_c').y], [100, 32.2]);
assert.ok(Math.abs(cell(lay0, 'goal_post_b').y - cell(lay0, 'goal_post_a').y - 5.6) < 1e-9, 'posts are 5.6 m apart');
eq([cell(layA, 'dead_ball_line_a_x_touchline_b').x, cell(layA, 'dead_ball_line_a_x_touchline_b').y], [-8, 70]);
eq([cell(layA, 'dead_ball_line_b_x_touchline_a').x, cell(layA, 'dead_ball_line_b_x_touchline_a').y], [112, 0]);
assert.equal(cell(layA, 'dead_ball_line_a_x_touchline_a').schematic, false);
assert.equal(cell(lay0, 'dead_ball_line_a_x_touchline_a').schematic, true, 'no depth: drawn on a schematic strip and flagged');
eq([lay0.strips[0].known, lay0.strips[0].depth, lay0.strips[0].label], [false, null, 'in-goal (depth not measured)']);
eq([layA.strips[0].known, layA.strips[0].depth, layA.strips[1].label], [true, 8, 'in-goal 12 m']);
assert.equal(lay0.strips[0].w, core.SCHEMATIC_DEPTH);
assert.ok(lay0.lines.some(l => l.schematic) && !layA.lines.some(l => l.schematic), 'only unmeasured strips are drawn as schematic');
assert.equal(lay0.lines.filter(l => !l.schematic && l.x1 === l.x2 && l.y1 === 0 && l.y2 === 70).length, 9, '9 lines along the pitch');
assert.equal(lay0.lines.filter(l => !l.schematic && l.y1 === l.y2 && l.x1 === 0 && l.x2 === 100).length, 6, '6 lines across');
assert.equal(lay0.lines.filter(l => l.dashed && !l.schematic).length, 8, 'the 5 m, 10 m and 5/15 m lines are dashed');
// Flip: a 180 degree rotation of the picture, nothing else.
eq(layF.cells.map(c => [c.name, c.kind]), JSON.parse(JSON.stringify(layP.cells.map(c => [c.name, c.kind]))));
eq(layF.view, JSON.parse(JSON.stringify(layP.view))); assert.equal(layF.flip, true); assert.equal(layP.flip, false);
for (let i = 0; i < layP.cells.length; i++) {
  assert.ok(Math.abs(layP.cells[i].x + layF.cells[i].x - (2 * layP.view.x + layP.view.w)) < 1e-9);
  assert.ok(Math.abs(layP.cells[i].y + layF.cells[i].y - (2 * layP.view.y + layP.view.h)) < 1e-9);
}
assert.ok(cell(layP, 'goal_line_a_x_touchline_a').x < cell(layP, 'goal_line_b_x_touchline_a').x, 'A is on the left unless flipped');
assert.ok(cell(layF, 'goal_line_a_x_touchline_a').x > cell(layF, 'goal_line_b_x_touchline_a').x, 'flipped: A is on the right, names unchanged');
eq(layF.map(0, 0), { x: 2 * layF.view.x + layF.view.w, y: 2 * layF.view.y + layF.view.h });
// Unknown positions never get a pitch number from the layout either: only the strip is drawn at a schematic size.
for (const c of lay0.cells.filter(c => c.kind === 'dead_ball')) assert.ok(c.schematic && Math.abs(c.x) >= core.SCHEMATIC_DEPTH);
// ---- the page never scrolls: keys whose default would scroll are cancelled unless typing or inside an own scroller
const sk = (key, extra) => core.pageScrollKey(Object.assign({ key, code: key === ' ' ? 'Space' : key, targetTag: 'BODY' }, extra || {}));
for (const k of [' ', 'PageUp', 'PageDown', 'Home', 'End', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']) assert.equal(sk(k), true, k + ' is cancelled on the page');
for (const k of ['a', 'Enter', 'Tab', '5', 'Escape']) assert.equal(sk(k), false, k + ' is not a scroll key');
assert.equal(sk('PageDown', { targetTag: 'BUTTON' }), true, 'a focused button does not make PageDown scroll the page');
assert.equal(sk(' ', { targetTag: 'BUTTON' }), true, 'Space on a button is cancelled (pan key) so it cannot scroll');
assert.equal(sk('PageDown', { targetTag: 'INPUT', targetType: 'text' }), false, 'typing in a text box keeps its keys');
assert.equal(sk('ArrowDown', { targetTag: 'SELECT' }), false);
assert.equal(sk('PageDown', { inScroller: true }), false, 'inside the side column / a dialog the panel scrolls itself');
assert.equal(sk('PageDown', { ctrlKey: true }), false, 'Ctrl combinations stay with the browser');
assert.equal(sk('ArrowDown', { inScroller: true }), false);
console.log('labeling core tests passed');
