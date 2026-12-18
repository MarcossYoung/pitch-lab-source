// Tests for the Pitch Lab contributor rules (static/pitch_lab_core.js): names, starter set, words, grades, feedback, export JSON.
// Run: node tests/test_pitch_lab_core.cjs
const path = require('path'), fs = require('fs');
const assert = require('node:assert/strict');
const STATIC = path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static');
const C = require(path.join(STATIC, 'pitch_lab_core.js')), F = require(path.join(STATIC, 'pitch_lab_fit.js'));
const { catalog } = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'pitch_lab', 'fit_cases.json'), 'utf8'));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok - ' + name); };

// A camera beside the pitch: far touchline at the top, left end on the left.
const H = F.findHomography([[0, 0], [100, 0], [100, 70], [0, 70]], [[420, 260], [1500, 260], [1900, 1000], [20, 1000]]);
const px = (name, dx = 0, dy = 0) => { const p = catalog[name].pitch, q = F.applyH(H, [p.x + dx, p.y + dy]); return { name, pixel: { x: Math.round(q[0] * 100) / 100, y: Math.round(q[1] * 100) / 100 } }; };
const SIX = ['halfway_x_touchline_a', 'twenty_two_a_x_touchline_a', 'halfway_x_fifteen_m_touch_a', 'twenty_two_a_x_fifteen_m_touch_b', 'ten_m_b_x_touchline_a', 'ten_m_b_x_fifteen_m_touch_b'];

test('camera-relative plain names', () => {
  assert.equal(C.labName('halfway_x_touchline_a'), 'halfway line x far touchline');
  assert.equal(C.labName('twenty_two_b_x_fifteen_m_touch_b'), 'right 22 x near 15 m dashes');
  assert.equal(C.labName('goal_post_c'), 'right goal, far post base');
  assert.equal(C.alias('goal_line_a_x_touchline_b'), 'left corner, near side');
});
test('58 placeable names (no dead-ball corners), all in the catalog; 28 in the starter set', () => {
  assert.equal(C.LAB_NAMES.length, 58);
  assert.ok(C.LAB_NAMES.every(n => catalog[n] && catalog[n].pitch));
  assert.ok(!C.LAB_NAMES.some(n => n.startsWith('dead_ball')));
  assert.equal(C.EASY.size, 28);
  assert.ok([...C.EASY].every(n => C.LAB_NAMES.includes(n)));
  assert.ok(!C.EASY.has('five_m_a_x_touchline_a') && !C.EASY.has('halfway_x_five_m_touch_a'));
});
test('filter matches plain words, the corner alias and stored names; placed names are left out', () => {
  assert.equal(C.filterNames(new Set(), 'left corner far')[0], 'goal_line_a_x_touchline_a');
  assert.equal(C.filterNames(new Set(), 'halfway far touchline')[0], 'halfway_x_touchline_a');
  assert.ok(!C.filterNames(new Set(['halfway_x_touchline_a']), 'halfway far touchline').includes('halfway_x_touchline_a'));
});
test('keys: 1-9 then 1-6, G then 1-4; the dead-ball D chord is gone', () => {
  assert.deepEqual(C.keyPick(null, '5'), { state: 'wait', col: 5 });
  assert.deepEqual(C.keyPick(5, '1'), { state: 'pick', name: 'halfway_x_touchline_a' });
  assert.deepEqual(C.keyPick('g', '3'), { state: 'pick', name: 'goal_post_c' });
  assert.deepEqual(C.keyPick(null, 'd'), { state: 'reset' });
});
test('feedback by number of points', () => {
  const fb = pts => C.feedback(pts, C.assess(pts, catalog), {});
  assert.equal(fb([]).text, 'Click a spot where two painted lines cross.');
  assert.match(fb([px(SIX[0]), px(SIX[1])]).text, /^2 of 4 points/);
  assert.equal(fb(['halfway_x_touchline_a', 'twenty_two_a_x_touchline_a', 'ten_m_b_x_touchline_a'].map(n => px(n))).id, 'W-FIT-6', 'all on the far touchline');
  assert.equal(C.feedback([px(SIX[0])], C.assess([], catalog), { pending: true, nearIndex: 1 }).id, 'W-FIT-4');
  assert.equal(fb(['halfway_x_touchline_a', 'halfway_x_fifteen_m_touch_a', 'halfway_x_fifteen_m_touch_b', 'halfway_x_touchline_b'].map(n => px(n))).id, 'W-FIT-1');
  assert.equal(fb(SIX.slice(0, 4).map(n => px(n))).id, 'four');
  assert.equal(fb(SIX.slice(0, 5).map(n => px(n))).text, '5 points agree. Add a 6th to be sure.');
  const good = fb(SIX.map(n => px(n)));
  assert.equal(good.text, 'Good: your 6 points agree. Press Done, or add more if you like.');
});
test('grades and words: 4 unchecked, 5 probably, 6 good, one bad click named only at 6+', () => {
  assert.equal(C.assess(SIX.slice(0, 4).map(n => px(n)), catalog).grade, 'unchecked');
  assert.equal(C.assess(SIX.slice(0, 5).map(n => px(n)), catalog).grade, 'probably');
  const six = C.assess(SIX.map(n => px(n)), catalog);
  assert.equal(six.grade, 'good'); assert.ok(Object.values(six.words).every(w => w === 'spot on'));
  const five = SIX.slice(0, 4).map(n => px(n)).concat([px(SIX[4], 4, 0)]), a5 = C.assess(five, catalog);
  assert.equal(a5.grade, 'check'); assert.equal(a5.worst, null, 'no point is named at 5');
  assert.equal(C.feedback(five, a5, {}).id, 'five-off');
  const bad = SIX.slice(0, 5).map(n => px(n)).concat([px(SIX[5], 0, 4)]), a6 = C.assess(bad, catalog);
  assert.equal(a6.grade, 'check'); assert.equal(a6.worst, SIX[5]); assert.equal(a6.words[SIX[5]], 'check this one');
  const f = C.feedback(bad, a6, {});
  assert.match(f.text, /^Check point 6 \(right 10 m line x near 15 m dashes\): it is about \d+(\.\d)? m away from where your other points put it\.$/);
  assert.match(C.gradeText(a6, bad).text, /point 6/);
});
test('name-swap hint: a 10 m click called the 22 is offered the 10 m name', () => {
  const pts = SIX.map(n => px(n)).concat([px('ten_m_a_x_touchline_b')]);
  pts[6] = { name: 'twenty_two_a_x_touchline_b', pixel: pts[6].pixel };
  const a = C.assess(pts, catalog), hint = C.swapHint(pts, catalog, a);
  assert.equal(a.worst, 'twenty_two_a_x_touchline_b');
  assert.deepEqual([hint.from, hint.to], ['twenty_two_a_x_touchline_b', 'ten_m_a_x_touchline_b']);
  const f = C.feedback(pts, a, { swap: hint });
  assert.equal(f.text, 'Point 7 fits much better as the left 10 m line x near touchline. Did you pick the wrong line?');
  assert.equal(C.feedback(pts, a, { swap: hint, dismissed: new Set(['swap:' + hint.from]) }).id === 'swap', false, 'a dismissed hint stays dismissed');
});
test('mirror check: left and right swapped is caught (W-FIT-3)', () => {
  const swap = n => n.replace(/^(\w+?)_([ab])_x_/, (m, x, s) => x + '_' + (s === 'a' ? 'b' : 'a') + '_x_');
  const pts = SIX.map(n => ({ name: swap(n), pixel: px(n).pixel }));
  const a = C.assess(pts, catalog);
  assert.equal(a.mirrored, true);
  assert.equal(C.feedback(pts, a, {}).id, 'W-FIT-3');
  assert.equal(C.assess(SIX.map(n => px(n)), catalog).mirrored, false);
});
test('goal post clicked high up the post is flagged (W-FIT-5)', () => {
  const pts = SIX.map(n => px(n)).concat([px('goal_line_b_x_touchline_a'), px('goal_post_c')]);
  pts[7] = { name: 'goal_post_c', pixel: { x: pts[7].pixel.x, y: pts[7].pixel.y - 90 } };
  const a = C.assess(pts, catalog);
  assert.equal(a.postHigh, 'goal_post_c');
});
test('done rules and the time-left estimate', () => {
  assert.equal(C.doneCheck([px(SIX[0])], C.assess([], catalog)).id, 'E-FIT-1');
  const four = SIX.slice(0, 4).map(n => px(n));
  assert.deepEqual(C.doneCheck(four, C.assess(four, catalog)), { ok: true, askFifth: true });
  assert.equal(C.minutesLeft(10, []), 10);
  assert.equal(C.minutesLeft(3, [40, 50, 300]), 3);
  assert.equal(C.minutesLeft(1, [5]), 1, 'never below 1');
  assert.equal(C.framesWanted(7200), 12); assert.equal(C.framesWanted(45), 9); assert.equal(C.framesWanted(10), 4);
});
test('contribution code: PL-XXXX-XXXX from an unambiguous alphabet', () => {
  const code = C.contributionCode([0, 1, 2, 3, 250, 251, 252, 255]);
  assert.match(code, /^PL-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$/);
  assert.equal(C.frameIdFor(41.1333), 'f41133');
});
test('labels.json and consent.json carry only fields the format allows', () => {
  const labels = C.buildLabels([{ frameId: 'f1000', time: 1, width: 1920, height: 1080, sha256: 'a'.repeat(64), points: [px(SIX[0])] }]);
  assert.deepEqual(Object.keys(labels), ['schema', 'tool_version', 'frames']);
  assert.deepEqual(Object.keys(labels.frames[0]).sort(), ['frame_id', 'height', 'image_sha256', 'points', 'position_unknown_points', 'skip_reason', 'skipped', 'time_seconds', 'width']);
  const consent = C.buildConsent({ handle: ' sam\u0007 ', ground: '', filmer: 'me', length: '100', width: '', date: '2026-11-14', publish: false }, 'v0.1-draft', '2026-12-11T00:00:00Z');
  assert.equal(consent.contributor_handle, 'sam'); assert.equal(consent.ground, 'unknown');
  assert.deepEqual(consent.pitch_length_m, { known: true, value: 100 }); assert.deepEqual(consent.pitch_width_m, { known: false, value: null });
  assert.equal(consent.contact, undefined); assert.equal(consent.match_date, '2026-11-14');
  assert.deepEqual(consent.granted, { training: true, publish_frames: false });
});
test('fit export: the page\'s own matrix, in metres, with its conventions and rms', () => {
  const pts = SIX.map(n => px(n)), fit = C.fitExport(pts, catalog);
  assert.deepEqual(Object.keys(fit).sort(), ['image_to_pitch_homography', 'in_goal_depth_known', 'mirrored', 'model', 'n_points', 'n_points_used', 'pitch_length_m', 'pitch_to_image_homography', 'pitch_width_m', 'rms_m', 'status']);
  assert.equal(fit.status, 'checked'); assert.equal(fit.n_points, 6); assert.equal(fit.n_points_used, 6);
  assert.equal(fit.pitch_length_m, 100); assert.equal(fit.pitch_width_m, 70); assert.equal(fit.in_goal_depth_known, false);
  assert.ok(fit.rms_m >= 0 && fit.rms_m < 0.05, 'rms ' + fit.rms_m); assert.equal(fit.mirrored, false);
  assert.ok(Math.abs(fit.image_to_pitch_homography[2][2] - 1) < 1e-9);
  // pixel -> pitch maps a click onto its catalog metres (origin: goal line A x touchline A; x along the length, y across)
  const m = F.applyH(fit.image_to_pitch_homography, [pts[1].pixel.x, pts[1].pixel.y]), want = catalog[pts[1].name].pitch;
  assert.ok(Math.hypot(m[0] - want.x, m[1] - want.y) < 0.05);
  const back = F.applyH(fit.pitch_to_image_homography, [want.x, want.y]);
  assert.ok(Math.hypot(back[0] - pts[1].pixel.x, back[1] - pts[1].pixel.y) < 0.5);
  assert.doesNotThrow(() => JSON.parse(JSON.stringify(fit)));
  const four = C.fitExport(SIX.slice(0, 4).map(n => px(n)), catalog);   // four points: a fit, but nothing to check it against
  assert.equal(four.status, 'no_check_possible'); assert.equal(four.rms_m, null);
  assert.equal(C.fitExport(SIX.slice(0, 3).map(n => px(n)), catalog), null);
});
test('buildLabels adds fit only when there is one (older shape otherwise)', () => {
  const pts = SIX.map(n => px(n)), f = { frameId: 'f1000', time: 1, width: 1920, height: 1080, sha256: 'a'.repeat(64), points: pts };
  const labels = C.buildLabels([Object.assign({ fit: C.fitExport(pts, catalog) }, f), Object.assign({}, f, { frameId: 'f2000', fit: null })]);
  assert.ok(labels.frames[0].fit && labels.frames[0].fit.status === 'checked');
  assert.ok(!('fit' in labels.frames[1]));
  assert.equal(labels.schema, 'contribution-v1'); assert.equal(C.TOOL_VERSION, 'pitch-lab-0.2.0');
});
console.log(passed + ' tests passed');
