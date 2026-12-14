// The JS fit/check port (static/pitch_lab_fit.js) must give the same numbers as labeling_app/checks.py.
// Fixtures: tests/fixtures/pitch_lab/fit_cases.json, written by make_fit_fixtures.py from the Python implementation.
// Run: node tests/test_pitch_lab_fit.cjs
const path = require('path'), fs = require('fs');
const assert = require('node:assert/strict');
const F = require(path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static', 'pitch_lab_fit.js'));
const { catalog, cases } = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'pitch_lab', 'fit_cases.json'), 'utf8'));
// Two levels of proof:
//  - `python`: checks.point_check exactly as shipped. OpenCV 5 stops its LM refinement early, short of the least-squares
//    optimum the JS reaches (up to ~2 cm on these clicks), so numbers agree to RAW_TOL_M (page cut-offs are 0.75 / 2 m).
//  - `python_converged`: the same checks.py code path with the refinement run to convergence: agreement to CONV_TOL_M.
// Two kinds of input have no unique answer, so only status and worst point are compared: ill-posed point sets (no four
// points without three on a line; the page refuses these before any check) and grossly inconsistent ones (RMS over 5 m),
// where solvers stop in different local minima (there the JS fit must not be worse than the Python one).
const RAW_TOL_M = 0.03, CONV_TOL_M = 1e-6;
let passed = 0;
const maxDiff = { raw: 0, converged: 0 }, nonUnique = [];
const test = (name, fn) => { fn(); passed++; console.log('ok - ' + name); };
const closeTo = (level, tol) => (a, b, what) => {
  if (a === null || b === null) { assert.equal(a, b, what); return; }
  const d = Math.abs(a - b); maxDiff[level] = Math.max(maxDiff[level], d);
  assert.ok(d <= tol * Math.max(1, Math.abs(b)), `${what}: js ${a} vs python (${level}) ${b}`);
};
function sameCheck(js, py, close) {
  assert.equal(js.status, py.status); assert.equal(js.n, py.n); assert.equal(js.n_unknown_position, py.n_unknown_position);
  if (py.status !== 'checked') return;
  assert.equal(js.worst, py.worst, 'worst point'); assert.equal(js.worst_metric, py.worst_metric);
  close(js.rms_fit_m, py.rms_fit_m, 'rms_fit_m');
  assert.equal(js.points.length, py.points.length);
  js.points.forEach((r, i) => {
    assert.equal(r.name, py.points[i].name);
    for (const k of ['fit_residual_m', 'loo_error_m', 'rms_without_m']) close(r[k], py.points[i][k], `${r.name} ${k}`);
  });
}

for (const c of cases) {
  test('point_check equals Python: ' + c.label, () => {
    const js = F.pointCheck(c.points, catalog), known = c.points.filter(p => catalog[p.name] && catalog[p.name].pitch);
    const posed = F.wellPosed(known.map(p => [catalog[p.name].pitch.x, catalog[p.name].pitch.y])), unique = posed && !(c.python.rms_fit_m > 5);
    if (unique) {
      sameCheck(js, c.python, closeTo('raw', RAW_TOL_M));
      sameCheck(js, c.python_converged, closeTo('converged', CONV_TOL_M));
      return;
    }
    for (const py of [c.python, c.python_converged]) {
      assert.equal(js.status, py.status); assert.equal(js.n, py.n); assert.equal(js.worst ?? null, py.worst ?? null, 'worst point');
      if (posed && py.rms_fit_m !== null) assert.ok(js.rms_fit_m <= py.rms_fit_m + 1e-9, `JS fit ${js.rms_fit_m} is not worse than ${py.rms_fit_m}`);
    }
    nonUnique.push(c.label);
  });
  if (c.matrix) test('homography and handedness equal Python: ' + c.label, () => {
    const known = c.points.filter(p => catalog[p.name] && catalog[p.name].pitch);
    const H = F.fit(known.map(p => [p.pixel.x, p.pixel.y]), known.map(p => [catalog[p.name].pitch.x, catalog[p.name].pitch.y]));
    assert.ok(H, 'fit exists');
    const pitch = known.map(p => [catalog[p.name].pitch.x, catalog[p.name].pitch.y]);
    if (!F.wellPosed(pitch) || c.python.rms_fit_m > 5) { assert.equal(c.expect_orientation, null); return; }   // no unique fit
    // Compare the maps where it matters (projected click positions), not raw entries, which have very different scales.
    const close = closeTo('raw', RAW_TOL_M);
    for (const p of known) {
      const a = F.applyH(H, [p.pixel.x, p.pixel.y]), b = F.applyH(c.matrix, [p.pixel.x, p.pixel.y]);
      close(a[0], b[0], 'projected x'); close(a[1], b[1], 'projected y');
    }
    assert.equal(F.orientation(H, known.map(p => [p.pixel.x, p.pixel.y])), c.orientation);
    if (c.expect_orientation !== null) assert.equal(c.orientation, c.expect_orientation, 'mirror check gives the expected verdict');
  });
}

test('every owner corpus frame passes the mirror check and every mirrored copy fails it', () => {
  const corpus = cases.filter(c => c.label.startsWith('corpus') && c.expect_orientation !== null);
  assert.ok(corpus.length >= 20);
  for (const c of corpus) assert.equal(c.orientation, c.expect_orientation, c.label);
});

test('exact data fits exactly and degenerate input gives null', () => {
  const H = [[0.05, 0.01, -3], [0.002, 0.09, -20], [0.00001, 0.0004, 1]];
  const pts = [[100, 200], [900, 210], [1500, 700], [50, 690], [700, 450], [1200, 300]];
  const dst = pts.map(p => F.applyH(H, p));
  const G = F.findHomography(pts, dst);
  pts.forEach((p, i) => { const q = F.applyH(G, p); assert.ok(Math.hypot(q[0] - dst[i][0], q[1] - dst[i][1]) < 1e-5); });   // float32 inputs, like OpenCV
  assert.equal(F.fit(pts.slice(0, 4), [[0, 0], [50, 0], [100, 0], [0, 70]]), null, 'three collinear of four');
  assert.equal(F.fitPossible([[50, 0], [50, 5], [50, 15], [50, 70]]), false, 'one x line');
});

test('projected pitch lines stay on the camera side of the horizon', () => {
  const H = F.findHomography([[300, 250], [1620, 250], [1900, 900], [20, 900]], [[0, 0], [100, 0], [100, 70], [0, 70]]);
  const lines = F.projectSegments(H, [[[50, 0], [50, 70]], [[0, 0], [100, 0]]], 1920, 1080);
  assert.equal(lines.length, 2);
  const mid = lines[0][Math.floor(lines[0].length / 2)];
  assert.ok(Math.abs(mid[0] - 960) < 2, 'halfway line is drawn in the middle');
  const pp = F.pitchToPixel(H, 0, 0, [960, 900]); assert.ok(Math.hypot(pp[0] - 300, pp[1] - 250) < 1e-4);
});

test('ill-posed sets are recognised', () => {
  assert.equal(F.wellPosed([[40, 0], [40, 5], [40, 15], [40, 55], [60, 0]]), false, 'four on one line plus one');
  assert.equal(F.wellPosed([[40, 0], [50, 0], [40, 15], [50, 15]]), true);
});
console.log('compared on status and worst point only (no unique answer): ' + nonUnique.join('; '));
console.log(`${passed} tests passed. Largest JS-Python difference: ${maxDiff.raw.toExponential(2)} m vs checks.py as shipped ` +
  `(tolerance ${RAW_TOL_M}), ${maxDiff.converged.toExponential(2)} m vs the converged refinement (tolerance ${CONV_TOL_M}).`);
