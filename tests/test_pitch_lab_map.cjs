// Pitch Lab map: pixels -> metres through a known camera, gaps and team shape. usage: node tests/test_pitch_lab_map.cjs
const assert = require('node:assert/strict'), path = require('path');
const dir = path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static');
const Fit = require(path.join(dir, 'pitch_lab_fit.js')), Map_ = require(path.join(dir, 'pitch_lab_map.js'));

const corners = [[0, 0], [100, 0], [100, 70], [0, 70]], image = [[160, 190], [1120, 190], [1420, 690], [-140, 690]];
const G = Fit.findHomography(corners, image), H = Fit.findHomography(image, corners);
const px = (x, y) => Fit.applyH(G, [x, y]);
const clicked = [[50, 0], [78, 0], [78, 55], [50, 55]].map(p => ({ pitch: p, pixel: px(...p) }));
const toPitch = Map_.view(H, clicked);
const near = (a, b, tol = 0.05) => assert.ok(Math.abs(a - b) < tol, a + ' != ' + b);

const at = toPitch(px(60, 20));
near(at.x, 60); near(at.y, 20); assert.equal(at.rough, false);
assert.equal(toPitch(px(5, 20)).rough, true, 'far from every clicked point');
assert.equal(toPitch([640, 10]), null, 'sky is not on the pitch');

const marks = [{ t: 'A', p: px(60, 40) }, { t: 'A', p: px(60, 10) }, { t: 'A', p: px(63, 22) }, { t: 'B', p: px(70, 30) },
  { t: 'm', p: px(55, 20), q: px(55, 45) }, { t: 'B', p: [640, 10] }];
const m = Map_.measure(toPitch, marks);
assert.equal(m.players.length, 4, 'the off-pitch mark is dropped');
assert.deepEqual(m.players.map(p => p.team + p.n), ['A1', 'A2', 'A3', 'B1'], 'numbered in the order clicked');
near(m.players[0].toTry, 40);
assert.deepEqual(m.teams.A.gaps.map(g => g.a.n + '-' + g.b.n), ['2-3', '3-1'], 'neighbours across the pitch, not click order');
near(m.teams.A.width, 30); near(m.teams.A.depth, 3);
near(m.teams.A.widest.metres, Math.hypot(3, 18));
assert.equal(m.teams.B, undefined, 'one player has no shape');
near(m.lines[0].metres, 25);
assert.equal(Map_.metres(12.34, false), '12.3 m'); assert.equal(Map_.metres(12.34, true), '~12 m');
// A real camera (hand-clicked frame, horizon below the top of the picture): the lines must still project.
const real = [[[528, 334.8], [50, 0]], [[618, 1028.4], [50, 70]], [[1555.2, 945.6], [60, 70]], [[1165.2, 612], [60, 55]], [[217.2, 387.6], [40, 15]]];
const R = Fit.findHomography(real.map(c => c[0]), real.map(c => c[1]));
assert.ok(R[2][0] * 960 + R[2][1] * 800 + R[2][2] < 0, 'this camera has negative w on the ground');
const halfway = Fit.projectSegments(R, [[[50, 0], [50, 70]]], 1920, 1080, 80);
assert.equal(halfway.length, 1);
near(halfway[0][0][0], 528, 10); near(halfway[0][0][1], 334.8, 10);
const post = Fit.pitchToPixel(R, 60, 55, real[0][0]);
near(post[0], 1165.2, 10); near(post[1], 612, 10);
console.log('pitch lab map checks passed');
