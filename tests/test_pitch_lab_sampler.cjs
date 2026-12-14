// Dependency-free tests for the Pitch Lab frame picker (static/sampler.js), on synthetic thumbnails.
// Run: node tests/test_pitch_lab_sampler.cjs
const path = require('path');
const assert = require('node:assert/strict');
const S = require(path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static', 'sampler.js'));
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok - ' + name); };

const W = S.DEFAULTS.thumbWidth, H = S.DEFAULTS.thumbHeight;
function lcg(seed) { let a = seed >>> 0; return () => { a = (Math.imul(a, 1664525) + 1013904223) >>> 0; return a / 4294967296; }; }

// Thumbnail builder: fn(x, y) -> [r, g, b]; optional per-pixel noise amplitude (+-noise on every channel).
function image(fn, noise, seed) {
  const rand = lcg(seed || 1), out = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = fn(x, y), n = noise ? (rand() * 2 - 1) * noise : 0, i = (y * W + x) * 4;
    out[i] = c[0] + n; out[i + 1] = c[1] + n; out[i + 2] = c[2] + n; out[i + 3] = 255;
  }
  return out;
}
const features = img => S.thumbFeatures(img, W, H);
const GRASS = [40, 120, 40];
// Sharp grass with a white line and a shirt-coloured patch; the grass shade and patch colour make the colour histogram differ.
const sharpGrass = (grass, patch, seed) => image((x, y) => (y === 45 ? [235, 235, 235] : x > 20 && x < 40 && y > 30 && y < 50 ? patch : grass), 25, seed);

test('sharp green frame is usable', () => {
  const r = S.usable(features(sharpGrass(GRASS, [200, 40, 40], 1)));
  assert.deepEqual(r.reasons, []);
  assert.equal(r.ok, true);
});

test('blurry (flat) green frame is rejected as blurry', () => {
  const f = features(image(() => GRASS));
  assert.ok(f.greenFraction > 0.95);
  const r = S.usable(f);
  assert.equal(r.ok, false);
  assert.ok(r.reasons.some(m => /blurry/i.test(m)), r.reasons.join());
});

test('dark frame is rejected as dark', () => {
  const r = S.usable(features(image(() => [5, 15, 5], 3, 2)));
  assert.equal(r.ok, false);
  assert.ok(r.reasons.some(m => /dark/i.test(m)));
});

test('washed-out frame is rejected as bright', () => {
  const r = S.usable(features(image(() => [250, 250, 250], 4, 3)));
  assert.ok(r.reasons.some(m => /bright/i.test(m)));
});

test('sharp frame without grass is rejected for grass only', () => {
  const r = S.usable(features(image(() => [40, 70, 160], 25, 4)));
  assert.equal(r.ok, false);
  assert.deepEqual(r.reasons.length, 1);
  assert.ok(/grass/i.test(r.reasons[0]));
});

test('banner strip along the bottom is flagged as graphics', () => {
  const f = features(image((x, y) => (y >= 81 ? [200, 30, 30] : GRASS), 25, 5));
  const r = S.usable(f);
  assert.ok(f.graphicsScore > S.DEFAULTS.maxGraphics, 'score ' + f.graphicsScore);
  assert.ok(r.reasons.some(m => /scoreboard|banner|graphics/i.test(m)));
});

test('replay wipe over half the frame is flagged as graphics', () => {
  const f = features(image(x => (x < 80 ? [30, 60, 200] : GRASS)));
  assert.ok(f.graphicsScore > S.DEFAULTS.maxGraphics, 'score ' + f.graphicsScore);
});

test('plain sharp grass has no graphics score and a normalised histogram', () => {
  const f = features(sharpGrass(GRASS, [200, 40, 40], 7));
  assert.equal(f.graphicsScore, 0);
  assert.equal(f.colorHistogram.length, 64);
  assert.ok(Math.abs(f.colorHistogram.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(f.exposure > 0.2 && f.exposure < 0.6);
});

test('candidateTimes is deterministic, in bounds and strictly increasing', () => {
  const a = S.candidateTimes(3600, {}, 42), b = S.candidateTimes(3600, {}, 42), c = S.candidateTimes(3600, {}, 43);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
  assert.equal(a.length, S.DEFAULTS.candidateCount);
  assert.ok(a[0] >= 3600 * 0.03 && a[a.length - 1] <= 3600 * 0.97);
  for (let i = 1; i < a.length; i++) assert.ok(a[i] > a[i - 1]);
  assert.deepEqual(S.candidateTimes(0, {}, 1), []);
});

// 120 candidates over a 1 h match: six grass/shirt palettes in blocks of 10 (so the first 12 candidates see only two),
// with every 7th candidate dark and every 11th blurry.
const PALETTES = [[[40, 120, 40], [200, 40, 40]], [[90, 150, 60], [40, 60, 200]], [[40, 110, 130], [240, 220, 40]],
  [[110, 160, 50], [250, 250, 250]], [[30, 90, 30], [230, 120, 20]], [[70, 140, 100], [150, 40, 160]]];
const times = S.candidateTimes(3600, {}, 7);
const candidates = times.map((time, i) => {
  const [grass, patch] = PALETTES[Math.floor(i / 10) % PALETTES.length];
  const img = i % 7 === 3 ? image(() => [5, 15, 5], 3, i) : i % 11 === 5 ? image(() => grass) : sharpGrass(grass, patch, i + 100);
  return { time, features: features(img) };
});
const meanColourDistance = picks => {
  let sum = 0, n = 0;
  for (let i = 0; i < picks.length; i++) for (let j = i + 1; j < picks.length; j++, n++)
    sum += Math.sqrt(picks[i].features.colorHistogram.reduce((a, v, k) => a + (v - picks[j].features.colorHistogram[k]) ** 2, 0));
  return sum / n;
};

test('chooseFrames returns exactly pick usable frames, sorted, with the minimum gap', () => {
  const r = S.chooseFrames(candidates);
  assert.equal(r.picked.length, 12);
  assert.equal(r.relaxed, false);
  assert.ok(r.rejectedCount > 0);
  for (let i = 1; i < r.picked.length; i++) assert.ok(r.picked[i].time - r.picked[i - 1].time >= r.settings.minGapSeconds);
  for (const p of r.picked) { assert.ok(S.usable(p.features).ok); assert.ok(p.reasonPicked.length > 0); }
  assert.equal(r.settings.pick, 12);
});

test('chooseFrames is deterministic', () => {
  assert.deepEqual(S.chooseFrames(candidates), S.chooseFrames(candidates.slice().reverse()));
  assert.deepEqual(S.chooseFrames(candidates), S.chooseFrames(candidates));
});

test('chosen frames are more spread out in time and colour than the first 12 usable candidates', () => {
  const picked = S.chooseFrames(candidates).picked;
  const baseline = candidates.filter(c => S.usable(c.features).ok).slice(0, 12);
  const range = a => a[a.length - 1].time - a[0].time;
  assert.ok(range(picked) > 2 * range(baseline), range(picked) + ' vs ' + range(baseline));
  assert.ok(meanColourDistance(picked) > meanColourDistance(baseline), meanColourDistance(picked) + ' vs ' + meanColourDistance(baseline));
});

test('relaxation: borderline frames are accepted in steps and reported', () => {
  const good = { sharpness: 100, greenFraction: 0.6, exposure: 0.4, darkFraction: 0, brightFraction: 0, graphicsScore: 0 };
  const hist = i => Array.from({ length: 64 }, (_, k) => (k === i % 64 ? 1 : 0));
  const mk = (i, f) => ({ time: 100 + i * 60, features: Object.assign({}, f, { colorHistogram: hist(i) }) });
  const borderline = Object.assign({}, good, { sharpness: 26, greenFraction: 0.22 });   // fails strict, passes at factor 0.8
  const cands = [mk(0, good), mk(1, good)].concat(Array.from({ length: 13 }, (_, i) => mk(i + 2, borderline)));
  const r = S.chooseFrames(cands);
  assert.equal(r.picked.length, 12);
  assert.equal(r.relaxed, true);
  assert.equal(r.relaxFactor, 0.8);
  assert.equal(r.rejectedCount, 0);
});

test('relaxation: when too few frames are usable at any level, all usable ones are returned', () => {
  const good = { sharpness: 100, greenFraction: 0.6, exposure: 0.4, darkFraction: 0, brightFraction: 0, graphicsScore: 0 };
  const bad = Object.assign({}, good, { sharpness: 0, greenFraction: 0 });
  const mk = (i, f) => ({ time: 100 + i * 60, features: Object.assign({}, f, { colorHistogram: Array(64).fill(1 / 64) }) });
  const cands = Array.from({ length: 5 }, (_, i) => mk(i, good)).concat(Array.from({ length: 10 }, (_, i) => mk(i + 5, bad)));
  const r = S.chooseFrames(cands);
  assert.equal(r.picked.length, 5);
  assert.equal(r.relaxed, true);
  assert.equal(r.rejectedCount, 10);
  assert.deepEqual(S.chooseFrames([]).picked, []);
});

test('gap relaxation: crowded candidates still give pick frames and report relaxed', () => {
  const good = { sharpness: 100, greenFraction: 0.6, exposure: 0.4, darkFraction: 0, brightFraction: 0, graphicsScore: 0 };
  const cands = Array.from({ length: 14 }, (_, i) => ({ time: 100 + i * 5, features: Object.assign({}, good, { colorHistogram: Array(64).fill(1 / 64) }) }));
  const r = S.chooseFrames(cands);   // 65 s of footage cannot hold 12 frames 20 s apart
  assert.equal(r.picked.length, 12);
  assert.equal(r.relaxed, true);
  assert.equal(r.relaxFactor, 1);
});

test('swapCandidate never returns an already-picked time and keeps the gap when it can', () => {
  const r = S.chooseFrames(candidates), used = new Set(r.picked.map(p => p.time));
  r.picked.forEach((_, idx) => {
    const swap = S.swapCandidate(r, candidates, idx);
    assert.ok(swap, 'a replacement exists for pick ' + idx);
    assert.ok(!used.has(swap.time));
    assert.ok(S.usable(swap.features).ok);
    const others = r.picked.filter((_, i) => i !== idx);
    assert.ok(others.every(p => Math.abs(p.time - swap.time) >= r.settings.minGapSeconds));
  });
});

test('swapCandidate returns null when no unused usable candidate is left', () => {
  const r = S.chooseFrames(candidates);
  const onlyPicked = candidates.filter(c => r.picked.some(p => p.time === c.time));
  assert.equal(S.swapCandidate(r, onlyPicked, 0), null);
});

console.log('pitch lab sampler tests passed (' + passed + ')');
