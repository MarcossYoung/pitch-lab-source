// Pitch Lab players: detector output -> boxes, shirt colour -> team, and what goes in players.json.
// usage: node tests/test_pitch_lab_players.cjs
const assert = require('node:assert/strict'), path = require('path');
const P = require(path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static', 'pitch_lab_players.js'));

const lb = P.letterbox(1920, 1080);
assert.deepEqual([lb.dw, lb.dh, lb.left, lb.top], [1280, 720, 0, 8]);
// 5 anchors: a player, the same player again (weaker), a referee, a ball, and one under the threshold
const rows = [[640, 368, 40, 90, .9, 0, 0], [642, 369, 40, 90, .5, 0, 0], [100, 108, 20, 60, .1, .7, 0], [300, 300, 8, 8, 0, 0, .9], [900, 300, 30, 80, .2, .1, 0]];
const out = new Float32Array(7 * rows.length);
rows.forEach((r, i) => r.forEach((v, c) => { out[c * rows.length + i] = v; }));
const found = P.decode(out, rows.length, lb, 1920, 1080);
assert.deepEqual(found.map(d => d.cls), ['player', 'referee']);
assert.deepEqual(found[0].box.map(Math.round), [930, 473, 990, 608]);
assert.deepEqual(P.feet(found[0].box).map(Math.round), [960, 608]);

const teams = { A: { name: 'Sharks', rgb: [140, 190, 230] }, B: { name: ' Sabres\u0007 ', rgb: [235, 235, 235] } };
assert.equal(P.teamOf([130, 180, 220], teams), 'A');
assert.equal(P.teamOf([220, 222, 218], teams), 'B');
assert.equal(P.teamOf([230, 210, 30], teams), '?', 'a yellow referee shirt is neither team');
assert.equal(P.teamOf([1, 2, 3], { A: { rgb: null }, B: { rgb: null } }), '?');
assert.deepEqual(P.median(new Uint8ClampedArray([1, 2, 3, 255, 9, 8, 7, 255, 5, 5, 5, 255])), [5, 5, 5]);

const det = (t, extra) => Object.assign({ t, auto: 'A', p: [10, 20], box: [5, 5, 15, 20], rgb: [140, 190, 230], conf: 0.81234, cls: 'player' }, extra);
const frame = { frameId: 'f1', reviewed: false, detection: { offPitch: 2 },
  marks: [det('A'), det('B', { set: true }), det('A', { set: true }), det('x', { set: true }), { t: 'ref', p: [50, 60] }, { t: 'm', p: [0, 0], q: [1, 1] }] };
let j = P.buildPlayers([frame], teams);
assert.deepEqual(j.frames[0].players.map(p => [p.source, p.team, p.review]),
  [['detected', 'A', 'unreviewed'], ['detected', 'B', 'changed'], ['detected', 'A', 'confirmed'], ['detected', null, 'removed'], ['manual', 'referee', 'added']]);
assert.equal(j.teams.B.name, 'Sabres');
assert.equal(j.frames[0].players[0].confidence, 0.812);
j = P.buildPlayers([Object.assign({}, frame, { reviewed: true })], teams);
assert.equal(j.frames[0].players[0].review, 'confirmed', 'the contributor pressed "Players are right"');
assert.equal(P.buildPlayers([{ frameId: 'f2', marks: [{ t: 'm', p: [0, 0], q: [1, 1] }] }], teams), null, 'nobody marked: no players.json');
assert.equal(P.buildPlayers([{ frameId: 'f2', marks: [{ t: 'A', p: [1, 1] }] }], teams).model, null);

// re-sorting never overrides a choice the contributor made, or a checked frame
const f = { marks: [det('?'), det('B', { set: true })] };
P.sortTeams(f, teams);
assert.deepEqual(f.marks.map(m => m.t), ['A', 'B']);
const checked = { reviewed: true, marks: [det('?')] };
P.sortTeams(checked, teams);
assert.equal(checked.marks[0].t, '?');
console.log('pitch lab player checks passed');
