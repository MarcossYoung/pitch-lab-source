// Pitch Lab map: player marks and measurements on a labelled frame, turned into pitch metres through the frame's own fit,
// and the top-down drawing of them. Pure except the two draw functions (node-testable).
// A frame's marks are image pixels, so fixing a click moves the numbers with it. They stay in the browser and are not in the zip.
//   mark = {t: 'A' | 'B' | 'ref' | '?', p: [x, y]}  a person at their feet (see pitch_lab_players.js; 'x' = removed)
//        | {t: 'm', p: [x, y], q: [x, y]}       a measurement between two spots
(function (root) {
  'use strict';
  const Fit = typeof module !== 'undefined' && module.exports ? require('./pitch_lab_fit.js') : root.PitchFit;
  const LENGTH = 100, WIDTH = 70;   // assumed pitch size, the same one the clicked landmarks use
  const ROUGH_M = 15;               // further than this outside the clicked points: the metres are only a rough guide
  const MARGIN_M = 5;               // in-goal and just over touch still count; beyond that it is not a spot on the pitch
  const COLOUR = { A: '#ffd23f', B: '#ff6b9d', ref: '#7ee081', '?': '#c7d0da', m: '#ffffff' };
  const TEXT = { ref: 'R', '?': '?' };

  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  function hull(points) {
    const s = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (s.length < 3) return s;
    const half = list => { const out = []; for (const p of list) { while (out.length > 1 && cross(out[out.length - 2], out[out.length - 1], p) <= 0) out.pop(); out.push(p); } out.pop(); return out; };
    return half(s).concat(half(s.slice().reverse()));
  }
  function toSegment(p, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy, t = l ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l)) : 0;
    return dist(p, [a[0] + t * dx, a[1] + t * dy]);
  }
  // 0 inside the hull, else metres to its nearest edge.
  function outside(poly, p) {
    if (poly.length > 2 && poly.every((a, i) => cross(a, poly[(i + 1) % poly.length], p) >= 0)) return 0;
    return Math.min(...poly.map((a, i) => toSegment(p, a, poly[(i + 1) % poly.length])));
  }

  // A converter for one frame. H: pixel -> pitch matrix; clicked: [{pixel: [x, y], pitch: [x, y]}].
  function view(H, clicked) {
    const poly = hull(clicked.map(c => c.pitch)), side = p => Math.sign(H[2][0] * p[0] + H[2][1] * p[1] + H[2][2]), ground = side(clicked[0].pixel);
    // Pixel -> {x, y, rough} in metres, or null above the horizon or well off the pitch.
    return pixel => {
      if (side(pixel) !== ground) return null;
      const [x, y] = Fit.applyH(H, pixel);
      if (x < -MARGIN_M - 6 || x > LENGTH + MARGIN_M + 6 || y < -MARGIN_M || y > WIDTH + MARGIN_M) return null;
      return { x, y, rough: outside(poly, [x, y]) > ROUGH_M };
    };
  }

  // Everything the screen shows, from the marks: numbered players, gaps between neighbours across the pitch, lines, team shape.
  function measure(toPitch, marks, gapsOn) {
    const players = [], lines = [], teams = {};
    for (const k of marks) {
      if (k.t === 'm') {
        const a = toPitch(k.p), b = toPitch(k.q);
        if (a && b) lines.push({ p: k.p, q: k.q, a, b, metres: dist([a.x, a.y], [b.x, b.y]), rough: a.rough || b.rough });
        continue;
      }
      if (k.t === 'x') continue;
      const at = toPitch(k.p);
      if (!at) continue;
      players.push({ team: k.t, n: players.filter(p => p.team === k.t).length + 1, p: k.p, at, toTry: Math.max(0, Math.min(at.x, LENGTH - at.x)) });
    }
    for (const t of ['A', 'B']) {
      const list = players.filter(p => p.team === t).sort((a, b) => a.at.y - b.at.y);
      if (list.length < 2) continue;
      const gaps = list.slice(1).map((b, i) => {
        const a = list[i];
        return { a, b, metres: dist([a.at.x, a.at.y], [b.at.x, b.at.y]), rough: a.at.rough || b.at.rough };
      });
      const span = key => Math.max(...list.map(p => p.at[key])) - Math.min(...list.map(p => p.at[key]));
      teams[t] = { count: list.length, width: span('y'), depth: span('x'), gaps, widest: gaps.reduce((m, g) => (g.metres > m.metres ? g : m)), rough: list.some(p => p.at.rough) };
    }
    return { players, lines, teams, gapsOn: gapsOn !== false };
  }

  const metres = (v, rough) => (rough ? '~' + Math.round(v) : v.toFixed(1)) + ' m';

  function label(ctx, text, x, y, size, colour) {
    ctx.font = '600 ' + size + 'px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const w = ctx.measureText(text).width + size * 0.6;
    ctx.fillStyle = 'rgba(8,14,22,.82)'; ctx.fillRect(x - w / 2, y - size * 0.68, w, size * 1.36);
    ctx.fillStyle = colour; ctx.fillText(text, x, y);
  }
  function dot(ctx, x, y, r, colour, text) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = colour; ctx.fill(); ctx.lineWidth = r / 4; ctx.strokeStyle = '#0b121b'; ctx.stroke();
    if (text) { ctx.fillStyle = '#0b121b'; ctx.font = '700 ' + r * 1.25 + 'px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y + r * 0.08); }
  }
  // Lines first, then dots, then the metres, so no number is hidden under a line. at(item) maps to canvas coordinates.
  function paint(ctx, m, at, pending, r, size) {
    const tags = [];
    const join = (p, q, colour, text, dashed) => {
      ctx.setLineDash(dashed ? [r, r * 0.7] : []);
      for (const [lw, col] of [[r * 0.55, 'rgba(0,0,0,.6)'], [r * 0.28, colour]]) { ctx.lineWidth = lw; ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
      ctx.setLineDash([]);
      if (dist(p, q) > 2 * r + size * 3) tags.push([text, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, colour]);   // too short: it would hide the players
    };
    for (const t of m.gapsOn ? Object.keys(m.teams) : []) for (const g of m.teams[t].gaps) join(at(g.a, 'player'), at(g.b, 'player'), COLOUR[t], metres(g.metres, g.rough), false);
    for (const l of m.lines) join(at(l, 'p'), at(l, 'q'), COLOUR.m, metres(l.metres, l.rough), true);
    for (const l of m.lines) for (const end of ['p', 'q']) { const [x, y] = at(l, end); dot(ctx, x, y, r * 0.45, COLOUR.m); }
    for (const p of m.players) { const [x, y] = at(p, 'player'); dot(ctx, x, y, r, COLOUR[p.team], TEXT[p.team] || String(p.n)); }
    if (pending) dot(ctx, pending[0], pending[1], r * 0.6, COLOUR.m);
    for (const [text, x, y, colour] of tags) label(ctx, text, x, y, size, colour);
  }
  function drawFrame(ctx, m, scale, pending) {
    ctx.save();
    paint(ctx, m, (item, end) => (end === 'player' ? item.p : item[end]), pending, 9 * scale, 14 * scale);
    ctx.restore();
  }
  // The whole pitch from above, far touchline at the top (as the side-on camera sees it). segments: PitchDraw.SEGMENTS.
  function drawMap(ctx, w, h, m, segments) {
    const pad = 7, k = Math.min(w / (LENGTH + 2 * pad), h / (WIDTH + 2 * pad)), ox = (w - LENGTH * k) / 2, oy = (h - WIDTH * k) / 2;
    const xy = (x, y) => [ox + x * k, oy + y * k];
    ctx.save();
    ctx.fillStyle = '#1f4f27'; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#2c6a30'; ctx.fillRect(ox, oy, LENGTH * k, WIDTH * k);
    for (const [a, b, dashed] of segments) {
      ctx.setLineDash(dashed ? [k * 2.5, k * 2.5] : []); ctx.lineWidth = Math.max(1, k * 0.3); ctx.strokeStyle = 'rgba(244,247,242,.75)';
      ctx.beginPath(); ctx.moveTo(...xy(a[0], a[1])); ctx.lineTo(...xy(b[0], b[1])); ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const [x, text] of [[0, 'try'], [22, '22'], [50, '50'], [78, '22'], [100, 'try']]) label(ctx, text, xy(x, 0)[0], oy - k * 3.5, k * 3.4, '#cfe3cf');
    paint(ctx, m, (item, end) => { const q = end === 'player' ? item.at : end === 'p' ? item.a : item.b; return xy(q.x, q.y); }, null, k * 2.1, k * 3.2);
    ctx.restore();
  }

  const api = { view, measure, metres, drawFrame, drawMap, hull, outside, COLOUR, ROUGH_M };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchMap = api;
})(typeof window !== 'undefined' ? window : globalThis);
