// Pitch Lab players: the detector's raw output -> boxes, shirt colours -> teams, and the player labels that go in the zip.
// Pure (no DOM), node-testable.
//   player mark = {t: 'A' | 'B' | 'ref' | '?' | 'x', p: [feet x, feet y], box?: [x0, y0, x1, y1], rgb?, conf?, cls?,
//                  auto?: the team the shirt colour suggested, set?: true once the contributor chose it themself}
(function (root) {
  'use strict';
  const MODEL = { name: 'e1-v8s-1280-fp16', file: 'players_1280_fp16.onnx', width: 1280, height: 736, conf: 0.25, iou: 0.6 };
  const CLASSES = ['player', 'referee', 'ball'];
  const FAR = 45, CLOSE = 6;   // Lab colour distance: further than FAR from both teams, or this close to a tie = unsure

  // The same letterbox the model was checked with: scale to fit, centre, grey bars.
  function letterbox(w, h) {
    const scale = Math.min(MODEL.width / w, MODEL.height / h), dw = Math.round(w * scale), dh = Math.round(h * scale);
    return { scale, dw, dh, left: Math.floor((MODEL.width - dw) / 2), top: Math.floor((MODEL.height - dh) / 2) };
  }
  function iou(a, b) {
    const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), i = w * h;
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i || 1);
  }
  // out: Float32Array of shape [4 + classes, anchors]. Returns people (the ball is left out) in image pixels, best first.
  function decode(out, anchors, lb, width, height) {
    const found = [];
    for (let i = 0; i < anchors; i++) {
      let cls = 0, conf = out[4 * anchors + i];
      for (let c = 1; c < CLASSES.length; c++) if (out[(4 + c) * anchors + i] > conf) { conf = out[(4 + c) * anchors + i]; cls = c; }
      if (!(conf > MODEL.conf) || CLASSES[cls] === 'ball') continue;
      const cx = out[i], cy = out[anchors + i], w = out[2 * anchors + i], h = out[3 * anchors + i];
      const X = v => Math.max(0, Math.min(width - 1, (v - lb.left) / lb.scale)), Y = v => Math.max(0, Math.min(height - 1, (v - lb.top) / lb.scale));
      found.push({ box: [X(cx - w / 2), Y(cy - h / 2), X(cx + w / 2), Y(cy + h / 2)], conf, cls: CLASSES[cls] });
    }
    found.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const d of found) if (kept.every(k => iou(k.box, d.box) < MODEL.iou)) kept.push(d);
    return kept;
  }
  const feet = box => [(box[0] + box[2]) / 2, box[3]];
  // The middle of the upper body, where the shirt is.
  const torso = box => [box[0] + (box[2] - box[0]) * 0.3, box[1] + (box[3] - box[1]) * 0.22, box[0] + (box[2] - box[0]) * 0.7, box[1] + (box[3] - box[1]) * 0.48];
  // Median colour of RGBA pixel data.
  function median(rgba) {
    const ch = [[], [], []];
    for (let i = 0; i + 3 < rgba.length; i += 4) for (let c = 0; c < 3; c++) ch[c].push(rgba[i + c]);
    return ch.map(v => (v.length ? v.sort((a, b) => a - b)[v.length >> 1] : 0));
  }
  function lab(rgb) {
    const [r, g, b] = rgb.map(v => { const s = v / 255; return s > 0.04045 ? Math.pow((s + 0.055) / 1.055, 2.4) : s / 12.92; });
    const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const x = f((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047), y = f(r * 0.2126 + g * 0.7152 + b * 0.0722), z = f((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883);
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
  }
  const distance = (a, b) => { const p = lab(a), q = lab(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); };
  // 'A', 'B' or '?' from the shirt colour. The model's own referee guess is too often wrong to use.
  function teamOf(rgb, teams) {
    if (!rgb || !teams.A.rgb || !teams.B.rgb) return '?';
    const a = distance(rgb, teams.A.rgb), b = distance(rgb, teams.B.rgb);
    if (Math.min(a, b) > FAR || Math.abs(a - b) < CLOSE) return '?';
    return a < b ? 'A' : 'B';
  }
  // Re-sort the detected players the contributor has not set themself. A confirmed frame is never touched.
  function sortTeams(frame, teams) {
    if (frame.reviewed) return;
    for (const m of frame.marks || []) if (m.t !== 'm' && m.box && !m.set) m.t = m.auto = teamOf(m.rgb, teams);
  }
  // confirmed / changed / removed / added come from the contributor; 'unreviewed' is model output nobody has checked.
  function reviewOf(mark, reviewed) {
    if (!mark.box) return 'added';
    if (mark.t === 'x') return 'removed';
    if (mark.set) return mark.t === mark.auto ? 'confirmed' : 'changed';
    return reviewed ? 'confirmed' : 'unreviewed';
  }
  const round = v => Math.round(v * 10) / 10;
  // players.json for the ticked frames [{frameId, marks, reviewed, detection}], or null when nobody was marked.
  function buildPlayers(frames, teams) {
    const out = frames.map(f => ({
      frame_id: f.frameId, reviewed: !!f.reviewed, detection: f.detection ? { off_pitch_dropped: f.detection.offPitch } : null,
      players: (f.marks || []).filter(m => m.t !== 'm').map(m => ({
        source: m.box ? 'detected' : 'manual', team: m.t === 'x' || m.t === '?' ? null : m.t === 'ref' ? 'referee' : m.t,
        suggested_team: m.auto === 'A' || m.auto === 'B' ? m.auto : null, review: reviewOf(m, f.reviewed),
        feet: { x: round(m.p[0]), y: round(m.p[1]) }, box: m.box ? m.box.map(round) : null,
        confidence: m.box ? Math.round(m.conf * 1000) / 1000 : null, model_class: m.box ? m.cls : null
      }))
    })).filter(f => f.players.length || f.detection || f.reviewed);
    if (!out.length) return null;
    const team = t => ({ name: String(teams[t].name || '').replace(/[\x00-\x1f\x7f]/g, '').trim().slice(0, 60), shirt_rgb: teams[t].rgb || null });
    return { schema: 'players-v1', model: frames.some(f => f.detection) ? { name: MODEL.name, confidence_threshold: MODEL.conf, nms_iou: MODEL.iou } : null,
      teams: { A: team('A'), B: team('B') }, frames: out };
  }

  const api = { MODEL, letterbox, iou, decode, feet, torso, median, distance, teamOf, sortTeams, reviewOf, buildPlayers };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchPlayers = api;
})(typeof window !== 'undefined' ? window : globalThis);
