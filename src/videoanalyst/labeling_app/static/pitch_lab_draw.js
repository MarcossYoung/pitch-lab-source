// Pitch Lab drawing: the painted-line layout, a drawn pitch seen through a known camera (Welcome illustration and the
// practice frame: no real people), and the cyan overlay of every painted line from a frame's own fit.
(function (root) {
  'use strict';
  const Fit = root.PitchFit;
  const X_M = [0, 5, 22, 40, 50, 60, 78, 95, 100], Y_M = [0, 5, 15, 55, 65, 70];       // pitch_geometry X_LINES / Y_LINES
  const X_DASHED = [false, true, false, true, false, true, false, true, false], Y_DASHED = [false, true, true, true, true, false];
  // [[x1, y1], [x2, y2], dashed] in pitch metres: lines across (x fixed) then lines along (y fixed).
  const SEGMENTS = X_M.map((x, i) => [[x, 0], [x, 70], X_DASHED[i]]).concat(Y_M.map((y, i) => [[0, y], [100, y], Y_DASHED[i]]));
  const POST_Y = [32.2, 37.8];

  // A side-on camera: pitch corners (0,0) (100,0) (100,70) (0,70) -> image fractions. Returns pitch -> pixel matrix.
  function demoCamera(w, h) {
    const img = [[0.17 * w, 0.30 * h], [0.83 * w, 0.30 * h], [1.18 * w, 0.98 * h], [-0.18 * w, 0.98 * h]];
    return Fit.findHomography([[0, 0], [100, 0], [100, 70], [0, 70]], img);
  }
  const toPixel = (G, x, y) => Fit.applyH(G, [x, y]);
  // Grass, stripes, painted lines and posts through pitch -> pixel matrix G. seed varies the grass texture.
  function paintPitch(ctx, w, h, G, seed) {
    const sky = ctx.createLinearGradient(0, 0, 0, h * 0.3); sky.addColorStop(0, '#5b7088'); sky.addColorStop(1, '#2f3d2f');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, w, h);
    const quad = (pts, colour) => { ctx.fillStyle = colour; ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); ctx.fill(); };
    quad([[-20, -12], [120, -12], [120, 82], [-20, 82]].map(p => toPixel(G, p[0], p[1])), '#2f6e33');
    for (let i = 0; i < 14; i++) {   // mowing stripes
      const x0 = -20 + i * 10, x1 = x0 + 10;
      quad([[x0, -12], [x1, -12], [x1, 82], [x0, 82]].map(p => toPixel(G, p[0], p[1])), i % 2 ? '#357a38' : '#2c6a30');
    }
    let s = (seed >>> 0) || 7;   // speckle so the frame is not perfectly flat (the frame picker wants some sharpness)
    const rand = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
    for (let i = 0; i < w * h / 180; i++) { ctx.fillStyle = rand() < 0.5 ? 'rgba(0,0,0,0.12)' : 'rgba(255,255,255,0.07)'; ctx.fillRect(rand() * w, h * 0.25 + rand() * h * 0.75, 2, 2); }
    ctx.strokeStyle = '#f4f7f2'; ctx.lineCap = 'butt';
    const width = Math.max(1.5, w / 640);
    for (const [a, b, dashed] of SEGMENTS) {
      const n = dashed ? 34 : 1;
      for (let k = 0; k < n; k++) {
        if (dashed && k % 2) continue;
        const p = toPixel(G, a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n), q = toPixel(G, a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n);
        ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      }
    }
    for (const x of [0, 100]) for (const y of POST_Y) {   // goal posts: white uprights from the base
      const base = toPixel(G, x, y), up = h * 0.16 * (base[1] / h);
      ctx.lineWidth = width * 1.6; ctx.beginPath(); ctx.moveTo(base[0], base[1]); ctx.lineTo(base[0], base[1] - up); ctx.stroke();
    }
  }
  // Thin cyan lines for every painted line, from pixel -> pitch matrix H. Drawn over the image only.
  function drawOverlay(ctx, H, w, h, scale) {
    const k = scale || 1;
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip();
    for (const line of Fit.projectSegments(H, SEGMENTS.map(s => [s[0], s[1]]), w, h, 80)) {
      for (const [lw, col] of [[3.2 * k, 'rgba(0,0,0,.55)'], [1.6 * k, '#33e6ff']]) {
        ctx.lineWidth = lw; ctx.strokeStyle = col; ctx.beginPath();
        line.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke();
      }
    }
    ctx.restore();
  }
  root.PitchDraw = { SEGMENTS, demoCamera, paintPitch, drawOverlay };
})(window);
