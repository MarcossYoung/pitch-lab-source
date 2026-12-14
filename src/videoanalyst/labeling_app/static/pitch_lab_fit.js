// Pitch Lab: homography fit and click-consistency check, ported from labeling_app/checks.py (no DOM, node-testable).
// The fit follows cv2.findHomography(src, dst, method=0): OpenCV's normalised DLT (smallest eigenvector of LtL), then a
// Levenberg-Marquardt refinement of the reprojection error in destination (pitch) space when there are more than 4 points.
// Proven equal to the Python numbers by tests/test_pitch_lab_fit.cjs on fixtures made by tests/fixtures/pitch_lab/make_fit_fixtures.py.
(function (root) {
  'use strict';
  const MIN_POINTS = 4;

  // ---- small linear algebra
  // Eigen-decomposition of a symmetric matrix (cyclic Jacobi). Returns {values, vectors} with vectors[k] the k-th eigenvector.
  function jacobiEigen(a) {
    const n = a.length, A = a.map(r => r.slice()), V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-30) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {   // A = J^T A J
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    return { values: A.map((r, i) => r[i]), vectors: A.map((_, k) => V.map(r => r[k])) };
  }
  function mul3(a, b) { return a.map(r => [0, 1, 2].map(j => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j])); }
  function det3(m) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  }
  function invert3(m) {
    const d = det3(m);
    if (!d || !isFinite(d)) return null;
    const c = (r1, c1, r2, c2) => m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
    const inv = [[c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)], [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)], [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)]];
    return inv.map(r => r.map(v => v / d));
  }
  // Solve the small dense system A x = b (Gaussian elimination with partial pivoting); null when singular.
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      if (Math.abs(M[piv][col]) < 1e-300) return null;
      [M[col], M[piv]] = [M[piv], M[col]];
      for (let r = col + 1; r < n; r++) { const f = M[r][col] / M[col][col]; for (let k = col; k <= n; k++) M[r][k] -= f * M[col][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }

  // ---- homography
  function applyH(H, p) {
    const w = H[2][0] * p[0] + H[2][1] * p[1] + H[2][2];
    return [(H[0][0] * p[0] + H[0][1] * p[1] + H[0][2]) / w, (H[1][0] * p[0] + H[1][1] * p[1] + H[1][2]) / w];
  }
  // OpenCV's normalised DLT (HomographyEstimatorCallback::runKernel). src/dst: [[x, y], ...].
  function dlt(src, dst) {
    const n = src.length, cM = [0, 0], cm = [0, 0], sM = [0, 0], sm = [0, 0];
    for (let i = 0; i < n; i++) { cM[0] += src[i][0]; cM[1] += src[i][1]; cm[0] += dst[i][0]; cm[1] += dst[i][1]; }
    for (const c of [cM, cm]) { c[0] /= n; c[1] /= n; }
    for (let i = 0; i < n; i++) {
      sm[0] += Math.abs(dst[i][0] - cm[0]); sm[1] += Math.abs(dst[i][1] - cm[1]);
      sM[0] += Math.abs(src[i][0] - cM[0]); sM[1] += Math.abs(src[i][1] - cM[1]);
    }
    if (Math.abs(sm[0]) < 2.2e-16 || Math.abs(sm[1]) < 2.2e-16 || Math.abs(sM[0]) < 2.2e-16 || Math.abs(sM[1]) < 2.2e-16) return null;
    sm[0] = n / sm[0]; sm[1] = n / sm[1]; sM[0] = n / sM[0]; sM[1] = n / sM[1];
    const invHnorm = [[1 / sm[0], 0, cm[0]], [0, 1 / sm[1], cm[1]], [0, 0, 1]];
    const Hnorm2 = [[sM[0], 0, -cM[0] * sM[0]], [0, sM[1], -cM[1] * sM[1]], [0, 0, 1]];
    const LtL = Array.from({ length: 9 }, () => new Array(9).fill(0));
    for (let i = 0; i < n; i++) {
      const x = (dst[i][0] - cm[0]) * sm[0], y = (dst[i][1] - cm[1]) * sm[1];
      const X = (src[i][0] - cM[0]) * sM[0], Y = (src[i][1] - cM[1]) * sM[1];
      const Lx = [X, Y, 1, 0, 0, 0, -x * X, -x * Y, -x], Ly = [0, 0, 0, X, Y, 1, -y * X, -y * Y, -y];
      for (let j = 0; j < 9; j++) for (let k = j; k < 9; k++) LtL[j][k] += Lx[j] * Lx[k] + Ly[j] * Ly[k];
    }
    for (let j = 0; j < 9; j++) for (let k = 0; k < j; k++) LtL[j][k] = LtL[k][j];
    const eig = jacobiEigen(LtL);
    let best = 0;
    for (let k = 1; k < 9; k++) if (eig.values[k] < eig.values[best]) best = k;
    const h = eig.vectors[best], H0 = [h.slice(0, 3), h.slice(3, 6), h.slice(6, 9)];
    const H = mul3(mul3(invHnorm, H0), Hnorm2);
    if (!H[2][2]) return null;
    return H.map(r => r.map(v => v / H[2][2]));
  }
  // Residuals r = H(src) - dst and Jacobian J over the 8 free entries (h33 = 1): OpenCV's HomographyRefineCallback::compute.
  function residuals(h, src, dst) {
    const J = [], r = [];
    for (let i = 0; i < src.length; i++) {
      const X = src[i][0], Y = src[i][1], ww = h[6] * X + h[7] * Y + 1, w = Math.abs(ww) > 2.220446049250313e-16 ? 1 / ww : 0;
      const xi = (h[0] * X + h[1] * Y + h[2]) * w, yi = (h[3] * X + h[4] * Y + h[5]) * w;
      r.push(xi - dst[i][0], yi - dst[i][1]);
      J.push([X * w, Y * w, w, 0, 0, 0, -X * w * xi, -Y * w * xi], [0, 0, 0, X * w, Y * w, w, -X * w * yi, -Y * w * yi]);
    }
    return { r, J, S: r.reduce((s, v) => s + v * v, 0) };
  }
  // Levenberg-Marquardt on the 8 free entries, run to convergence: the exact least-squares optimum that OpenCV approaches.
  // (OpenCV 5's LevMarq stops after 10 iterations, a hair short of it: about 1e-5 m on real clicks. The fixtures test
  // proves both: equal to checks.py within 1 mm, and equal to checks.py-with-converged-refinement within 1e-7 m.)
  function refine(H, src, dst) {
    let h = [H[0][0], H[0][1], H[0][2], H[1][0], H[1][1], H[1][2], H[2][0], H[2][1]], cur = residuals(h, src, dst), lambda = 1e-3;
    for (let it = 0; it < 200; it++) {
      const A = Array.from({ length: 8 }, () => new Array(8).fill(0)), v = new Array(8).fill(0);
      cur.J.forEach((row, k) => { for (let a = 0; a < 8; a++) { v[a] += row[a] * cur.r[k]; for (let b = 0; b < 8; b++) A[a][b] += row[a] * row[b]; } });
      let improved = false;
      for (let tries = 0; tries < 40 && !improved; tries++) {
        const step = solve(A.map((r, a) => r.map((val, b) => (a === b ? val * (1 + lambda) + 1e-300 : val))), v.map(val => -val));
        if (!step) { lambda *= 10; continue; }
        const next = h.map((val, k) => val + step[k]), trial = residuals(next, src, dst);
        if (isFinite(trial.S) && trial.S <= cur.S) {
          const tiny = step.every((s, k) => Math.abs(s) <= 1e-14 * Math.max(1e-6, Math.abs(h[k])));
          const flat = cur.S - trial.S <= 1e-16 * cur.S;
          h = next; cur = trial; lambda = Math.max(lambda / 10, 1e-12); improved = true;
          if (tiny || flat) return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
        } else lambda *= 10;
      }
      if (!improved) break;
    }
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }
  // Similarity that moves the points' centroid to 0 and their mean distance to sqrt(2) (one scale for both axes).
  function normaliser(pts) {
    const n = pts.length, c = [0, 1].map(k => pts.reduce((s, p) => s + p[k], 0) / n);
    const d = pts.reduce((s, p) => s + Math.hypot(p[0] - c[0], p[1] - c[1]), 0) / n, s = d > 0 ? Math.SQRT2 / d : 1;
    return [[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]];
  }
  // cv2.findHomography(src, dst, 0) followed by the H / H[2][2] of calibration.compute_homographies. Null when degenerate.
  function findHomography(src, dst) {
    if (src.length < 4 || src.length !== dst.length) return null;
    const f32 = pts => pts.map(p => [Math.fround(p[0]), Math.fround(p[1])]);   // like OpenCV, fit float32 copies
    src = f32(src); dst = f32(dst);
    let H = dlt(src, dst);
    if (!H) return null;
    if (src.length > 4) {
      // Refine in normalised coordinates (pixel entries are ~1e3 times pitch ones, which starves LM of precision). The
      // destination scale is isotropic, so the minimiser of the pitch-space error is unchanged.
      const Ts = normaliser(src), Td = normaliser(dst), TdInv = invert3(Td), TsInv = invert3(Ts);
      const apply = (T, pts) => pts.map(p => applyH(T, p));
      let Hn = mul3(mul3(Td, H), TsInv);
      Hn = refine(Hn.map(r => r.map(v => v / Hn[2][2])), apply(Ts, src), apply(Td, dst));
      H = mul3(mul3(TdInv, Hn), Ts);
    }
    const out = H.map(r => r.map(v => v / H[2][2]));
    return out.every(r => r.every(isFinite)) ? out : null;
  }

  // ---- checks.py port
  const collinear = (a, b, c) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-9;
  // At least 2 distinct x lines and 2 distinct y lines, and no three collinear among exactly four points.
  function fitPossible(pitch) {
    if (new Set(pitch.map(p => p[0])).size < 2 || new Set(pitch.map(p => p[1])).size < 2) return false;
    if (pitch.length === 4) {
      for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) for (let k = j + 1; k < 4; k++) if (collinear(pitch[i], pitch[j], pitch[k])) return false;
    }
    return true;
  }
  // Stricter than fitPossible (page-side only): some four of the points have no three on one line, so the homography is
  // pinned down. Four clicks on one line plus one elsewhere pass fitPossible but leave the fit arbitrary.
  function wellPosed(pitch) {
    const n = pitch.length;
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) for (let c = b + 1; c < n; c++) {
      if (collinear(pitch[a], pitch[b], pitch[c])) continue;
      for (let d = c + 1; d < n; d++) {
        const q = [pitch[a], pitch[b], pitch[c], pitch[d]];
        if (!collinear(q[0], q[1], q[3]) && !collinear(q[0], q[2], q[3]) && !collinear(q[1], q[2], q[3])) return true;
      }
    }
    return false;
  }
  // pixel -> pitch matrix, or null when the fit is degenerate (checks._fit).
  function fit(pixels, pitch) { return fitPossible(pitch) ? findHomography(pixels, pitch) : null; }
  function distance(H, pixel, target) {
    const p = applyH(H, pixel), d = Math.hypot(p[0] - target[0], p[1] - target[1]);
    return isFinite(d) ? d : null;
  }
  const pitchOf = (catalog, name) => { const c = catalog[name]; return c && c.pitch ? [c.pitch.x, c.pitch.y] : null; };
  // checks.point_check(points, catalog, reveal=True), numbers and statuses only (the page writes its own wording).
  // points: [{name, pixel: {x, y}}]; catalog: {name: {pitch: {x, y} | null, ...}}.
  function pointCheck(pointsIn, catalog) {
    const points = pointsIn.filter(p => pitchOf(catalog, p.name)), n = points.length, unknown = pointsIn.length - n;
    const out = { n, n_unknown_position: unknown };
    if (n < MIN_POINTS) return Object.assign(out, { status: 'too_few_points' });
    const pixels = points.map(p => [p.pixel.x, p.pixel.y]), pitch = points.map(p => pitchOf(catalog, p.name));
    if (n === MIN_POINTS) return Object.assign(out, { status: 'no_check_possible', spanning: fit(pixels, pitch) !== null });
    const H = fit(pixels, pitch);
    if (!H) return Object.assign(out, { status: 'no_check_possible', spanning: false });
    const rows = points.map((p, i) => {
      const rest = pixels.map((_, j) => j).filter(j => j !== i);
      const loo = fit(rest.map(j => pixels[j]), rest.map(j => pitch[j]));
      let without = null;
      if (loo && n >= 6) {
        const d = rest.map(j => distance(loo, pixels[j], pitch[j]));
        without = d.includes(null) ? null : Math.sqrt(d.reduce((s, v) => s + v * v, 0) / d.length);
      }
      return { name: p.name, fit_residual_m: distance(H, pixels[i], pitch[i]), loo_error_m: loo ? distance(loo, pixels[i], pitch[i]) : null, rms_without_m: without };
    });
    const residuals = rows.map(r => r.fit_residual_m).filter(v => v !== null);
    let key, worst = null;
    if (rows.every(r => r.rms_without_m !== null)) {
      key = 'rms_without_m';
      for (const r of rows) if (!worst || r.rms_without_m < worst.rms_without_m) worst = r;   // first minimum, like Python's min()
    } else {
      key = rows.some(r => r.loo_error_m !== null) ? 'loo_error_m' : 'fit_residual_m';
      for (const r of rows) if (r[key] !== null && (!worst || r[key] > worst[key])) worst = r;  // first maximum, like max()
    }
    return Object.assign(out, { status: 'checked', spanning: true, worst: worst ? worst.name : null,
      worst_metric: key === 'rms_without_m' ? 'rms_without_m (lowest)' : key,
      rms_fit_m: residuals.length ? Math.sqrt(residuals.reduce((s, v) => s + v * v, 0) / residuals.length) : null,
      points: rows, matrix: H });
  }

  // ---- extra geometry for the page
  // +1 when pitch -> image keeps handedness (a camera beside the pitch, any side), -1 for a mirror image, 0 when unknown.
  // Sign of the Jacobian determinant of the pixel -> pitch map at the clicks' centroid: det(H) / w^3.
  function orientation(H, pixels) {
    if (!H || !pixels.length) return 0;
    const c = pixels.reduce((s, p) => [s[0] + p[0] / pixels.length, s[1] + p[1] / pixels.length], [0, 0]);
    const w = H[2][0] * c[0] + H[2][1] * c[1] + H[2][2], v = det3(H) / (w * w * w);
    return v > 0 ? 1 : v < 0 ? -1 : 0;
  }
  // Which sign of the homogeneous w means "in front of the camera". H is scaled so H[2][2] = 1, and the top-left pixel is
  // usually sky, so on real footage the ground has negative w. groundPixel: any pixel below the horizon.
  const front = (H, p) => Math.sign(H[2][0] * p[0] + H[2][1] * p[1] + H[2][2]) || 1;
  // Polylines (image pixels) for pitch segments [[x1, y1], [x2, y2]] seen through pixel->pitch H. Pieces behind the camera
  // (w <= 0 after inversion) or far outside the image are cut, so a line never wraps around through the horizon.
  function projectSegments(H, segments, width, height, steps) {
    const G = H && invert3(H);
    if (!G) return [];
    const lines = [], n = steps || 60, pad = Math.max(width, height) * 2, s = front(H, [width / 2, height]);
    for (const [a, b] of segments) {
      let cur = [];
      for (let i = 0; i <= n; i++) {
        const x = a[0] + (b[0] - a[0]) * i / n, y = a[1] + (b[1] - a[1]) * i / n;
        const w = G[2][0] * x + G[2][1] * y + G[2][2];
        const p = w * s > 1e-9 ? [(G[0][0] * x + G[0][1] * y + G[0][2]) / w, (G[1][0] * x + G[1][1] * y + G[1][2]) / w] : null;
        if (p && p[0] > -pad && p[0] < width + pad && p[1] > -pad && p[1] < height + pad) cur.push(p);
        else { if (cur.length > 1) lines.push(cur); cur = []; }
      }
      if (cur.length > 1) lines.push(cur);
    }
    return lines;
  }
  // Pitch -> pixel for one pitch point through pixel->pitch H (null when behind the camera).
  function pitchToPixel(H, x, y, groundPixel) {
    const G = H && invert3(H); if (!G) return null;
    const w = G[2][0] * x + G[2][1] * y + G[2][2];
    return w * front(H, groundPixel) > 1e-9 ? [(G[0][0] * x + G[0][1] * y + G[0][2]) / w, (G[1][0] * x + G[1][1] * y + G[1][2]) / w] : null;
  }

  const api = { MIN_POINTS, jacobiEigen, invert3, det3, applyH, dlt, findHomography, fitPossible, wellPosed, fit, pointCheck, orientation, projectSegments, pitchToPixel };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchFit = api;
})(typeof window !== 'undefined' ? window : globalThis);
