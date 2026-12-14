// Frame picker for the Pitch Lab page (no DOM): chooses ~12 good, varied frames from a match video.
// Works on plain arrays so it can be tested with node. The page seeks the video to candidateTimes(), draws each
// frame downscaled to thumbWidth x thumbHeight, and passes the RGBA pixels to thumbFeatures().
(function (root) {
  'use strict';
  // Every tunable lives here and is echoed back in the result `settings`, so it can be saved with the data.
  const DEFAULTS = {
    candidateCount: 120, pick: 12, minGapSeconds: 20, thumbWidth: 160, thumbHeight: 90, edgeMarginFraction: 0.03,
    minSharpness: 30,          // variance of the 3x3 Laplacian of luma (0-255 scale); below this the frame is blurry
    minGreen: 0.25,            // share of grass-coloured pixels
    minExposure: 0.15, maxExposure: 0.85,   // mean luma 0-1
    maxDarkFraction: 0.5, maxBrightFraction: 0.5,   // share of near-black / near-white pixels
    maxGraphics: 0.35,         // graphicsScore above this means scoreboard / banner / replay wipe
    timeWeight: 1,             // weight of normalised time distance against colour distance in farthest-point selection
    relaxSteps: [0.8, 0.6, 0.4],   // if too few usable frames, thresholds are loosened by these factors in turn
    gapSteps: [1, 0.5, 0.25, 0],   // if the time gap makes picking impossible, it is scaled by these in turn
    featureParams: { darkLuma: 0.15, brightLuma: 0.9, bandFraction: 0.15, edgeJump: 180, edgeRowShare: 0.6,
      edgeWeight: 0.4, flatRange: 12, flatSaturation: 0.5, block: 4 }
  };
  const withDefaults = s => Object.assign({}, DEFAULTS, s || {});

  // Small seeded PRNG (mulberry32): same seed, same numbers, no Math.random.
  function prng(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Jittered stratified times: the usable span is cut into candidateCount equal strata and one time is drawn from
  // the middle 60% of each, so times are strictly increasing and never bunch up. Rounded to milliseconds.
  function candidateTimes(durationSeconds, settings, seed) {
    const s = withDefaults(settings);
    if (!(durationSeconds > 0)) return [];
    const rand = prng(seed), lo = durationSeconds * s.edgeMarginFraction;
    const stratum = (durationSeconds * (1 - 2 * s.edgeMarginFraction)) / s.candidateCount;
    const times = [];
    for (let i = 0; i < s.candidateCount; i++) times.push(Math.round((lo + (i + 0.2 + 0.6 * rand()) * stratum) * 1000) / 1000);
    return times;
  }

  // Hue in degrees (0-360) of an RGB pixel given its max/min channel (0-255); 0 for grey.
  function hueOf(r, g, b, max, min) {
    if (max === min) return 0;
    const d = max - min;
    const h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return ((h * 60) + 360) % 360;
  }

  // Variance of the 3x3 Laplacian of luma over the interior pixels: low means blurry, high means sharp detail.
  function laplacianVariance(luma, w, h) {
    if (w < 3 || h < 3) return 0;
    let sum = 0, sumSq = 0, n = 0;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, v = luma[i - 1] + luma[i + 1] + luma[i - w] + luma[i + w] - 4 * luma[i];
      sum += v; sumSq += v * v; n++;
    }
    const mean = sum / n;
    return sumSq / n - mean * mean;
  }

  // Share of pixels in flat (luma range <= flatRange), saturated, non-grass 4x4 blocks: coloured banners and wipes.
  function flatSaturatedShare(luma, strong, w, h, p) {
    let covered = 0;
    for (let by = 0; by + p.block <= h; by += p.block) for (let bx = 0; bx + p.block <= w; bx += p.block) {
      let lo = 255, hi = 0, all = true;
      for (let y = by; y < by + p.block && all; y++) for (let x = bx; x < bx + p.block; x++) {
        const i = y * w + x;
        if (!strong[i]) { all = false; break; }
        if (luma[i] < lo) lo = luma[i];
        if (luma[i] > hi) hi = luma[i];
      }
      if (all && hi - lo <= p.flatRange) covered += p.block * p.block;
    }
    return covered / (w * h);
  }

  // Number of row boundaries inside the top/bottom bands where at least edgeRowShare of the pixels jump in colour
  // (sum of |dR|+|dG|+|dB| > edgeJump): the straight edge of a scoreboard or banner strip.
  function hardBandEdges(rgba, w, h, p) {
    const band = Math.ceil(h * p.bandFraction);
    let rows = 0;
    for (let y = 1; y < h; y++) {
      if (y > band && y < h - band) continue;
      let hard = 0;
      for (let x = 0; x < w; x++) {
        const a = (y * w + x) * 4, b = a - w * 4;
        if (Math.abs(rgba[a] - rgba[b]) + Math.abs(rgba[a + 1] - rgba[b + 1]) + Math.abs(rgba[a + 2] - rgba[b + 2]) > p.edgeJump) hard++;
      }
      if (hard / w >= p.edgeRowShare) rows++;
    }
    return rows;
  }

  // Everything the picker needs from one downscaled frame. graphicsScore = flat saturated share + edgeWeight if any
  // hard horizontal edge sits in the top/bottom bands (capped at 1). Simple on purpose: it flags overlays, it does not identify them.
  function thumbFeatures(rgba, width, height, params) {
    const p = Object.assign({}, DEFAULTS.featureParams, params || {}), n = width * height;
    const luma = new Float32Array(n), strong = new Uint8Array(n), hist = new Array(64).fill(0);
    let green = 0, lumaSum = 0, dark = 0, bright = 0;
    for (let i = 0; i < n; i++) {
      const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
      const max = Math.max(r, g, b), min = Math.min(r, g, b), v = max / 255, s = max ? (max - min) / max : 0;
      const hue = hueOf(r, g, b, max, min), isGreen = hue >= 70 && hue <= 170 && s > 0.2 && v > 0.2;
      luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      lumaSum += luma[i];
      if (isGreen) green++;
      else if (s > p.flatSaturation && v > 0.2) strong[i] = 1;
      if (luma[i] < p.darkLuma * 255) dark++;
      if (luma[i] > p.brightLuma * 255) bright++;
      hist[(r >> 6) * 16 + (g >> 6) * 4 + (b >> 6)]++;
    }
    const edges = hardBandEdges(rgba, width, height, p);
    return {
      sharpness: laplacianVariance(luma, width, height), greenFraction: green / n, exposure: lumaSum / n / 255,
      darkFraction: dark / n, brightFraction: bright / n,
      graphicsScore: Math.min(1, flatSaturatedShare(luma, strong, width, height, p) + (edges ? p.edgeWeight : 0)),
      colorHistogram: hist.map(c => c / n)
    };
  }

  // Thresholds loosened by factor f (1 = unchanged): lower minimums, wider exposure range, higher maximums.
  function relaxedSettings(s, f) {
    return Object.assign({}, s, {
      minSharpness: s.minSharpness * f, minGreen: s.minGreen * f, minExposure: s.minExposure * f,
      maxExposure: 1 - (1 - s.maxExposure) * f, maxDarkFraction: Math.min(1, s.maxDarkFraction / f),
      maxBrightFraction: Math.min(1, s.maxBrightFraction / f), maxGraphics: Math.min(1, s.maxGraphics / f)
    });
  }

  // Is this frame fit to label? Returns {ok, reasons}; reasons are plain-language and empty when ok.
  function usable(features, settings) {
    const s = withDefaults(settings), f = features, reasons = [];
    if (f.sharpness < s.minSharpness) reasons.push('Too blurry');
    if (f.exposure < s.minExposure || f.darkFraction > s.maxDarkFraction) reasons.push('Too dark');
    if (f.exposure > s.maxExposure || f.brightFraction > s.maxBrightFraction) reasons.push('Too bright (washed out)');
    if (f.greenFraction < s.minGreen) reasons.push('Not enough grass visible');
    if (f.graphicsScore > s.maxGraphics) reasons.push('Scoreboard, banner or replay graphics cover too much');
    return { ok: reasons.length === 0, reasons };
  }

  // Distance between two candidates: Euclidean over (colour histogram, weighted normalised time).
  function distance(a, b, span, s) {
    let sq = 0;
    const ha = a.features.colorHistogram, hb = b.features.colorHistogram;
    for (let i = 0; i < ha.length; i++) sq += (ha[i] - hb[i]) * (ha[i] - hb[i]);
    const dt = s.timeWeight * Math.abs(a.time - b.time) / span;
    return Math.sqrt(sq + dt * dt);
  }

  // Candidate (from `pool`, sorted by time) farthest from its nearest chosen frame, at least `gap` seconds from all
  // of them. Strict '>' means ties go to the earlier time. Null if nothing qualifies.
  function farthest(pool, chosen, gap, span, s) {
    const taken = new Set(chosen);
    let best = null;
    for (const c of pool) {
      if (taken.has(c) || chosen.some(p => Math.abs(p.time - c.time) < gap)) continue;
      let d = Infinity, dt = Infinity;
      for (const p of chosen) { d = Math.min(d, distance(c, p, span, s)); dt = Math.min(dt, Math.abs(c.time - p.time)); }
      if (!best || d > best.d) best = { c, d, dt };
    }
    return best;
  }

  // Same, trying the full gap first and then each smaller gap in gapSteps. gapRelaxed tells if a smaller one was needed.
  function farthestWithGap(pool, chosen, span, s) {
    for (const g of s.gapSteps) {
      const best = farthest(pool, chosen, s.minGapSeconds * g, span, s);
      if (best) return Object.assign(best, { gapRelaxed: g < 1 });
    }
    return null;
  }

  const pickedFrom = (c, reasonPicked) => ({ time: c.time, features: c.features, reasonPicked });
  const nearestText = b => isFinite(b.dt) ? ' (difference score ' + b.d.toFixed(2) + '; nearest other frame ' + Math.round(b.dt) + ' s away)' : '';
  function timeSpan(candidates) {
    const times = candidates.map(c => c.time);
    return Math.max(Math.max(...times) - Math.min(...times), 1e-9);
  }

  // Usable candidates (sorted by time) at the strictest relax factor that leaves at least `pick` of them; if none
  // does, the loosest factor's pool. factor 1 means no relaxation was needed.
  function usablePool(candidates, s) {
    const sorted = candidates.slice().sort((a, b) => a.time - b.time);
    let factor = 1, pool = [];
    for (const f of [1].concat(s.relaxSteps)) {
      factor = f;
      pool = sorted.filter(c => usable(c.features, relaxedSettings(s, f)).ok);
      if (pool.length >= s.pick) break;
    }
    return { pool, factor };
  }

  // Picks `pick` frames: sharpest usable frame first, then repeatedly the one farthest (colour + time) from those
  // already chosen, never closer than minGapSeconds to a chosen frame unless that is impossible. Sorted by time.
  function chooseFrames(candidates, settings) {
    const s = withDefaults(settings);
    if (!candidates.length) return { picked: [], rejectedCount: 0, relaxed: false, relaxFactor: 1, settings: s };
    const { pool, factor } = usablePool(candidates, s), span = timeSpan(candidates);
    let relaxed = factor < 1;
    const chosen = [];
    const picked = [];
    if (pool.length) {
      const first = pool.reduce((a, c) => (c.features.sharpness > a.features.sharpness ? c : a));
      chosen.push(first);
      picked.push(pickedFrom(first, 'Sharpest usable frame (starting point)'));
    }
    while (chosen.length < Math.min(s.pick, pool.length)) {
      const best = farthestWithGap(pool, chosen, span, s);
      if (!best) break;
      relaxed = relaxed || best.gapRelaxed;
      chosen.push(best.c);
      picked.push(pickedFrom(best.c, 'Most different from the frames already chosen' + nearestText(best)));
    }
    picked.sort((a, b) => a.time - b.time);
    return { picked, rejectedCount: candidates.length - pool.length, relaxed, relaxFactor: factor, settings: s };
  }

  // Best replacement for result.picked[pickedIndex]: the unused usable candidate most different from the other
  // picks, keeping the time gap when possible. Null when no unused usable candidate is left.
  function swapCandidate(result, candidates, pickedIndex, settings) {
    const s = withDefaults(settings), f = result.relaxFactor || 1, span = timeSpan(candidates);
    const used = new Set(result.picked.map(p => p.time));
    const others = result.picked.filter((_, i) => i !== pickedIndex);
    const pool = candidates.slice().sort((a, b) => a.time - b.time)
      .filter(c => !used.has(c.time) && usable(c.features, relaxedSettings(s, f)).ok);
    const best = farthestWithGap(pool, others, span, s);
    return best ? pickedFrom(best.c, 'Swapped in: most different from the other chosen frames' + nearestText(best)) : null;
  }

  const api = { DEFAULTS, candidateTimes, thumbFeatures, usable, chooseFrames, swapCandidate };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchSampler = api;
})(typeof window !== 'undefined' ? window : globalThis);
