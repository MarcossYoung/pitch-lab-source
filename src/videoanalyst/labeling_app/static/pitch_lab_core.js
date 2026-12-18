// Pitch Lab: contributor rules with no DOM (node-tested in tests/test_pitch_lab_core.cjs).
// Camera-relative plain names, the 28-shape starter set, per-point words, frame grades, the feedback line (spec section 3)
// and the contribution-v1 JSON builders (docs/CONTRIBUTION_FORMAT.md). Needs PitchFit (pitch_lab_fit.js).
(function (root) {
  'use strict';
  const Fit = typeof module !== 'undefined' && module.exports ? require('./pitch_lab_fit.js') : root.PitchFit;
  const I18n = typeof module !== 'undefined' && module.exports ? require('./pitch_lab_i18n.js') : root.PitchI18n;   // English until the page switches language
  const T_ = (key, p) => I18n.t(key, p);
  const TOOL_VERSION = 'pitch-lab-0.2.0';   // 0.2.0: labels.json frames may carry the optional `fit` (still contribution-v1)
  // Placeholder thresholds (spec 3.1 / 3.4: to be set from the owner's leave-one-out errors before launch).
  const T = { spotOnM: 0.75, closeM: 2, farM: 5, nearPx: 15, postAbovePx: 60 };

  // ---- names: far touchline = touchline A, left end (seen from the camera) = end A. Stored names never change.
  const X_LINES = ['goal_line_a', 'five_m_a', 'twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b', 'five_m_b', 'goal_line_b'];
  const Y_LINES = ['touchline_a', 'five_m_touch_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'five_m_touch_b', 'touchline_b'];
  // The words for these names live in pitch_lab_i18n.js (ln.x.*, ln.y.*, ln.post.*); lang is optional (default: the page language).
  const POSTS = ['goal_post_a', 'goal_post_b', 'goal_post_c', 'goal_post_d'];
  function labName(name, lang) {
    if (POSTS.includes(name)) return I18n.t('ln.post.' + name, null, lang);
    const [x, y] = String(name).split('_x_');
    return X_LINES.includes(x) && Y_LINES.includes(y) ? I18n.t('ln.x.' + x, null, lang) + I18n.t('ln.join', null, lang) + I18n.t('ln.y.' + y, null, lang) : String(name).replace(/_/g, ' ');
  }
  function alias(name) {   // try line x touchline is also "left corner, far side"
    const [x, y] = String(name).split('_x_');
    if (!/^goal_line_/.test(x) || !/^touchline_/.test(y)) return '';
    return I18n.t('al.corner', { lr: I18n.t(x.endsWith('_a') ? 'al.left' : 'al.right'), fn: I18n.t(y.endsWith('_a') ? 'al.far' : 'al.near') });
  }
  const capital = s => s.charAt(0).toUpperCase() + s.slice(1);
  // Every name a contributor can place: the 54 crossings and 4 post bases (no dead-ball corners: in-goal depth unknown).
  const LAB_NAMES = [].concat(...Y_LINES.map(y => X_LINES.map(x => x + '_x_' + y)), POSTS);
  const EASY = new Set([].concat(
    ...['twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b'].map(x => ['touchline_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'touchline_b'].map(y => x + '_x_' + y)),
    ['goal_line_a_x_touchline_a', 'goal_line_a_x_touchline_b', 'goal_line_b_x_touchline_a', 'goal_line_b_x_touchline_b'], POSTS));
  // Filter box: every word must appear in the plain name (page language or English), the alias or the stored name. Placed names are
  // left out. Accents do not matter.
  const plain = s => String(s).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  function filterNames(taken, query, limit) {
    const words = plain(query || '').split(/[\s_]+/).filter(Boolean), out = [];
    for (const n of LAB_NAMES) {
      if (taken.has(n)) continue;
      const hay = plain(labName(n) + ' ' + labName(n, 'en') + ' ' + alias(n) + ' ' + n.replace(/_/g, ' '));
      if (words.every(w => hay.includes(w))) out.push(n);
    }
    if (words.length) out.sort((a, b) => labName(a).length - labName(b).length);
    return limit ? out.slice(0, limit) : out;
  }
  // Keyboard naming, same keys as the owner labeler minus the dead-ball D chord: 1-9 then 1-6, or G then 1-4.
  function keyPick(buffer, key) {
    const k = String(key).toLowerCase();
    if (buffer === null || buffer === undefined) return k === 'g' ? { state: 'wait', letter: 'g' } : /^[1-9]$/.test(k) ? { state: 'wait', col: Number(k) } : { state: 'reset' };
    if (buffer === 'g') return /^[1-4]$/.test(k) ? { state: 'pick', name: POSTS[Number(k) - 1] } : { state: 'reset' };
    return /^[1-6]$/.test(k) ? { state: 'pick', name: X_LINES[buffer - 1] + '_x_' + Y_LINES[Number(k) - 1] } : { state: 'reset' };
  }

  // ---- assessment of one frame's clicks
  const pitchOf = (catalog, n) => [catalog[n].pitch.x, catalog[n].pitch.y];
  // Everything the page shows about the clicks: spanning, the checks.py numbers, a word per point, the grade, warnings.
  function assess(points, catalog) {
    const n = points.length, pitch = points.map(p => pitchOf(catalog, p.name)), pixels = points.map(p => [p.pixel.x, p.pixel.y]);
    const a = { n, spanning: false, check: null, words: {}, loo: {}, worst: null, disagree: false, grade: null, mirrored: false, matrix: null,
      farWorst: false, postHigh: null };
    if (n < 4) return a;
    a.spanning = Fit.fitPossible(pitch) && Fit.wellPosed(pitch) && !!(a.matrix = Fit.fit(pixels, pitch));
    if (!a.spanning) { a.matrix = null; return a; }
    if (n === 4) { a.grade = 'unchecked'; return a; }
    const c = a.check = Fit.pointCheck(points, catalog);
    if (c.status !== 'checked') { a.grade = 'unchecked'; return a; }
    for (const r of c.points) a.loo[r.name] = r.loo_error_m;
    a.disagree = c.points.some(r => r.loo_error_m !== null && r.loo_error_m > T.closeM);   // null: that point cannot be checked
    a.mirrored = Fit.orientation(a.matrix, pixels) < 0;
    const word = d => (d === null ? '' : d < T.spotOnM ? 'spot on' : d <= T.closeM ? 'close' : '');
    if (n === 5) {   // leave-one-out can tell that something is off, not what: no point is named
      for (const r of c.points) a.words[r.name] = a.disagree ? '' : word(r.loo_error_m);
      a.grade = a.disagree ? 'check' : 'probably';
      return a;
    }
    a.worst = a.disagree ? c.worst : null;
    for (const r of c.points) a.words[r.name] = r.name === a.worst ? 'check this one' : word(r.loo_error_m);
    a.farWorst = !!a.worst && a.loo[a.worst] > T.farM;
    a.grade = a.disagree ? 'check' : 'good';
    // W-FIT-5: a post base clicked well above where the other points put the try line at that post.
    points.forEach((p, i) => {
      if (a.postHigh !== null || !POSTS.includes(p.name)) return;
      const rest = points.filter((_, j) => j !== i), H = Fit.fit(rest.map(q => [q.pixel.x, q.pixel.y]), rest.map(q => pitchOf(catalog, q.name)));
      const at = H && Fit.pitchToPixel(H, catalog[p.name].pitch.x, catalog[p.name].pitch.y, [rest[0].pixel.x, rest[0].pixel.y]);
      if (at && p.pixel.y < at[1] - T.postAbovePx) a.postHigh = p.name;
    });
    return a;
  }
  // Name-swap hint (6+ points): the neighbouring or left/right-twin name for the worst point that brings it under the
  // "close" cut-off AND at least halves the overall error. Never moves a click. Null when none qualifies.
  function swapHint(points, catalog, a) {
    if (!a || !a.worst || a.n < 6 || POSTS.includes(a.worst)) return null;
    const [x, y] = a.worst.split('_x_'), xi = X_LINES.indexOf(x), yi = Y_LINES.indexOf(y), taken = new Set(points.map(p => p.name));
    const options = [[xi - 1, yi], [xi + 1, yi], [xi, yi - 1], [xi, yi + 1], [8 - xi, yi]]
      .filter(([i, j]) => i >= 0 && i < 9 && j >= 0 && j < 6).map(([i, j]) => X_LINES[i] + '_x_' + Y_LINES[j])
      .filter(n => n !== a.worst && !taken.has(n) && catalog[n] && catalog[n].pitch);
    let best = null;
    for (const name of options) {
      const tried = points.map(p => (p.name === a.worst ? { name, pixel: p.pixel } : p)), c = Fit.pointCheck(tried, catalog);
      if (c.status !== 'checked') continue;
      const row = c.points.find(r => r.name === name);
      if (row.loo_error_m !== null && row.loo_error_m <= T.closeM && c.rms_fit_m <= a.check.rms_fit_m / 2 && (!best || c.rms_fit_m < best.rms))
        best = { from: a.worst, to: name, rms: c.rms_fit_m };
    }
    return best;
  }
  const metres = d => (d < 10 ? (Math.round(d * 10) / 10).toFixed(1) : String(Math.round(d)));
  // The one-sentence feedback line (spec 3.1 and the warnings of 3.5, one at a time). ctx: {pending, nearIndex, swap,
  // dismissed: Set of 'ID:name'}. Returns {id, text, kind: info|warn|good, swap?}.
  function feedback(points, a, ctx) {
    ctx = ctx || {};
    const n = points.length, dismissed = ctx.dismissed || new Set(), num = name => points.findIndex(p => p.name === name) + 1;
    const say = (id, text, kind, extra) => Object.assign({ id, text, kind: kind || 'info' }, extra || {});
    if (ctx.pending) {
      if (ctx.nearIndex) return say('W-FIT-4', T_('fb.near', { n: ctx.nearIndex }), 'warn');
      return say('pending', T_('fb.pending'));
    }
    if (n === 0) return say('start', T_('fb.start'));
    if (n >= 3 && points.every(p => p.name.endsWith('_x_touchline_a')))
      return say('W-FIT-6', T_('fb.tip'), 'warn');
    if (n < 4) return say('few', T_('fb.few', { n }));
    if (!a.spanning) return say('W-FIT-1', T_('fb.oneline'), 'warn');
    if (a.mirrored) return say('W-FIT-3', T_('fb.mirror'), 'warn');
    if (n === 4) return say('four', T_('fb.four'));
    if (n === 5) return a.disagree ? say('five-off', T_('fb.five.off'), 'warn')
      : say('five-ok', T_('fb.five.ok'));
    if (ctx.swap && !dismissed.has('swap:' + ctx.swap.from))
      return say('swap', T_('fb.swap', { n: num(ctx.swap.from), name: labName(ctx.swap.to) }), 'warn', { swap: ctx.swap });
    if (a.postHigh && !dismissed.has('W-FIT-5:' + a.postHigh)) return say('W-FIT-5', T_('fb.post'), 'warn', { point: a.postHigh });
    if (a.worst) {
      if (a.farWorst && !dismissed.has('W-FIT-2:' + a.worst))
        return say('W-FIT-2', T_('fb.far', { n: num(a.worst) }), 'warn', { point: a.worst });
      return say('six-off', T_('fb.six.off', { n: num(a.worst), name: labName(a.worst), m: metres(a.loo[a.worst]) }), 'warn', { point: a.worst });
    }
    if (a.disagree) return say('six-off', T_('fb.some'), 'warn');
    return say('six-ok', T_('fb.good', { n }), 'good');
  }
  // After-frame card and Results text (spec 3.4).
  function gradeText(a, points) {
    const num = name => points.findIndex(p => p.name === name) + 1;
    switch (a.grade) {
      case 'good': return { title: T_('g.good'), text: T_('gt.good') };
      case 'unchecked': return { title: T_('g.unchecked'), text: T_('gt.unchecked') };
      case 'probably': return { title: T_('g.probably'), text: T_('gt.probably') };
      case 'check': return { title: T_('g.check'), text: a.worst ? T_('gt.check1', { n: num(a.worst), name: labName(a.worst) }) : T_('gt.check0') };
      default: return { title: '', text: '' };
    }
  }
  // Can this frame be finished? {ok, message} with the E-FIT texts.
  function doneCheck(points, a) {
    if (points.length < 4) return { ok: false, id: 'E-FIT-1', message: T_('dc.few', { n: points.length }) };
    if (!a.spanning) return { ok: false, id: 'E-FIT-2', message: T_('dc.line') };
    return { ok: true, askFifth: points.length === 4 };
  }

  // ---- progress and misc
  function framesWanted(duration, pick) {
    const n = pick || 12;
    return duration >= 60 ? n : Math.min(n, Math.max(4, Math.round(duration / 5)));
  }
  // "about X min left": frames left x median active seconds per done frame (60 s before any), whole minutes, never below 1.
  function minutesLeft(framesLeft, doneSeconds) {
    const s = doneSeconds.slice().sort((x, y) => x - y), med = s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : 60;
    return Math.max(1, Math.round(framesLeft * med / 60));
  }
  const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';   // no 0/O/1/I
  function contributionCode(bytes) {
    const c = Array.from(bytes).slice(0, 8).map(b => CODE_ALPHABET[b % CODE_ALPHABET.length]).join('');
    return 'PL-' + c.slice(0, 4) + '-' + c.slice(4, 8);
  }
  const frameIdFor = seconds => 'f' + Math.max(0, Math.round(seconds * 1000));   // time in milliseconds (format doc)

  // ---- contribution-v1 builders. frames: [{frameId, time, width, height, sha256, points, fit?}] (done and ticked only).
  // The optional per-frame `fit` is the page's own camera fit (docs/CONTRIBUTION_FORMAT.md "fit"): the very matrix the results
  // screen draws the pitch with, so the ingest can cross-check it. Pitch metres: origin at goal line A x touchline A, x along
  // the pitch to goal line B (0-100), y across to touchline B (0-70); pixels are full-resolution image pixels. Null when the
  // page has no fit for the frame (fewer than 4 usable points, or points that do not pin a homography down).
  function fitExport(points, catalog, assessment) {
    const a = assessment || assess(points, catalog), H = a.matrix;
    if (!H) return null;
    const norm = M => { const k = M && M[2][2]; return M && isFinite(k) && Math.abs(k) > 1e-12 ? M.map(r => r.map(v => v / k)) : M; };
    const toPixel = norm(Fit.invert3(H)), toPitch = norm(H), flat = M => M && M.every(r => r.every(isFinite));
    if (!flat(toPitch) || !flat(toPixel)) return null;
    const checked = !!(a.check && a.check.status === 'checked'), rms = checked && isFinite(a.check.rms_fit_m) ? a.check.rms_fit_m : null;
    return { model: 'homography-dlt-lm-v1', image_to_pitch_homography: toPitch, pitch_to_image_homography: toPixel,
      rms_m: rms, n_points: a.n, n_points_used: a.n, pitch_length_m: 100, pitch_width_m: 70, in_goal_depth_known: false,
      mirrored: !!a.mirrored, status: checked ? 'checked' : 'no_check_possible' };
  }
  function buildLabels(frames) {
    return { schema: 'contribution-v1', tool_version: TOOL_VERSION, frames: frames.map(f => Object.assign({
      frame_id: f.frameId, time_seconds: Math.round(f.time * 10000) / 10000, width: f.width, height: f.height, image_sha256: f.sha256,
      points: f.points.map(p => ({ name: p.name, pixel: { x: p.pixel.x, y: p.pixel.y }, obstructed: !!p.obstructed })),
      position_unknown_points: [], skipped: false, skip_reason: '' }, f.fit ? { fit: f.fit } : {})) };
  }
  const clip = (s, n) => String(s || '').replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, n);
  const positive = v => { const x = Number(v); return isFinite(x) && x > 0 ? x : null; };
  // form: {handle, contact, ground, date, filmer: 'me'|'other'|'', length, width, publish}; only fields the format allows.
  function buildConsent(form, licenceVersion, acceptedAt) {
    const size = v => { const x = positive(v); return x === null ? { known: false, value: null } : { known: true, value: x }; };
    const out = { schema: 'contribution-v1', contributor_handle: clip(form.handle, 80) || 'anonymous',
      filmer: form.filmer === 'me' ? 'the contributor' : form.filmer === 'other' ? 'someone else, with their permission' : 'unknown',
      ground: clip(form.ground, 200) || 'unknown', licence_statement_version: clip(licenceVersion, 40),
      granted: { training: true, publish_frames: !!form.publish }, accepted_at: acceptedAt,
      pitch_length_m: size(form.length), pitch_width_m: size(form.width) };
    if (clip(form.contact, 200)) out.contact = clip(form.contact, 200);
    if (/^\d{4}-\d{2}-\d{2}$/.test(String(form.date || ''))) out.match_date = form.date;
    return out;
  }

  const api = { TOOL_VERSION, T, X_LINES, Y_LINES, POSTS, LAB_NAMES, EASY, labName, alias, capital, filterNames, keyPick, assess, swapHint,
    feedback, get CAVEAT() { return T_('fb.caveat'); }, gradeText, doneCheck, framesWanted, minutesLeft, contributionCode, frameIdFor, fitExport, buildLabels, buildConsent };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchLabCore = api;
})(typeof window !== 'undefined' ? window : globalThis);
