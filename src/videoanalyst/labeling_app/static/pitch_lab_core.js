// Pitch Lab: contributor rules with no DOM (node-tested in tests/test_pitch_lab_core.cjs).
// Camera-relative plain names, the 28-shape starter set, per-point words, frame grades, the feedback line (spec section 3)
// and the contribution-v1 JSON builders (docs/CONTRIBUTION_FORMAT.md). Needs PitchFit (pitch_lab_fit.js).
(function (root) {
  'use strict';
  const Fit = typeof module !== 'undefined' && module.exports ? require('./pitch_lab_fit.js') : root.PitchFit;
  const TOOL_VERSION = 'pitch-lab-0.1.0';
  // Placeholder thresholds (spec 3.1 / 3.4: to be set from the owner's leave-one-out errors before launch).
  const T = { spotOnM: 0.75, closeM: 2, farM: 5, nearPx: 15, postAbovePx: 60 };

  // ---- names: far touchline = touchline A, left end (seen from the camera) = end A. Stored names never change.
  const X_LINES = ['goal_line_a', 'five_m_a', 'twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b', 'five_m_b', 'goal_line_b'];
  const Y_LINES = ['touchline_a', 'five_m_touch_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'five_m_touch_b', 'touchline_b'];
  const X_WORD = { goal_line_a: 'left try line', five_m_a: 'left 5 m line', twenty_two_a: 'left 22', ten_m_a: 'left 10 m line', halfway: 'halfway line',
    ten_m_b: 'right 10 m line', twenty_two_b: 'right 22', five_m_b: 'right 5 m line', goal_line_b: 'right try line' };
  const Y_WORD = { touchline_a: 'far touchline', five_m_touch_a: 'far 5 m dashes', fifteen_m_touch_a: 'far 15 m dashes',
    fifteen_m_touch_b: 'near 15 m dashes', five_m_touch_b: 'near 5 m dashes', touchline_b: 'near touchline' };
  const POST_WORD = { goal_post_a: 'left goal, far post base', goal_post_b: 'left goal, near post base',
    goal_post_c: 'right goal, far post base', goal_post_d: 'right goal, near post base' };
  const POSTS = Object.keys(POST_WORD);
  function labName(name) {
    if (POST_WORD[name]) return POST_WORD[name];
    const [x, y] = String(name).split('_x_');
    return X_WORD[x] && Y_WORD[y] ? X_WORD[x] + ' x ' + Y_WORD[y] : String(name).replace(/_/g, ' ');
  }
  function alias(name) {   // try line x touchline is also "left corner, far side"
    const [x, y] = String(name).split('_x_');
    if (!/^goal_line_/.test(x) || !/^touchline_/.test(y)) return '';
    return (x.endsWith('_a') ? 'left' : 'right') + ' corner, ' + (y.endsWith('_a') ? 'far' : 'near') + ' side';
  }
  const capital = s => s.charAt(0).toUpperCase() + s.slice(1);
  // Every name a contributor can place: the 54 crossings and 4 post bases (no dead-ball corners: in-goal depth unknown).
  const LAB_NAMES = [].concat(...Y_LINES.map(y => X_LINES.map(x => x + '_x_' + y)), POSTS);
  const EASY = new Set([].concat(
    ...['twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b'].map(x => ['touchline_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'touchline_b'].map(y => x + '_x_' + y)),
    ['goal_line_a_x_touchline_a', 'goal_line_a_x_touchline_b', 'goal_line_b_x_touchline_a', 'goal_line_b_x_touchline_b'], POSTS));
  // Filter box: every word must appear in the plain name, the alias or the stored name. Placed names are left out.
  function filterNames(taken, query, limit) {
    const words = String(query || '').toLowerCase().split(/[\s_]+/).filter(Boolean), out = [];
    for (const n of LAB_NAMES) {
      if (taken.has(n)) continue;
      const hay = (labName(n) + ' ' + alias(n) + ' ' + n.replace(/_/g, ' ')).toLowerCase();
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
      if (ctx.nearIndex) return say('W-FIT-4', 'This is very close to point ' + ctx.nearIndex + '. Did you mean to click the same crossing twice?', 'warn');
      return say('pending', 'Now click the same crossing on the map (or press Esc to cancel).');
    }
    if (n === 0) return say('start', 'Click a spot where two painted lines cross.');
    if (n >= 3 && points.every(p => p.name.endsWith('_x_touchline_a')))
      return say('W-FIT-6', 'Tip: the short dashes 15 m in from the touchline count as a line too. They give you the second line you need.', 'warn');
    if (n < 4) return say('few', n + ' of 4 points. Keep going: pick crossings spread around the picture.');
    if (!a.spanning) return say('W-FIT-1', 'These points are all on one line. Add one on a different line, for example the 15 m dashes or a 22.', 'warn');
    if (a.mirrored) return say('W-FIT-3', 'Your points look mirrored: left and right may be swapped. Left end = the end on your left as seen from the camera. Far touchline = the one away from the camera.', 'warn');
    if (n === 4) return say('four', '4 points: enough to draw the pitch, but a wrong click would go unnoticed. Add a 5th so the page can check.');
    if (n === 5) return a.disagree ? say('five-off', 'One of your points disagrees with the others. Add a 6th point and the page can tell you which.', 'warn')
      : say('five-ok', '5 points agree. Add a 6th to be sure.');
    if (ctx.swap && !dismissed.has('swap:' + ctx.swap.from))
      return say('swap', 'Point ' + num(ctx.swap.from) + ' fits much better as the ' + labName(ctx.swap.to) + '. Did you pick the wrong line?', 'warn', { swap: ctx.swap });
    if (a.postHigh && !dismissed.has('W-FIT-5:' + a.postHigh)) return say('W-FIT-5', 'Goal posts: click where the post meets the ground, not higher up the post or padding.', 'warn', { point: a.postHigh });
    if (a.worst) {
      if (a.farWorst && !dismissed.has('W-FIT-2:' + a.worst))
        return say('W-FIT-2', 'Point ' + num(a.worst) + ' is far from where your other points put it. The usual cause: a 22 mixed up with a 10 m line, or left and right swapped.', 'warn', { point: a.worst });
      return say('six-off', 'Check point ' + num(a.worst) + ' (' + labName(a.worst) + '): it is about ' + metres(a.loo[a.worst]) + ' m away from where your other points put it.', 'warn', { point: a.worst });
    }
    if (a.disagree) return say('six-off', 'Some of your points disagree. Look again at each crossing in the magnifier.', 'warn');
    return say('six-ok', 'Good: your ' + n + ' points agree. Press Done, or add more if you like.', 'good');
  }
  const CAVEAT = 'Agreeing points are a good sign, not proof: a point with the wrong name can still agree.';
  // After-frame card and Results text (spec 3.4).
  function gradeText(a, points) {
    const num = name => points.findIndex(p => p.name === name) + 1;
    switch (a.grade) {
      case 'good': return { title: 'good fit', text: 'Good fit. The drawn lines should sit on the painted lines.' };
      case 'unchecked': return { title: 'done, unchecked', text: "Done, but unchecked: 4 points can't reveal a wrong click. If the drawn lines look right, it's fine." };
      case 'probably': return { title: 'probably fine', text: 'Probably fine. Look at the drawn lines: do they match the painted lines?' };
      case 'check': return { title: 'check this frame', text: a.worst ? 'One point looks off: point ' + num(a.worst) + ' (' + labName(a.worst) + '). The drawn lines will show it.'
        : 'One point looks off. The drawn lines will show it.' };
      default: return { title: '', text: '' };
    }
  }
  // Can this frame be finished? {ok, message} with the E-FIT texts.
  function doneCheck(points, a) {
    if (points.length < 4) return { ok: false, id: 'E-FIT-1', message: 'Place at least 4 points before pressing Done (you have ' + points.length + '), or skip this frame.' };
    if (!a.spanning) return { ok: false, id: 'E-FIT-2', message: "The pitch can't be drawn from these points: they are all on one line. Add a point on a different line (along and across the pitch)." };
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

  // ---- contribution-v1 builders. frames: [{frameId, time, width, height, sha256, points}] (done and ticked only).
  function buildLabels(frames) {
    return { schema: 'contribution-v1', tool_version: TOOL_VERSION, frames: frames.map(f => ({
      frame_id: f.frameId, time_seconds: Math.round(f.time * 10000) / 10000, width: f.width, height: f.height, image_sha256: f.sha256,
      points: f.points.map(p => ({ name: p.name, pixel: { x: p.pixel.x, y: p.pixel.y }, obstructed: !!p.obstructed })),
      position_unknown_points: [], skipped: false, skip_reason: '' })) };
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
    feedback, CAVEAT, gradeText, doneCheck, framesWanted, minutesLeft, contributionCode, frameIdFor, buildLabels, buildConsent };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchLabCore = api;
})(typeof window !== 'undefined' ? window : globalThis);
