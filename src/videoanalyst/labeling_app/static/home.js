'use strict';
const $ = id => document.getElementById(id);
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
async function api(path, options) {
  let r;
  try { r = await fetch(path, options); } catch (e) { const err = new Error(String(e.message || e)); err.status = null; throw err; }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(data.error || ('HTTP ' + r.status)); e.status = r.status; throw e; }
  return data;
}
const friendly = e => (typeof LabelCore !== 'undefined' ? LabelCore.friendlyError(e.status, e.message) : e.message);
function minutes(s) { return (s / 60).toFixed(1) + ' min'; }
function frameLink(m, set, frame) { return '/calibrate?match=' + encodeURIComponent(m) + '&set=' + encodeURIComponent(set) + '&frame=' + encodeURIComponent(frame); }
async function nextWork(m) {   // first frame that is not started or in progress, across the match's sets
  for (const s of m.sets) {
    const detail = await api('/api/matches/' + encodeURIComponent(m.id) + '/sets/' + encodeURIComponent(s.id));
    const f = detail.frames.find(x => x.status === 'not_started' || x.status === 'in_progress');
    if (f) return { set: s, frame: f };
  }
  return null;
}
async function load() {
  const { matches } = await api('/api/matches');
  const box = $('matches'); box.replaceChildren();
  if (!matches.length) box.append(el('p', 'No matches yet. Open "Set up" below to add one.', 'muted'));
  for (const m of matches) {
    const card = el('section', undefined, 'card');
    const head = el('div', undefined, 'toolbar');
    head.append(el('h2', m.id), el('span', m.role + ' (locked)', 'badge ' + (m.role === 'test_holdout' ? 'holdout' : '')), el('span', m.filmer + ' / ' + m.ground, 'muted'));
    card.append(head);
    const lines = el('div');
    if (!m.sets.length) lines.append(el('p', 'No frames sampled yet. Open the frame list and use "Set up" to sample some.', 'muted'));
    for (const s of m.sets) {
      const p = s.progress, d = el('p');
      d.append(el('strong', s.label + ': '), document.createTextNode(`${p.submitted} of ${p.total} submitted, ${p.applied} applied, ${p.not_usable} not usable, ${minutes(p.seconds_spent)} spent`));
      if (s.development_only) d.append(el('span', ' [development only]', 'warn'));
      if (s.grading) d.append(document.createTextNode(' '), el('span', '■ grading, blind', 'badge blind'));
      lines.append(d);
    }
    card.append(lines);
    const row = el('div', undefined, 'toolbar'), cont = el('span', 'Looking for the next frame...', 'muted');
    row.append(cont);
    for (const t of m.tools) { const a = el('a', t.label + ': frame list and Finish'); a.href = t.url; row.append(a); }
    card.append(row); box.append(card);
    nextWork(m).then(w => {
      cont.replaceChildren();
      if (w) { const a = el('a', 'Continue: next unfinished frame (' + w.set.label + ', frame ' + w.frame.frame_index + ')', 'big'); a.href = frameLink(m.id, w.set.id, w.frame.frame_id); cont.append(a); }
      else cont.textContent = m.sets.length ? 'Every frame is submitted.' : '';
    }).catch(e => { cont.textContent = friendly(e); });
  }
}
function sourced(key) {
  if ($('f_' + key + '_u').checked) return 'unknown';
  return { value: Number($('f_' + key + '_v').value), source: $('f_' + key + '_s').value };
}
$('newMatch').addEventListener('submit', async ev => {
  ev.preventDefault();
  $('notice').textContent = 'Creating...'; $('notice').className = 'muted';
  try {
    const body = { id: $('f_id').value, video_path: $('f_video').value, filmer: $('f_filmer').value, ground: $('f_ground').value, role: $('f_role').value };
    for (const k of ['pitch_length_m', 'pitch_width_m', 'in_goal_depth_a_m', 'in_goal_depth_b_m']) body[k] = sourced(k);
    await api('/api/matches', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    $('notice').textContent = 'Match created.'; $('notice').className = 'ok'; await load();
  } catch (e) { $('notice').textContent = 'Could not create the match: ' + e.message + '. Fix that field and press Create again.'; $('notice').className = 'error'; }
});
load().catch(e => { $('notice').textContent = friendly(e); $('notice').className = 'error'; });
