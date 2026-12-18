// Pitch Lab app: screens and flow (spec section 1), browser storage, results, the zip (docs/CONTRIBUTION_FORMAT.md) and the
// three ways to hand it over. Never uses alert/confirm/prompt, never downloads without a click, never fetches anything.
(function (root) {
  'use strict';
  const $ = id => document.getElementById(id), PC = root.PitchLabCore, LC = root.LabelCore, S = root.PitchSampler;
  const Video = root.PitchVideo, Draw = root.PitchDraw, Label = root.PitchLabel, Fit = root.PitchFit;
  const CFG = root.PITCH_LAB_CONFIG, CATALOG = root.PITCH_LAB_CATALOG;
  // Words for the screen come from pitch_lab_i18n.js: tt(key, params) in the page language; I18n.set/mk remember the key so a language
  // switch redoes the text. Data written into the zip is never translated.
  const I18n = root.PitchI18n, tt = (key, p) => I18n.t(key, p);
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const SCREENS = { welcome: 'scrWelcome', load: 'scrLoad', pick: 'scrPick', label: 'scrLabel', results: 'scrResults', export: 'scrExport' };
  const STEP_OF = { welcome: 1, load: 2, pick: 3, label: 4, results: 5, export: 6 };
  const mb = n => (n / 1048576).toFixed(1) + ' MB';
  const newMeasures = () => ({ active_seconds: 0, undo: 0, deletes: 0, nudges: 0, renames: 0, moves_after_hint: 0, swap_hints_accepted: 0, swap_hints_declined: 0, done_at_4: false, warnings: [] });

  const PL = root.PL = {
    screen: null, catalog: CATALOG, teams: { A: { name: '', rgb: null }, B: { name: '', rgb: null } }, frames: [], skipLog: [], steps: {}, reached: 1, practice: { status: 'not offered', right: 0, wrong: 0, points: [] },
    tutorial: 'pending', video: { ready: false, info: null }, pick: null, consent: null, code: null, zip: null, t0: performance.now(), elapsedBase: 0,
    storage: null
  };
  PL.elapsed = () => Math.round(((performance.now() - PL.t0) / 1000 + PL.elapsedBase) * 10) / 10;
  PL.mark = name => { if (PL.steps[name] === undefined) PL.steps[name] = PL.elapsed(); };

  // ---------------------------------------------------------------- generic dialog (native <dialog>, focus to the main action)
  PL.ask = (title, lines, buttons, extra) => new Promise(resolve => {
    const d = $('askDialog'), back = document.activeElement;
    $('askTitle').textContent = title;
    $('askBody').replaceChildren(...lines.map(t => el('p', t)));
    if (extra) $('askBody').append(extra);
    const row = $('askActions'); row.replaceChildren();
    let primary = null;
    for (const [value, label, isPrimary] of buttons) {
      const b = el('button', label, isPrimary ? 'primary' : ''); b.type = 'button';
      b.onclick = () => { d.close(); resolve(value); };
      row.append(b); if (isPrimary) primary = b;
    }
    d.oncancel = () => resolve(null);
    d.onclose = () => { if (back && back.focus) back.focus({ preventScroll: true }); };
    d.showModal(); (primary || row.firstChild).focus({ preventScroll: true });
  });
  PL.help = section => { const d = $('helpDialog'); d.showModal(); $('helpClose').focus({ preventScroll: true }); if (section === 'whichEnd') d.scrollTop = 0; };

  // ---------------------------------------------------------------- screens and the step bar
  PL.show = name => {
    PL.screen = name;
    for (const [k, id] of Object.entries(SCREENS)) $(id).hidden = k !== name;
    PL.reached = Math.max(PL.reached, STEP_OF[name]);
    for (const li of document.querySelectorAll('#steps li')) {
      const n = Number(li.dataset.step);
      li.className = n === STEP_OF[name] ? 'current' : n < PL.reached ? 'done' : '';
      if (n === STEP_OF[name]) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
    }
    if (name === 'results') { PL.mark('results_opened'); renderResults(); }
    if (name === 'export') renderExport();
    if (name !== 'label') document.activeElement && document.activeElement.blur && document.activeElement.blur();
    PL.save();
  };

  // ---------------------------------------------------------------- 1 Welcome + consent
  function drawIllustration() {
    const A = $('illusA'), B = $('illusB'), G = Draw.demoCamera(A.width, A.height);
    Draw.paintPitch(A.getContext('2d'), A.width, A.height, G, 3);
    const ctx = B.getContext('2d'); Draw.paintPitch(ctx, B.width, B.height, G, 3);
    Draw.drawOverlay(ctx, Fit.invert3(G), B.width, B.height, 0.6);
  }
  function wireWelcome() {
    $('startBtn').onclick = () => {
      PL.consent = { filmed: true, agree: true, adult: true, accepted_at: new Date().toISOString() };
      PL.mark('consent'); PL.show('load');
    };
  }

  // ---------------------------------------------------------------- 2 Load video
  const VID_KEY = { 'E-VID-1': 'v.1', 'E-VID-2': 'v.2', 'E-VID-3': 'v.3' };   // v.N.t = title, v.N.b = body
  function vidMessage(parts, buttons) {   // parts: [key, class, params]; buttons: [key, handler]
    const box = $('vidMsg'); box.replaceChildren();
    for (const [key, cls, p] of parts) box.append(I18n.mk('p', key, p, cls));
    for (const [key, fn] of buttons || []) { const b = I18n.mk('button', key); b.type = 'button'; b.onclick = fn; box.append(b); }
  }
  const chooseAgain = () => $('fileInput').click();
  const showConvert = () => { $('vidHelp').open = true; $('vidHelp').scrollIntoView({ block: 'nearest' }); };
  async function useFile(file) {
    if (!file) return;
    $('findBtn').disabled = true; $('vidInfo').hidden = true; PL.video.ready = false;
    vidMessage([['v.opening', 'muted']]);
    let r;
    try { r = await Video.openVideo($('video'), file); } catch (e) { r = { ok: false, error: 'E-VID-2' }; }
    if (!r.ok) {
      const k = VID_KEY[r.error];
      vidMessage([[k + '.t', 'error'], [k + '.b', '']], r.error === 'E-VID-1' ? [['v.another', chooseAgain]] : [['v.another', chooseAgain], ['v.convert', showConvert]]);
      return;
    }
    const i = r.info, h = Math.floor(i.duration / 3600), m = Math.floor(i.duration % 3600 / 60), s = Math.round(i.duration % 60);
    $('vidFacts').textContent = (h ? h + 'h ' + m + 'm' : m ? m + 'm ' + s + 's' : s + ' s') + '  ' + i.width + ' x ' + i.height;
    I18n.set($('vidOk'), 'v.ok');
    $('vidPreview').getContext('2d').drawImage(r.preview, 0, 0, 256, 144);
    $('vidInfo').hidden = false;
    const warn = [];
    if (r.warnings.includes('W-VID-1')) warn.push(['v.short', 'warn', { secs: Math.round(i.duration), n: PC.framesWanted(i.duration) }]);
    if (r.warnings.includes('W-VID-2')) warn.push(['v.lowres', 'warn', { w: i.width, h: i.height }]);
    vidMessage(warn, warn.length ? [['v.use', () => $('findBtn').focus()], ['v.another', chooseAgain]] : []);
    PL.video = { ready: true, info: i };
    PL.mark('video_loaded');
    $('findBtn').disabled = false; $('findBtn').focus({ preventScroll: true });
  }
  function wireLoad() {
    $('chooseBtn').onclick = chooseAgain;
    $('fileInput').onchange = () => { useFile($('fileInput').files[0]); };
    const drop = $('drop');
    for (const t of ['dragenter', 'dragover']) drop.addEventListener(t, ev => { ev.preventDefault(); drop.classList.add('over'); });
    for (const t of ['dragleave', 'drop']) drop.addEventListener(t, ev => { ev.preventDefault(); drop.classList.remove('over'); });
    drop.addEventListener('drop', ev => { const f = ev.dataTransfer && ev.dataTransfer.files[0]; if (f) useFile(f); });
    window.addEventListener('dragover', ev => ev.preventDefault()); window.addEventListener('drop', ev => ev.preventDefault());   // a stray drop must not navigate away
    $('loadBack').onclick = () => PL.show('welcome');
    $('findBtn').onclick = () => { if (!$('findBtn').disabled) startPicking(); };
  }

  // ---------------------------------------------------------------- 3 Picking frames
  let picking = null;
  function renderThumbs(list, total) {
    const box = $('thumbs'); box.replaceChildren();
    for (let i = 0; i < total; i++) {
      const p = list[i], b = el('button', undefined, 'thumb'); b.type = 'button';
      if (p) {
        const img = el('img'); if (p.thumb) img.src = p.thumb;   // no src until the thumbnail exists: an unset thumb would request /undefined
        I18n.setAttr(img, 'alt', 'p.thumb.alt', { time: fmtTime(p.time) }); b.append(img, el('span', fmtTime(p.time)));
        if (picking && picking.finished && PL.frames[i]) { I18n.setAttr(b, 'title', 'p.thumb.title'); b.onclick = () => PL.swapFrame(PL.frames[i], true); }
        else b.disabled = true;
      } else b.disabled = true;
      box.append(b);
    }
  }
  const fmtTime = t => { const s = Math.round(t); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };
  const etaText = eta => (eta === null ? tt('p.eta.min') : eta < 60 ? tt('p.eta.s', { n: Math.max(5, Math.round(eta / 5) * 5) }) : tt('p.eta.m', { n: Math.round(eta / 60) }));
  async function startPicking() {
    PL.show('pick');
    const info = PL.video.info, want = PC.framesWanted(info.duration), seed = crypto.getRandomValues(new Uint32Array(1))[0];
    picking = { stop: false, finished: false, warned: false };
    $('labelBtn').disabled = true; $('pickMsg').replaceChildren(); $('pickBar').value = 0; I18n.set($('pickProgress'), 'p.starting');
    renderThumbs([], want);
    const thumbOf = new Map();
    const out = await Video.pickFrames($('video'), info.duration, want, seed, p => {
      $('pickBar').max = p.total; $('pickBar').value = p.k;
      I18n.set($('pickProgress'), 'p.progress', { k: p.k, total: p.total, eta: () => etaText(p.eta) });
      if (p.timedOut > 20 && !picking.warned) {
        picking.warned = true;
        const box = $('pickMsg'); box.replaceChildren(I18n.mk('p', 'p.slow', { n: p.picked.length }, 'warn'));
        const use = I18n.mk('button', 'p.useN', { n: p.picked.length }); use.type = 'button'; use.onclick = () => { picking.stop = true; };
        const keep = I18n.mk('button', 'p.keep'); keep.type = 'button'; keep.onclick = () => box.replaceChildren();
        box.append(use, keep);
      }
      for (const c of p.candidates) if (!thumbOf.has(c.time)) thumbOf.set(c.time, c.thumb);   // thumbnails show as soon as they exist
      renderThumbs(p.picked.map(q => Object.assign({ thumb: thumbOf.get(q.time) }, q)), want);
    }, () => picking.stop);
    for (const c of out.candidates) thumbOf.set(c.time, c.thumb);
    if (picking.cancelled) return;
    PL.pick = out;
    const n = out.result.picked.length;
    if (!n) {
      $('pickMsg').replaceChildren(I18n.mk('p', 'p.none', null, 'error'), I18n.mk('p', 'p.none2'));
      const b = I18n.mk('button', 'p.another'); b.type = 'button'; b.onclick = () => PL.show('load'); $('pickMsg').append(b);
      return;
    }
    I18n.set($('pickProgress'), 'p.saving');
    PL.frames = []; PL.teams = { A: { name: '', rgb: null }, B: { name: '', rgb: null } };   // a new video is a new match
    for (const p of out.result.picked) {
      const f = await makeFrame(p, thumbOf.get(p.time));
      if (f) PL.frames.push(f);
    }
    picking.finished = true;
    renderThumbs(PL.frames.map(f => ({ thumb: f.thumb, time: f.time })), want);
    I18n.set($('pickProgress'), out.timedOut ? 'p.done.slow' : 'p.done', { n: PL.frames.length, k: out.timedOut });
    PL.mark('picking_done');
    if (PL.frames.length < 4) {
      $('pickMsg').replaceChildren(I18n.mk('p', 'p.few', { n: PL.frames.length }, 'warn'), I18n.mk('p', 'p.few2', { n: PL.frames.length }));
      const b = I18n.mk('button', 'p.another'); b.type = 'button'; b.onclick = () => PL.show('load'); $('pickMsg').append(b);
    }
    $('labelBtn').disabled = false; $('labelBtn').focus({ preventScroll: true });
    PL.save(true);
  }
  async function makeFrame(p, thumb) {
    const shot = await Video.captureFrame($('video'), p.time);
    if (!shot) return null;
    return { id: PC.frameIdFor(p.time), time: p.time, width: shot.width, height: shot.height, blob: shot.blob, url: URL.createObjectURL(shot.blob), thumb,
      status: 'todo', state: LC.newState([]), skipReason: '', skipOther: '', dismissed: [], m: newMeasures(), swapped: false, exportIt: true, reason: p.reasonPicked };
  }
  function wirePick() {
    $('pickCancel').onclick = () => { if (picking) { picking.stop = true; picking.cancelled = true; } PL.show('load'); };
    $('labelBtn').onclick = async () => {
      if ($('labelBtn').disabled) return;
      if (PL.practice.status === 'not offered') {
        const r = await PL.ask(tt('pa.title'), [tt('pa.body')], [['go', tt('pa.go'), true], ['skip', tt('pa.skip')]]);
        if (r === 'go') { startPractice(); return; }
        PL.practice.status = 'skipped'; PL.mark('practice_skipped');
      }
      PL.openFrame(PL.frames.find(f => f.status === 'todo') || PL.frames[0]);
    };
  }

  // ---------------------------------------------------------------- swapping frames
  const pickedIndex = f => PL.frames.indexOf(f);
  function swapOption(f) {
    const i = pickedIndex(f);
    if (!PL.pick || i < 0 || !PL.video.ready) return null;
    return S.swapCandidate(PL.pick.result, PL.pick.candidates, i, PL.pick.settings);
  }
  PL.canSwap = f => !!swapOption(f);
  PL.swapBlockReason = () => tt(PL.video.ready ? 'sw.none' : 'sw.needVideo');
  PL.swapFrame = async (f, fromPicker) => {
    const i = pickedIndex(f), cand = swapOption(f);
    if (!cand) return;
    const c = PL.pick.candidates.find(x => x.time === cand.time), nf = await makeFrame(cand, c && c.thumb);
    if (!nf) return;
    if (f.status === 'skipped') PL.skipLog.push({ time_seconds: f.time, reason: f.skipReason, other_text: f.skipOther || '', swapped: true });
    nf.swapped = true; URL.revokeObjectURL(f.url);
    PL.pick.result.picked[i] = cand; PL.frames[i] = nf; PL.save(true);
    if (fromPicker) renderThumbs(PL.frames.map(x => ({ thumb: x.thumb, time: x.time })), PL.frames.length); else PL.openFrame(nf);
  };

  // ---------------------------------------------------------------- 4 labelling (PitchLabel does the screen)
  PL.openFrame = f => { PL.show('label'); Label.open(f); };
  PL.nextTodo = f => { const i = PL.frames.indexOf(f); for (let k = 1; k <= PL.frames.length; k++) { const g = PL.frames[(i + k) % PL.frames.length]; if (g !== f && g.status === 'todo') return g; } return null; };
  PL.tutorialPending = () => PL.tutorial === 'pending';
  PL.tutorialDone = status => { if (PL.tutorial === 'pending') PL.tutorial = status; PL.save(); };
  PL.frameDone = (f, a) => { f.grade = a.grade; if (!PL.steps.first_frame_done) PL.mark('first_frame_done'); PL.save(); };
  PL.finishNow = async () => {
    const n = PL.frames.filter(f => f.status === 'done').length;
    const r = await PL.ask(I18n.tn('fin.title', n), [tt('fin.body', { n })], [['keep', tt('fin.keep')], ['finish', tt('fin.finish'), true]]);
    if (r === 'finish') PL.show('results');
  };

  // ---------------------------------------------------------------- practice on a drawn pitch (never exported)
  async function startPractice() {
    const w = 1280, h = 720, c = document.createElement('canvas'); c.width = w; c.height = h;
    const G = Draw.demoCamera(w, h); Draw.paintPitch(c.getContext('2d'), w, h, G, 11);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.92));
    PL.practice = { status: 'started', right: 0, wrong: 0, points: [], started: Date.now() };
    PL.practiceFrame = { practice: true, id: 'practice', width: w, height: h, url: URL.createObjectURL(blob), G, status: 'todo', state: LC.newState([]), dismissed: [], m: newMeasures() };
    PL.show('label'); Label.open(PL.practiceFrame);
    PL.practiceTimer = setTimeout(() => PL.endPractice(), 120000);
  }
  // Right or wrong straight away (spec 1.6). A wrong point is removed so the list stays right.
  PL.practiceCheck = (f, name) => {
    const p = f.state.points.find(q => q.name === name), at = n => Fit.applyH(f.G, [CATALOG[n].pitch.x, CATALOG[n].pitch.y]);
    const want = at(name), d = Math.hypot(want[0] - p.pixel.x, want[1] - p.pixel.y);
    let msg;
    if (d <= 12) { PL.practice.right++; msg = tt('pr.right', { name: PC.labName(name) }); }
    else {
      PL.practice.wrong++;
      const near = PC.LAB_NAMES.map(n => [n, at(n)]).map(([n, q]) => [n, Math.hypot(q[0] - p.pixel.x, q[1] - p.pixel.y)]).sort((x, y) => x[1] - y[1])[0];
      msg = near[1] <= 12 ? tt('pr.close', { name: PC.labName(near[0]) }) : tt('pr.miss');
      f.state.points.splice(f.state.points.indexOf(p), 1);
    }
    PL.practice.points.push({ name, right: d <= 12 });
    setTimeout(() => { const m = $('checkMessage'); m.textContent = msg; m.className = d <= 12 ? 'good' : 'warn'; }, 0);
    if (PL.practice.right >= 4) setTimeout(() => PL.endPractice(), 1200);
  };
  PL.endPractice = async () => {
    if (!PL.practiceFrame) return;
    clearTimeout(PL.practiceTimer);
    PL.practice.status = PL.practice.right >= 4 ? 'completed' : 'ended early'; PL.mark('practice_done');
    URL.revokeObjectURL(PL.practiceFrame.url); PL.practiceFrame = null;
    await PL.ask(tt('pr.end.title'), [tt('pr.end.body', { right: PL.practice.right, wrong: PL.practice.wrong })], [['ok', tt('pr.end.go'), true]]);
    PL.openFrame(PL.frames.find(f => f.status === 'todo') || PL.frames[0]);
  };

  // ---------------------------------------------------------------- 5 Results
  let resIndex = 0, linesOn = true;
  const gradeOf = f => (f.status === 'done' ? PC.assess(f.state.points, CATALOG) : null);
  const badge = f => (f.status === 'skipped' ? ['–', 'b.skipped'] : f.status !== 'done' ? ['·', 'b.notlab'] : gradeOf(f).grade === 'check' ? ['!', 'g.check'] : ['✓', 'g.good']);   // [symbol, text key]
  // ---- players, teams, distances and the top-down view (pitch_lab_players.js, pitch_lab_map.js). Image pixels in f.marks.
  let tool = 'A', pending = null, markNote = '', frameImage = null, gapsOn = false, shirtPick = null;
  const Players = root.PitchPlayers;
  const note = key => () => tt(key);   // markNote is a function so it follows the language
  const noteText = () => (typeof markNote === 'function' ? markNote() : markNote);
  const viewOf = (f, a) => PitchMap.view(a.matrix, f.state.points.map(p => ({ pixel: [p.pixel.x, p.pixel.y], pitch: [CATALOG[p.name].pitch.x, CATALOG[p.name].pitch.y] })));
  const marksOf = (f, a) => PitchMap.measure(viewOf(f, a), f.marks || [], gapsOn);
  function paintFrame(cv, img, f, a, lines, wait) {
    cv.width = f.width; cv.height = f.height; const ctx = cv.getContext('2d'); ctx.drawImage(img, 0, 0);
    if (!a.matrix) return;
    if (lines) Draw.drawOverlay(ctx, a.matrix, f.width, f.height, f.width / 960);
    const s = f.width / 960;
    ctx.save(); ctx.lineWidth = s;
    for (const k of f.marks || []) {
      if (k.t === 'm') continue;
      if (k.box && k.t !== 'x') { ctx.strokeStyle = PitchMap.COLOUR[k.t]; ctx.strokeRect(k.box[0], k.box[1], k.box[2] - k.box[0], k.box[3] - k.box[1]); }
      if (k.t === 'x' && wait !== undefined) {   // a small cross where something was removed, so it can be brought back
        const r = 4 * s; ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.beginPath();
        ctx.moveTo(k.p[0] - r, k.p[1] - r); ctx.lineTo(k.p[0] + r, k.p[1] + r); ctx.moveTo(k.p[0] + r, k.p[1] - r); ctx.lineTo(k.p[0] - r, k.p[1] + r); ctx.stroke();
      }
    }
    ctx.restore();
    PitchMap.drawFrame(ctx, marksOf(f, a), s, wait);
  }
  const teamName = t => (PL.teams[t].name || '').trim() || tt('tm.default', { t });
  const hex2 = rgb => '#' + rgb.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
  function renderTeams() {
    for (const t of ['A', 'B']) {
      const team = PL.teams[t], c = $('shirt' + t);
      if (document.activeElement !== $('name' + t)) $('name' + t).value = team.name;
      c.value = team.rgb ? hex2(team.rgb) : '#808080'; c.classList.toggle('unset', !team.rgb);
      $('pick' + t).setAttribute('aria-pressed', String(shirtPick === t));
    }
  }
  function renderMarks() {
    const f = PL.frames[resIndex], ready = !!f && f.status === 'done', a = ready ? gradeOf(f) : null, on = !!(a && a.matrix);
    $('mapBox').hidden = !on; $('markTools').hidden = !on; $('resImage').classList.toggle('marking', on);
    if (!on) return;
    for (const [id, t] of [['toolA', 'A'], ['toolB', 'B'], ['toolRef', 'ref'], ['toolX', 'x'], ['toolM', 'm']]) $(id).setAttribute('aria-pressed', String(tool === t));
    const marks = f.marks || [];
    $('markUndo').disabled = !(f.undo || []).length && !pending; $('markClear').disabled = !marks.length;
    $('findPlayers').disabled = !!finding || !!detectorBroken; $('findPlayers').textContent = tt(f.detection ? 'r.find.again' : 'r.find');
    $('confirmPlayers').disabled = !marks.some(k => k.t !== 'm' && k.t !== 'x') || !!f.reviewed || !!finding;
    $('confirmPlayers').textContent = tt(f.reviewed ? 'r.confirmed' : 'r.confirm');
    $('gapsBtn').textContent = tt(gapsOn ? 'r.gaps.on' : 'r.gaps.off'); $('gapsBtn').setAttribute('aria-pressed', String(gapsOn));
    renderTeams();
    if (frameImage) paintFrame($('resImage'), frameImage, f, a, linesOn, pending);
    const m = marksOf(f, a), map = $('resMap');
    PitchMap.drawMap(map.getContext('2d'), map.width, map.height, m, Draw.SEGMENTS);
    $('markHint').textContent = noteText() || (shirtPick ? tt('mh.shirt', { team: teamName(shirtPick) }) : pending ? tt('mh.second') : tt('th.' + tool));
    const out = $('mapStats'); out.replaceChildren();
    const unsure = m.players.filter(p => p.team === '?').length;
    if (unsure) out.append(el('p', tt('ms.unsure', { n: unsure })));
    for (const t of ['A', 'B']) {
      const s = m.teams[t], mine = m.players.filter(p => p.team === t);
      if (!mine.length) continue;
      const line = el('p'), head = el('strong', teamName(t) + ' (' + mine.length + '): '); head.style.color = PitchMap.COLOUR[t];
      line.append(head, document.createTextNode(s ? tt('ms.team', { w: PitchMap.metres(s.width, s.rough), d: PitchMap.metres(s.depth, s.rough),
        g: PitchMap.metres(s.widest.metres, s.widest.rough), a: s.widest.a.n, b: s.widest.b.n }) : tt('ms.more')));
      out.append(line, el('p', tt('ms.try', { list: mine.map(p => p.n + ') ' + PitchMap.metres(p.toTry, p.at.rough)).join(', ') }), 'muted'));
    }
  }
  function setTool(t) { tool = t; pending = null; shirtPick = null; markNote = ''; renderMarks(); }
  // One step of history per change, for Undo. Not kept across a reload.
  const remember = f => { (f.undo || (f.undo = [])).push(JSON.stringify([f.marks || [], !!f.reviewed, f.detection || null])); if (f.undo.length > 100) f.undo.shift(); };
  // Median colour of a patch of the frame picture, [x0, y0, x1, y1] in image pixels.
  function patchColour(ctx, r) {
    const x = Math.max(0, Math.floor(r[0])), y = Math.max(0, Math.floor(r[1]));
    return Players.median(ctx.getImageData(x, y, Math.max(1, Math.round(r[2] - r[0])), Math.max(1, Math.round(r[3] - r[1]))).data);
  }
  function pictureContext(img, width, height) {
    const c = document.createElement('canvas'); c.width = width; c.height = height;
    const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.drawImage(img, 0, 0); return ctx;
  }
  function setShirt(t, rgb) {
    PL.teams[t].rgb = rgb.map(Math.round); shirtPick = null; markNote = '';
    for (const f of PL.frames) Players.sortTeams(f, PL.teams);
    if (t === 'A' && !PL.teams.B.rgb) shirtPick = 'B';
    PL.save(); renderMarks();
  }
  function markClick(ev) {
    const f = PL.frames[resIndex]; if (!f || f.status !== 'done') return;
    const a = gradeOf(f), cv = $('resImage'), at = a.matrix && LC.toNative(ev.clientX, ev.clientY, cv.getBoundingClientRect(), f.width, f.height);
    if (!at) return;
    const p = [at.x, at.y], s = f.width / 960, marks = f.marks || (f.marks = []);
    markNote = '';
    // The person under the pointer: whose dot is close, or whose box holds it; the nearest feet win.
    const near = k => Math.hypot(k.p[0] - p[0], k.p[1] - p[1]);
    const hit = marks.filter(k => k.t !== 'm' && (near(k) <= 11 * s || (k.box && p[0] >= k.box[0] && p[0] <= k.box[2] && p[1] >= k.box[1] && p[1] <= k.box[3])))
      .sort((x, y) => near(x) - near(y))[0];
    if (shirtPick) {
      if (!frameImage) return;
      setShirt(shirtPick, patchColour(pictureContext(frameImage, f.width, f.height), hit && hit.box ? Players.torso(hit.box) : [p[0] - 3 * s, p[1] - 3 * s, p[0] + 3 * s, p[1] + 3 * s]));
      return;
    }
    if (tool === 'm') {
      if (!viewOf(f, a)(p)) markNote = note('mk.off');
      else if (!pending) pending = p;
      else { remember(f); marks.push({ t: 'm', p: pending, q: p }); pending = null; }
    } else if (hit) {
      remember(f);
      if (!hit.box && (tool === 'x' || tool === hit.t)) marks.splice(marks.indexOf(hit), 1);   // a hand mark: click again to remove it
      else { hit.t = tool; hit.set = true; }
    } else if (tool === 'x') markNote = note('mk.remove');
    else if (!viewOf(f, a)(p)) markNote = note('mk.feet');
    else { remember(f); marks.push({ t: tool, p }); }
    PL.save(); renderMarks();
  }
  function undoMark() {
    const f = PL.frames[resIndex];
    if (pending) pending = null;
    else if (f && f.undo && f.undo.length) [f.marks, f.reviewed, f.detection] = JSON.parse(f.undo.pop());
    markNote = ''; PL.save(); renderMarks();
  }
  function confirmPlayers() {
    const f = PL.frames[resIndex]; if (!f || $('mapBox').hidden || $('confirmPlayers').disabled) return;
    remember(f); f.reviewed = true; markNote = note('cf.note');
    PL.save(); renderMarks();
  }

  // ---- "Find players": the model runs in a worker loaded from detector/ beside the page. Nothing leaves the computer.
  let detector = null, finding = null, findSeq = 0, detectorBroken = '';
  const findMessage = (key, p, bad) => { const m = $('findMsg'); I18n.set(m, key, p); m.className = bad ? 'error' : ''; };   // key null clears it
  const showBroken = () => findMessage('f.broken', { why: () => tt(detectorBroken.key, detectorBroken.p), hint: () => tt('f.manual') }, true);
  function findFailed(key, p) {   // key: a f.r.* reason
    detectorBroken = { key, p }; finding = null;
    if (detector) { detector.terminate(); detector = null; }
    showBroken(); renderMarks();
  }
  function startDetector() {
    if (detector) return true;
    if (location.protocol === 'file:') { findFailed('f.r.file'); return false; }
    if (!root.Worker || !root.WebAssembly) { findFailed('f.r.old'); return false; }
    try { detector = new Worker('detector/worker.js'); } catch (e) { findFailed('f.r.start'); return false; }
    detector.onerror = () => findFailed('f.r.load');
    detector.onmessage = ev => {
      const d = ev.data;
      if (d.type === 'progress') { findMessage(d.total ? 'f.dl2' : 'f.dl', { got: mb(d.got), total: d.total ? mb(d.total) : '' }); return; }
      if (!finding || d.id !== finding.id) return;
      if (d.type === 'error') findFailed('f.r.run', { msg: d.message.slice(0, 120) }); else finding.done(d);
    };
    return true;
  }
  async function findPlayers() {
    const f = PL.frames[resIndex]; if (!f || f.status !== 'done' || finding || detectorBroken || $('mapBox').hidden) return;
    const a = gradeOf(f); if (!a.matrix || !startDetector()) return;
    const id = ++findSeq, job = finding = { id };
    findMessage('f.finding'); renderMarks();
    const img = new Image(); img.src = f.url; await img.decode();
    const lb = Players.letterbox(f.width, f.height), c = document.createElement('canvas'); c.width = Players.MODEL.width; c.height = Players.MODEL.height;
    const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.fillStyle = 'rgb(114,114,114)'; ctx.fillRect(0, 0, c.width, c.height); ctx.drawImage(img, lb.left, lb.top, lb.dw, lb.dh);
    const rgba = ctx.getImageData(0, 0, c.width, c.height).data;
    if (finding !== job) return;
    job.done = d => {
      finding = null;
      const found = Players.decode(d.data, d.anchors, lb, f.width, f.height), toPitch = viewOf(f, a), source = pictureContext(img, f.width, f.height);
      const people = found.filter(x => { const q = toPitch(Players.feet(x.box)); return q && q.y > -1 && q.y < 70.5; });   // coaches and benches stand just past touch; a player on the line stays
      remember(f);
      const kept = (f.marks || []).filter(k => !k.box);   // replaces what was detected before; hand marks and measurements stay
      const fresh = people.filter(x => { const q = Players.feet(x.box); return !kept.some(k => k.t !== 'm' && Math.hypot(k.p[0] - q[0], k.p[1] - q[1]) <= 11 * f.width / 960); })
        .map(x => { const rgb = patchColour(source, Players.torso(x.box)), t = Players.teamOf(rgb, PL.teams); return { t, auto: t, p: Players.feet(x.box), box: x.box, rgb, conf: x.conf, cls: x.cls }; });
      f.marks = kept.concat(fresh); f.reviewed = false; f.detection = { offPitch: found.length - people.length, provider: d.provider, seconds: d.seconds };
      if (fresh.length) findMessage('f.found', { n: fresh.length }); else findMessage('f.none', { hint: () => tt('f.manual') }, true);
      if (fresh.length && !PL.teams.A.rgb) shirtPick = 'A'; else if (fresh.length && !PL.teams.B.rgb) shirtPick = 'B';
      PL.save(); renderMarks();
    };
    detector.postMessage({ id, model: Players.MODEL.file, rgba, width: c.width, height: c.height }, [rgba.buffer]);
  }
  function renderResults() {
    const done = PL.frames.filter(f => f.status === 'done'), skipped = PL.frames.filter(f => f.status === 'skipped').length;
    const toCheck = done.filter(f => gradeOf(f).grade === 'check').length;
    I18n.set($('resSummary'), done.length === 1 ? 'r.sum.one' : 'r.sum.other', { n: done.length, skipped, good: done.length - toCheck, check: toCheck });
    $('resExport').disabled = !done.length; $('resEdit').disabled = !done.length;
    const box = $('resThumbs'); box.replaceChildren();
    if (!PL.frames[resIndex] || PL.frames[resIndex].status !== 'done') resIndex = Math.max(0, PL.frames.findIndex(f => f.status === 'done'));
    PL.frames.forEach((f, i) => {
      const [sym, wordKey] = badge(f), b = el('button'); b.type = 'button'; b.setAttribute('role', 'option'); b.setAttribute('aria-selected', String(i === resIndex));
      for (const attr of ['title', 'aria-label']) I18n.setAttr(b, attr, 'r.frameTitle', { n: i + 1, word: () => tt(wordKey) });
      const img = el('img'); img.src = f.thumb; img.alt = ''; b.append(img, el('span', sym + ' ' + (i + 1)));
      b.onclick = () => { if (f.status === 'done') { resIndex = i; renderResults(); } else PL.openFrame(f); };
      box.append(b);
    });
    I18n.set($('linesBtn'), linesOn ? 'r.lines.on' : 'r.lines.off'); $('linesBtn').setAttribute('aria-pressed', String(linesOn));
    const f = PL.frames[resIndex], cv = $('resImage');
    pending = null; shirtPick = null; markNote = ''; frameImage = null;
    if (detectorBroken) showBroken(); else findMessage(null); renderMarks();
    $('resEmpty').hidden = !!done.length; cv.hidden = !done.length;
    if (!done.length) { I18n.set($('resEmpty'), 'r.empty'); return; }
    const img = new Image();
    img.onload = () => {
      if (PL.frames[resIndex] !== f) return;   // stepped on while this picture was loading
      frameImage = img; renderMarks(); if ($('mapBox').hidden) paintFrame(cv, img, f, gradeOf(f), linesOn, pending);
    };
    img.src = f.url;
  }
  function resStep(d) { const done = PL.frames.map((f, i) => [f, i]).filter(([f]) => f.status === 'done'); const at = done.findIndex(([, i]) => i === resIndex); const n = done[at + d]; if (n) { resIndex = n[1]; renderResults(); } }
  let checkPromptShown = false;
  async function toExport() {
    const toCheck = PL.frames.filter(f => f.status === 'done' && gradeOf(f).grade === 'check');
    if (toCheck.length && !checkPromptShown) {
      checkPromptShown = true;
      const r = await PL.ask(I18n.tn('tx.title', toCheck.length), [tt('tx.body')], [['fix', tt('tx.fix')], ['send', tt('tx.send'), true]]);
      if (r === 'fix') { PL.openFrame(toCheck[0]); return; }
      if (r !== 'send') return;
    }
    PL.show('export');
  }
  function wireResults() {
    $('resBack').onclick = () => PL.openFrame(PL.frames[resIndex] || PL.frames[0]);
    $('resEdit').onclick = () => { const f = PL.frames[resIndex]; if (f) PL.openFrame(f); };
    $('linesBtn').onclick = () => { linesOn = !linesOn; renderResults(); };
    $('resExport').onclick = toExport;
    for (const [id, t] of [['toolA', 'A'], ['toolB', 'B'], ['toolRef', 'ref'], ['toolX', 'x'], ['toolM', 'm']]) $(id).onclick = () => setTool(t);
    $('resImage').onclick = markClick; $('markUndo').onclick = undoMark;
    $('markClear').onclick = () => { const f = PL.frames[resIndex]; if (!f) return; remember(f); f.marks = []; f.reviewed = false; f.detection = null; pending = null; markNote = ''; PL.save(); renderMarks(); };
    $('findPlayers').onclick = findPlayers; $('confirmPlayers').onclick = confirmPlayers;
    $('gapsBtn').onclick = () => { gapsOn = !gapsOn; renderMarks(); };
    for (const t of ['A', 'B']) {
      $('name' + t).oninput = () => { PL.teams[t].name = $('name' + t).value; PL.save(); renderMarks(); };
      $('shirt' + t).onchange = () => { const v = $('shirt' + t).value; setShirt(t, [1, 3, 5].map(n => parseInt(v.slice(n, n + 2), 16))); };
      $('pick' + t).onclick = () => { shirtPick = shirtPick === t ? null : t; markNote = ''; renderMarks(); };
    }
  }

  // ---------------------------------------------------------------- 6 Export
  const exportable = () => PL.frames.filter(f => f.status === 'done');
  const zipName = () => 'pitchlab-' + PL.code + '.zip';
  function renderExport() {
    if (!PL.code) PL.code = PC.contributionCode(crypto.getRandomValues(new Uint8Array(8)));
    $('codeText').textContent = PL.code;
    $('exportForm').hidden = false; $('exportDone').hidden = true; $('fallback').hidden = true; $('makeZip').hidden = false;
    const box = $('exportFrames'); box.replaceChildren();
    for (const f of exportable()) {
      const lab = el('label'), cb = el('input'); cb.type = 'checkbox'; cb.checked = f.exportIt; cb.onchange = () => { f.exportIt = cb.checked; exportState(); PL.save(); };
      const img = el('img'); img.src = f.thumb; img.alt = '';
      lab.append(cb, img, I18n.mk('span', 'e.frame', { n: PL.frames.indexOf(f) + 1, time: fmtTime(f.time) })); box.append(lab);
    }
    $('zipList').replaceChildren(...[1, 2, 3, 4, 5].map(n => I18n.mk('li', 'zip.' + n)));
    exportState();
  }
  function exportState() {
    const n = exportable().filter(f => f.exportIt).length, bytes = exportable().filter(f => f.exportIt).reduce((s, f) => s + f.blob.size, 0) + 20000;
    $('makeZip').disabled = !n;
    I18n.set($('exportMsg'), n ? null : 'e.tick');
    I18n.set($('zipSize'), n ? 'e.zipSize' : null, { size: mb(bytes) });
    if (bytes > 20 * 1048576) I18n.set($('exportMsg'), 'e.big', { mb: Math.round(bytes / 1048576) });
  }
  const form = () => ({ handle: $('fHandle').value, contact: $('fContact').value, ground: $('fGround').value, date: $('fDate').value,
    filmer: (document.querySelector('input[name=fFilmer]:checked') || {}).value || '', length: $('fLength').value, width: $('fWidth').value,
    publish: $('fPublish').checked, level: (document.querySelector('input[name=fLevel]:checked') || {}).value || '' });
  const hex = buf => Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
  async function sha256Text(text) { return hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))); }
  function browserName() {
    const ua = navigator.userAgent, m = /Edg\/(\d+)/.exec(ua) || /Firefox\/(\d+)/.exec(ua) || /Chrome\/(\d+)/.exec(ua) || /Version\/(\d+).*Safari/.exec(ua);
    const name = /Edg\//.test(ua) ? 'Edge' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome' : /Safari\//.test(ua) ? 'Safari' : 'other';
    return name + (m ? ' ' + m[1] : '');
  }
  // sampler.json: the sampler settings, plus the measurements of spec section 8 (contribution-v1 refuses a session.json).
  async function buildSampler(sent, fm) {
    const pk = PL.pick || {};
    return { schema: 'pitch-lab-sampler-v1', tool_version: PC.TOOL_VERSION,
      sampler: { settings: pk.settings || null, seed: pk.seed === undefined ? null : pk.seed, candidates_read: pk.candidates ? pk.candidates.length : 0,
        relaxed: pk.result ? pk.result.relaxed : null, relax_factor: pk.result ? pk.result.relaxFactor : null, rejected_count: pk.result ? pk.result.rejectedCount : null,
        picked: PL.frames.map(f => ({ frame_id: f.id, time_seconds: f.time, reason: f.reason || '', swapped_in: f.swapped })) },
      session: { schema: 'pitch-lab-session-v1', note: 'Measurements of PITCH_LAB_UX_SPEC section 8. Times are seconds from the start of the session.',
        steps: Object.assign({}, PL.steps, { export: PL.elapsed() }),
        frames: PL.frames.map(f => {
          const a = f.status === 'done' ? PC.assess(f.state.points, CATALOG) : null, c = a && a.check && a.check.status === 'checked' ? a.check : null;
          const loo = c ? c.points.map(r => r.loo_error_m).filter(v => v !== null) : [];
          return { frame_id: f.id, time_seconds: f.time, status: f.status, exported: sent.includes(f), active_seconds: f.m.active_seconds,
            points: f.state.points.length, easy_points: f.state.points.filter(p => PC.EASY.has(p.name)).length, grade: a ? a.grade : null,
            rms_fit_m: c ? c.rms_fit_m : null, worst_loo_m: loo.length ? Math.max(...loo) : null,
            edits: { undo: f.m.undo, deletes: f.m.deletes, nudges: f.m.nudges, renames: f.m.renames, moves_after_hint: f.m.moves_after_hint,
              swap_hints_accepted: f.m.swap_hints_accepted, swap_hints_declined: f.m.swap_hints_declined },
            done_at_4: f.m.done_at_4, warnings_shown: f.m.warnings, skip_reason: f.status === 'skipped' ? f.skipReason : '', skip_other: f.status === 'skipped' ? f.skipOther : '' };
        }),
        skips: PL.skipLog.concat(PL.frames.filter(f => f.status === 'skipped').map(f => ({ time_seconds: f.time, reason: f.skipReason, other_text: f.skipOther || '', swapped: false }))),
        tutorial: PL.tutorial, practice: { status: PL.practice.status, right: PL.practice.right, wrong: PL.practice.wrong, points: PL.practice.points },
        video: PL.video.info ? { duration_seconds: PL.video.info.duration, width: PL.video.info.width, height: PL.video.info.height,
          picking_seconds: pk.seconds || null, seeks_timed_out: pk.timedOut || 0 } : null,
        environment: { browser: browserName(), window: [innerWidth, innerHeight], device_pixel_ratio: devicePixelRatio },
        frames_unticked_at_export: exportable().filter(f => !f.exportIt).length,
        consent_record: { text_version: CFG.consentVersion, text_sha256: await sha256Text(PL.consentEn), boxes: PL.consent ? { filmed: true, agree: true, adult: true } : null,
          level: fm.level || null, contribution_code: PL.code } } };
  }
  async function makeZip() {
    if ($('makeZip').disabled) return;
    const getDl = downloadsCapability();   // asked from this click; resolves null quickly when absent
    const sent = exportable().filter(f => f.exportIt), fm = form();
    $('makeZip').disabled = true; I18n.set($('exportMsg'), 'e.making');
    try {
      if (!root.JSZip) throw new Error('JSZip missing');
      const zip = new root.JSZip(), frames = [];
      for (const f of sent) {
        const buf = await f.blob.arrayBuffer();
        frames.push({ frameId: f.id, time: f.time, width: f.width, height: f.height, sha256: hex(await crypto.subtle.digest('SHA-256', buf)), points: f.state.points, fit: PC.fitExport(f.state.points, CATALOG) });
        zip.file('frames/' + f.id + '.jpg', buf, { binary: true, compression: 'STORE' });
      }
      const labels = PC.buildLabels(frames), consent = PC.buildConsent(fm, CFG.consentVersion, PL.consent ? PL.consent.accepted_at : new Date().toISOString());
      const sampler = await buildSampler(sent, fm);
      const players = root.PitchPlayers.buildPlayers(sent.map(f => ({ frameId: f.id, marks: f.marks, reviewed: f.reviewed, detection: f.detection })), PL.teams);
      PL.lastExport = { labels, consent, sampler, players, frames: sent };
      if (players) zip.file('players.json', JSON.stringify(players, null, 1));
      zip.file('labels.json', JSON.stringify(labels, null, 1)); zip.file('consent.json', JSON.stringify(consent, null, 1)); zip.file('sampler.json', JSON.stringify(sampler, null, 1));
      const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE', mimeType: 'application/zip' });
      PL.zip = { blob, name: zipName() };
      PL.mark('export');
      await offerZip(await getDl);
    } catch (e) {
      $('exportMsg').replaceChildren(I18n.mk('strong', 'e.fail1'), I18n.mk('span', 'e.fail2'));
    } finally { $('makeZip').disabled = false; }
  }
  // Tier 1: the platform's downloads capability (claude.use, when this page runs as a claude.ai artifact).
  let dlPromise = null;
  function downloadsCapability() {
    try {
      if (!root.claude || typeof root.claude.use !== 'function') return Promise.resolve(null);
      if (!dlPromise) dlPromise = Promise.resolve(root.claude.use('downloads')).catch(() => null);
      return Promise.race([dlPromise, sleep(2500).then(() => null)]);   // it can take a minute to say null; do not wait that long
    } catch (e) { return Promise.resolve(null); }
  }
  let zipUrl = null;
  function setMailLink(name, subject) {   // the subject is an identifier and stays English; the body follows the page language
    $('mailLink').href = 'mailto:' + (CFG.sendTo.includes('@') ? encodeURIComponent(CFG.sendTo) : '') + '?subject=' + encodeURIComponent(subject) + '&body=' + encodeURIComponent(tt('e.mailBody', { name }));
  }
  async function offerZip(dl) {
    $('exportForm').hidden = true; $('exportDone').hidden = false; $('makeZip').hidden = true; I18n.set($('exportMsg'), null);
    const name = PL.zip.name, size = mb(PL.zip.blob.size), subject = 'Pitch Lab ' + PL.code;
    I18n.set($('doneLine'), 'e.ready', { name, size });
    I18n.set($('attachLine'), 'e.attach', { name }); I18n.set($('byHandLine'), 'e.byhand.html', { subject }, true);
    setMailLink(name, subject);
    if (zipUrl) URL.revokeObjectURL(zipUrl);
    zipUrl = URL.createObjectURL(PL.zip.blob);   // Tier 2: an ordinary <a download> link (works from disk and on normal hosting)
    const link = $('saveLink'); link.href = zipUrl; link.download = name; I18n.set(link, dl ? 'e.link.or' : 'e.link.save', { size });
    link.className = dl ? '' : 'big'; link.onclick = () => { I18n.set($('doneLine'), 'e.downloaded', { name, size }); };
    $('saveCapability').hidden = !dl;
    $('saveCapability').onclick = async () => {
      try {
        await dl.save({ filename: name, data: PL.zip.blob });
        I18n.set($('doneLine'), 'e.downloaded', { name, size }); I18n.set($('saveNote'), null);
      } catch (e) {
        const code = e && e.code;
        if (code === 'declined') I18n.set($('saveNote'), 'e.declined');
        else if (code === 'rate_limited') I18n.set($('saveNote'), 'e.rate');
        else { $('saveCapability').hidden = true; I18n.set(link, 'e.link.save', { size }); link.className = 'big'; I18n.set($('saveNote'), 'e.unavail'); showFallback(); }
      }
    };
    I18n.set($('saveNote'), 'e.nothingSent');
    const framed = (() => { try { return root.self !== root.top; } catch (e) { return true; } })();
    if (framed && !dl) showFallback();   // inside a frame that cannot hand over files, the link may do nothing: offer tier 3 at once
    (dl ? $('saveCapability') : link).focus({ preventScroll: true });
  }
  // Tier 3: no zip possible here. The three JSON files as text with Copy buttons, and the frames as saveable pictures.
  function showFallback() {
    const ex = PL.lastExport; if (!ex) return;
    $('fallback').hidden = false;
    const texts = $('fallbackTexts'); texts.replaceChildren();
    for (const [file, data] of [['labels.json', ex.labels], ['consent.json', ex.consent], ['sampler.json', ex.sampler]]) {
      const ta = el('textarea'); ta.readOnly = true; ta.value = JSON.stringify(data); ta.setAttribute('aria-label', file);
      const b = I18n.mk('button', 'copy.file', { file }); b.type = 'button'; b.onclick = () => copyText(ta.value, b, ta);
      texts.append(el('h3', file), ta, b);
    }
    const imgs = $('fallbackImages'); imgs.replaceChildren();
    for (const f of ex.frames) { const fig = el('figure'), img = el('img'); img.src = f.url; img.alt = f.id + '.jpg'; fig.append(img, el('figcaption', f.id + '.jpg')); imgs.append(fig); }
  }
  async function copyText(text, button, area) {
    let ok = false;
    try { await navigator.clipboard.writeText(text); ok = true; } catch (e) {
      try { if (area) { area.focus(); area.select(); } ok = document.execCommand('copy'); } catch (e2) { ok = false; }
    }
    if (button) { const back = I18n.hold(button); I18n.set(button, ok ? 'copy.done' : 'copy.manual'); setTimeout(back, 2500); }
  }
  // "Save my pictures": PNGs with the drawn pitch, for the contributor to keep (offered with the same save tiers).
  async function savePictures() {
    const dlp = downloadsCapability(), done = PL.frames.filter(f => f.status === 'done');
    if (!done.length || !root.JSZip) return;
    const zip = new root.JSZip();
    for (const f of done) {
      const img = new Image(); img.src = f.url; await img.decode();
      const c = document.createElement('canvas'), a = PC.assess(f.state.points, CATALOG), n = PL.frames.indexOf(f) + 1;
      paintFrame(c, img, f, a, true, null);
      zip.file('pitch-lab-frame-' + n + '.png', await new Promise(r => c.toBlob(r, 'image/png')));
      if (a.matrix && (f.marks || []).length) {
        const map = document.createElement('canvas'); map.width = 1380; map.height = 990;
        PitchMap.drawMap(map.getContext('2d'), map.width, map.height, marksOf(f, a), Draw.SEGMENTS);
        zip.file('pitch-lab-frame-' + n + '-top-down.png', await new Promise(r => map.toBlob(r, 'image/png')));
      }
    }
    const blob = await zip.generateAsync({ type: 'blob', mimeType: 'application/zip' }), dl = await dlp, name = 'pitch-lab-my-frames.zip';
    const holder = el('p'), link = el('a', tt('pic.save', { name, size: mb(blob.size) }), 'big'); link.href = URL.createObjectURL(blob); link.download = name; holder.append(link);
    if (dl) { const b = el('button', tt('pic.btn', { name }), 'primary'); b.type = 'button'; b.onclick = () => dl.save({ filename: name, data: blob }).catch(() => {}); holder.prepend(b, document.createTextNode(' ')); link.textContent = tt('e.link.or'); link.className = ''; }
    await PL.ask(tt('pic.title'), [tt('pic.body')], [['ok', tt('close'), true]], holder);
  }
  function wireExport() {
    $('expBack').onclick = () => PL.show('results');
    $('makeZip').onclick = makeZip;
    $('copyCode').onclick = () => copyText(PL.code, $('copyCode'));
    $('copySubject').onclick = () => copyText('Pitch Lab ' + PL.code, $('copySubject'));
    $('noFileBtn').onclick = showFallback;
    $('deleteAll').onclick = async () => {
      const r = await PL.ask(tt('d.title'), [tt('d.body')], [['cancel', tt('cancel'), true], ['delete', tt('d.delete')]]);
      if (r !== 'delete') return;
      await Store.clear(); for (const f of PL.frames) URL.revokeObjectURL(f.url);
      PL.frames = []; PL.teams = { A: { name: '', rgb: null }, B: { name: '', rgb: null } }; PL.pick = null; PL.code = null; PL.zip = null; PL.skipLog = []; PL.reached = 1;
      I18n.set($('doneLine'), 'd.done'); await PL.ask(tt('d.done'), [tt('d.done2')], [['ok', tt('ok'), true]]);
      PL.show('welcome');
    };
    for (const id of ['fHandle', 'fContact', 'fGround', 'fDate', 'fLength', 'fWidth']) $(id).addEventListener('input', () => PL.save());
  }

  // ---------------------------------------------------------------- browser storage (IndexedDB; may be unavailable in a sandbox)
  const Store = {
    db: null,
    async open() {
      try {
        if (!root.indexedDB) return false;
        this.db = await new Promise((ok, bad) => { const r = indexedDB.open('pitch-lab', 1); r.onupgradeneeded = () => r.result.createObjectStore('kv'); r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error); setTimeout(() => bad(new Error('timeout')), 4000); });
        return true;
      } catch (e) { this.db = null; return false; }
    },
    tx(mode, fn) { return new Promise((ok, bad) => { try { const t = this.db.transaction('kv', mode), s = t.objectStore('kv'); const r = fn(s); t.oncomplete = () => ok(r && r.result); t.onerror = () => bad(t.error); } catch (e) { bad(e); } }); },
    async get(k) { if (!this.db) return null; try { return await this.tx('readonly', s => s.get(k)); } catch (e) { return null; } },
    async put(k, v) { if (!this.db) return; try { await this.tx('readwrite', s => s.put(v, k)); } catch (e) { /* full or blocked: keep working */ } },
    async clear() { if (!this.db) return; try { await this.tx('readwrite', s => s.clear()); } catch (e) { /* nothing to clear */ } }
  };
  let saveTimer = null, blobsSaved = new Set();
  PL.save = now => {
    if (!Store.db || !PL.frames.length) return;
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      for (const f of PL.frames) if (!blobsSaved.has(f.id)) { await Store.put('blob:' + f.id, f.blob); blobsSaved.add(f.id); }
      const pick = PL.pick ? { settings: PL.pick.settings, seed: PL.pick.seed, timedOut: PL.pick.timedOut, seconds: PL.pick.seconds, result: PL.pick.result,
        candidates: PL.pick.candidates } : null;
      await Store.put('session', { v: 1, elapsed: PL.elapsed(), steps: PL.steps, consent: PL.consent, video: PL.video.info, pick, skipLog: PL.skipLog, code: PL.code,
        tutorial: PL.tutorial, practice: PL.practice, reached: PL.reached,
        frames: PL.frames.map(f => ({ id: f.id, time: f.time, width: f.width, height: f.height, thumb: f.thumb, status: f.status, points: f.state.points, skipReason: f.skipReason,
          skipOther: f.skipOther, dismissed: f.dismissed, m: f.m, swapped: f.swapped, exportIt: f.exportIt, reason: f.reason, marks: f.marks, reviewed: f.reviewed, detection: f.detection })), teams: PL.teams });
    }, now ? 0 : 400);
  };
  async function tryResume() {
    const s = await Store.get('session');
    if (!s || !s.frames || !s.frames.length) return false;
    const done = s.frames.filter(f => f.status === 'done').length;
    const r = await PL.ask(tt('rs.title'), [tt('rs.l1', { done, total: s.frames.length }), tt('rs.l2')], [['go', tt('rs.go'), true], ['over', tt('rs.over')]]);
    if (r !== 'go') { await Store.clear(); return false; }
    const frames = [];
    for (const m of s.frames) {
      const blob = await Store.get('blob:' + m.id); if (!blob) continue;
      blobsSaved.add(m.id);
      frames.push(Object.assign({}, m, { blob, url: URL.createObjectURL(blob), state: LC.newState(m.points), m: Object.assign(newMeasures(), m.m) }));
    }
    if (!frames.length) return false;
    Object.assign(PL, { frames, teams: s.teams || PL.teams, steps: s.steps || {}, consent: s.consent, skipLog: s.skipLog || [], code: s.code, tutorial: s.tutorial, practice: s.practice, reached: s.reached || 4, elapsedBase: s.elapsed || 0, t0: performance.now() });
    PL.video = { ready: false, info: s.video };   // the file itself is not kept: swapping needs it chosen again
    PL.pick = s.pick;
    const next = frames.find(f => f.status === 'todo');
    if (next) PL.openFrame(next); else PL.show('results');
    return true;
  }

  // ---------------------------------------------------------------- device and browser checks, keyboard, start
  function checks() {
    const missing = !(root.HTMLCanvasElement && HTMLCanvasElement.prototype.toBlob) || !(root.crypto && crypto.getRandomValues && crypto.subtle) || !root.Blob || !root.File || !root.HTMLDialogElement;
    const touchOnly = root.matchMedia && matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches;
    if (missing || touchOnly || innerWidth < 1024 || innerHeight < 640) {
      I18n.set($('blockTitle'), missing ? 'blk.old.t' : 'blk.pc.t');
      I18n.set($('blockText'), missing ? 'blk.old.p' : 'blk.pc.p');
      $('block').hidden = false; $('blockCopy').onclick = () => copyText(location.href, $('blockCopy'));
      return false;
    }
    return true;
  }
  const smallWindow = () => { $('smallWin').hidden = !(innerWidth < 1280 || innerHeight < 720); };
  function keydown(ev) {
    if ($('askDialog').open || $('helpDialog').open) return;
    const t = ev.target || {}, typing = LC.typingTarget(t.tagName, t.type, t.isContentEditable);
    if (PL.screen === 'label') { Label.key(ev); return; }
    if (!typing && ev.key === '?') { ev.preventDefault(); PL.help(); return; }
    if (typing || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    if (PL.screen === 'results') {
      const k = ev.key.toLowerCase();
      if (k === 'p' || k === '[') { ev.preventDefault(); resStep(-1); } else if (k === 'n' || k === ']') { ev.preventDefault(); resStep(1); }
      else if (k === 'e') { ev.preventDefault(); $('resEdit').click(); } else if (k === 'v') { ev.preventDefault(); $('linesBtn').click(); }
      else if (k.length === 1 && '1234m'.includes(k)) { ev.preventDefault(); setTool({ 1: 'A', 2: 'B', 3: 'ref', 4: 'x', m: 'm' }[k]); }
      else if (k === 'f') { ev.preventDefault(); findPlayers(); } else if (k === 'c') { ev.preventDefault(); confirmPlayers(); } else if (k === 'z') { ev.preventDefault(); undoMark(); }
      else if (ev.key === 'Enter' && !/^(BUTTON|A|SUMMARY)$/.test(t.tagName)) { ev.preventDefault(); if (!$('resExport').disabled) toExport(); }
      return;
    }
    if (ev.key === 'Enter' && !/^(BUTTON|A|SUMMARY|INPUT)$/.test(t.tagName)) {   // text screens: Enter = the primary button when enabled
      const primary = { welcome: 'startBtn', load: 'findBtn', pick: 'labelBtn', export: 'makeZip' }[PL.screen];
      if (primary && !$(primary).disabled && !$(primary).hidden) { ev.preventDefault(); $(primary).click(); }
    }
    if (LC.pageScrollKey({ key: ev.key, code: ev.code, targetTag: t.tagName, targetType: t.type, inScroller: !!(t.closest && t.closest('.body,#resSide,dialog')) })) ev.preventDefault();
  }
  async function start() {
    PL.consentEn = $('consentText').textContent;   // the consent text as written (English): its hash goes into sampler.json whatever language is shown
    I18n.init({ sendTo: CFG.sendTo, groundsLine: CFG.groundsLine, groundsLineEs: CFG.groundsLineEs });   // picks the language, wires the EN | ES button
    I18n.onChange(() => { if (PL.screen === 'results') renderMarks(); if (PL.zip && PL.code) setMailLink(PL.zip.name, 'Pitch Lab ' + PL.code); });   // the Results words that are drawn by hand; the rest follows its keys
    if (!checks()) return;
    Label.init(PL);
    wireWelcome(); wireLoad(); wirePick(); wireResults(); wireExport();
    drawIllustration();
    $('helpTop').onclick = () => PL.help(); $('helpClose').onclick = () => $('helpDialog').close();
    $('tutorialAgain').onclick = () => { $('helpDialog').close(); if (PL.screen === 'label') Label.showCoach(); };
    window.addEventListener('keydown', keydown);
    window.addEventListener('resize', smallWindow); smallWindow();
    window.addEventListener('beforeunload', ev => { if ((PL.screen === 'label' && Label.hasPending()) || (!Store.db && PL.frames.some(f => f.state.points.length))) { ev.preventDefault(); ev.returnValue = ''; } });
    PL.show('welcome');
    $('bootNote').hidden = true;
    const stored = await Store.open();
    if (!stored) { $('storeWarn').hidden = false; $('storeOk').onclick = () => { $('storeWarn').hidden = true; }; }
    else await tryResume();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})(window);
