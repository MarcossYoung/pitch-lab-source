// Pitch Lab video access: the file is opened from disk through an object URL on a hidden <video>; frames are read by
// seeking and drawing to a canvas. Nothing is uploaded. Every wait has a timeout and a plain error id (spec section 4).
(function (root) {
  'use strict';
  const S = root.PitchSampler;
  const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv)$/i;
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // Resolve on the first of the named events, or with 'timeout' after ms.
  function once(target, events, ms) {
    return new Promise(resolve => {
      let done = false;
      const finish = v => { if (done) return; done = true; clearTimeout(timer); events.forEach(e => target.removeEventListener(e, handlers[e])); resolve(v); };
      const handlers = {};
      events.forEach(e => { handlers[e] = () => finish(e); target.addEventListener(e, handlers[e]); });
      const timer = setTimeout(() => finish('timeout'), ms);
    });
  }
  // Safari can report 'seeked' before the new picture is drawable: give it two paints (the timer covers hidden tabs).
  const painted = () => new Promise(r => { const t = setTimeout(r, 100); requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(t); r(); })); });
  // Safari may not decode any picture until the video has been played once. Muted inline play needs no click.
  async function prime(video) {
    try { const p = video.play(); if (p) await Promise.race([p, sleep(3000)]); } catch (e) { /* seeking may still work */ }
    video.pause();
  }
  // Seek and wait until the new frame can be drawn. false on timeout or error.
  async function seek(video, t, ms) {
    if (Math.abs(video.currentTime - t) < 1e-3 && video.readyState >= 2) return true;
    video.currentTime = t;
    const r = await once(video, ['seeked', 'error'], ms || 10000);
    if (r !== 'seeked') return false;
    if (video.readyState < 2) { const r2 = await once(video, ['loadeddata', 'canplay'], 3000); if (r2 === 'timeout') return false; }
    await painted();
    return true;
  }
  function draw(video, w, h) {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.drawImage(video, 0, 0, w, h);
    return c;
  }
  // "No picture" test: near-black and flat (mean < 8/255, almost no variance).
  function looksBlack(canvas) {
    const d = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let sum = 0, sq = 0; const n = d.length / 4;
    for (let i = 0; i < d.length; i += 4) { const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; sum += l; sq += l * l; }
    const mean = sum / n; return mean < 8 && sq / n - mean * mean < 2;
  }
  // Opens and checks a file (spec 1.4, in order). Returns {ok, error?: 'E-VID-1|2|3', warnings: [...], info, preview}.
  async function openVideo(video, file) {
    if (!(String(file.type || '').startsWith('video/') || VIDEO_EXT.test(file.name || ''))) return { ok: false, error: 'E-VID-1' };
    if (video.src) { try { URL.revokeObjectURL(video.src); } catch (e) { /* nothing to free */ } }
    video.removeAttribute('src'); video.load();
    video.src = URL.createObjectURL(file);
    const meta = await once(video, ['loadedmetadata', 'error'], 15000);
    if (meta !== 'loadedmetadata' || !(video.duration > 0) || !isFinite(video.duration)) return { ok: false, error: 'E-VID-2' };
    if (!video.videoWidth || !video.videoHeight) return { ok: false, error: 'E-VID-3' };
    await prime(video);
    let preview = null, black = 0;
    for (const at of [0.1, 0.5]) {
      if (!(await seek(video, video.duration * at, 10000))) return { ok: false, error: 'E-VID-2' };
      const c = draw(video, 160, 90); if (!preview) preview = c;
      if (looksBlack(c)) black++;
    }
    if (black === 2) return { ok: false, error: 'E-VID-3' };
    const info = { duration: video.duration, width: video.videoWidth, height: video.videoHeight };
    const warnings = [];
    if (info.duration < 60) warnings.push('W-VID-1');
    if (info.height < 720) warnings.push('W-VID-2');
    return { ok: true, info, warnings, preview };
  }
  // Full-resolution frame at time t: native size up to 1920 px wide, JPEG quality 0.92. All clicks are made on this image.
  async function captureFrame(video, t) {
    if (!(await seek(video, t, 10000))) return null;
    const w = Math.min(1920, video.videoWidth), h = Math.round(video.videoHeight * w / video.videoWidth);
    const c = draw(video, w, h);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.92));
    return blob ? { blob, width: w, height: h, time: t } : null;
  }
  // The frame-picker job: candidateTimes -> 160x90 thumbs -> thumbFeatures -> chooseFrames, one seek per slice so the page
  // stays responsive. onProgress({k, total, timedOut, picked, eta}) after every seek. stop() returns true to stop early.
  async function pickFrames(video, duration, pick, seed, onProgress, stop) {
    const settings = Object.assign({}, S.DEFAULTS, { pick });
    const times = S.candidateTimes(duration, settings, seed), candidates = [], started = performance.now();
    let timedOut = 0, result = { picked: [] };
    for (let k = 0; k < times.length; k++) {
      if (stop && stop()) break;
      const t0 = performance.now(), ok = await seek(video, times[k], 10000);
      if (!ok) timedOut++;
      else {
        const c = draw(video, settings.thumbWidth, settings.thumbHeight);
        const px = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        candidates.push({ time: times[k], features: S.thumbFeatures(px, c.width, c.height), thumb: c.toDataURL('image/jpeg', 0.7) });
      }
      if (k % 6 === 5 || k === times.length - 1) result = S.chooseFrames(candidates, settings);
      const avg = (performance.now() - started) / (k + 1);
      if (onProgress) onProgress({ k: k + 1, total: times.length, timedOut, picked: result.picked, candidates, eta: k >= 9 ? avg * (times.length - k - 1) / 1000 : null, last: performance.now() - t0 });
      await sleep(0);
    }
    result = S.chooseFrames(candidates, settings);
    return { result, candidates, settings, seed, timedOut, seconds: (performance.now() - started) / 1000 };
  }
  root.PitchVideo = { openVideo, captureFrame, pickFrames, seek };
})(window);
