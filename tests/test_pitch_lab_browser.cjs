// Drives the built Pitch Lab page in headless Chrome/Edge over the DevTools protocol (no npm packages; Node >= 22),
// with real mouse and key input, from consent to the exported zip. Same approach as test_detection_testset_browser.cjs.
// usage: node test_pitch_lab_browser.cjs <chrome.exe> <pitch-lab.html> <video.mp4> <truth.json> <work dir> <screens dir>
// truth.json: {width, height, clicks: {landmark name: [x, y] image pixels}} from the known homography of the video.
const { spawn } = require('child_process'), fs = require('fs'), path = require('path'), assert = require('node:assert/strict');
const { pathToFileURL } = require('url');
const [chrome, page, video, truthFile, work, screens] = process.argv.slice(2);
const truth = JSON.parse(fs.readFileSync(truthFile, 'utf8'));
const profile = path.resolve(work, 'profile-' + process.pid), downloads = path.resolve(work, 'downloads');
fs.rmSync(downloads, { recursive: true, force: true });   // no stale DevToolsActivePort or zips
fs.mkdirSync(downloads, { recursive: true }); fs.mkdirSync(screens, { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function until(fn, what, ms = 20000) {
  const end = Date.now() + ms;
  for (;;) { let v; try { v = await fn(); } catch (e) { v = null; } if (v) return v; if (Date.now() > end) throw new Error('timeout: ' + what); await sleep(100); }
}
const pageProblems = [];
const SIZES = [[1366, 768], [1280, 720], [1920, 1080], [1536, 864]];

(async () => {
  const proc = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
    '--disable-background-networking', '--disable-sync', '--disable-component-update', '--autoplay-policy=no-user-gesture-required', '--window-size=1366,768', 'about:blank'], { stdio: 'ignore' });
  let ws;
  try {
    const portFile = path.join(profile, 'DevToolsActivePort');
    const port = await until(() => fs.existsSync(portFile) && fs.readFileSync(portFile, 'utf8').split('\n')[0], 'browser start', 30000);
    const target = await until(async () => (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page'), 'page target');
    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
    let n = 0; const waiting = new Map(), problems = pageProblems, requests = [];
    ws.onmessage = m => {
      const d = JSON.parse(m.data);
      if (d.id) { const [ok, bad] = waiting.get(d.id); waiting.delete(d.id); d.error ? bad(new Error(d.error.message)) : ok(d.result); }
      else if (d.method === 'Runtime.exceptionThrown') { const x = d.params.exceptionDetails; problems.push((x.exception?.description || x.text) + ' @' + x.lineNumber + ':' + x.columnNumber); }
      else if (d.method === 'Network.requestWillBeSent') requests.push(d.params.request.url);
      else if (d.method === 'Page.javascriptDialogOpening') problems.push('a native dialog opened: ' + d.params.type);
    };
    const send = (method, params = {}) => new Promise((ok, bad) => { waiting.set(++n, [ok, bad]); ws.send(JSON.stringify({ id: n, method, params })); });
    const js = async expression => {
      const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) throw new Error(expression.slice(0, 80) + ': ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
      return r.result.value;
    };
    await send('Runtime.enable'); await send('Page.enable'); await send('DOM.enable'); await send('Network.enable');
    const size = async ([w, h]) => send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
    await size(SIZES[0]);
    await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: path.resolve(downloads) });
    await send('Page.navigate', { url: pathToFileURL(path.resolve(page)).href });
    await until(() => js("typeof PL !== 'undefined' && PL.screen === 'welcome'"), 'page start').catch(e => { throw new Error(e.message + ' ' + problems.join(' | ')); });
    assert.equal(await js('typeof JSZip'), 'function', 'JSZip available (CDN or the inlined fallback)');

    // ---- helpers: real input events
    const mouse = (type, x, y, extra = {}) => send('Input.dispatchMouseEvent', { type, x, y, ...extra });
    async function clickAt(x, y) { await mouse('mouseMoved', x, y); await mouse('mousePressed', x, y, { button: 'left', buttons: 1, clickCount: 1 }); await mouse('mouseReleased', x, y, { button: 'left', clickCount: 1 }); }
    const centre = sel => js(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return null;if(!e.closest('svg'))e.scrollIntoView({block:'nearest',inline:'nearest'});const r=e.getBoundingClientRect();return r.width?[r.left+r.width/2,r.top+r.height/2]:null})()`);
    async function click(sel) { const c = await until(() => centre(sel), 'visible ' + sel); await clickAt(c[0], c[1]); await sleep(60); }
    const VK = { Enter: 13, Escape: 27, Delete: 46, ArrowRight: 39 };
    async function key(k, modifiers = 0) {
      const code = /^[a-z]$/i.test(k) ? 'Key' + k.toUpperCase() : /^\d$/.test(k) ? 'Digit' + k : k, vk = VK[k] || k.toUpperCase().charCodeAt(0);
      await send('Input.dispatchKeyEvent', { type: 'keyDown', key: k, code, modifiers, windowsVirtualKeyCode: vk, text: k === 'Enter' ? '\r' : undefined });
      await send('Input.dispatchKeyEvent', { type: 'keyUp', key: k, code, modifiers, windowsVirtualKeyCode: vk });
      await sleep(80);
    }
    let shotNo = 0;
    async function shot(name) {
      await sleep(250);
      const r = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(path.join(screens, String(++shotNo).padStart(2, '0') + '-' + name + '.png'), Buffer.from(r.data, 'base64'));
    }
    // The one-window rule: the document never scrolls and never overflows the window.
    let scrollChecks = 0;
    async function noScroll(where) {
      await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 300, y: 300, deltaX: 0, deltaY: 600 });   // try to scroll it
      await key('PageDown').catch(() => {});
      await sleep(60);
      const s = await js('({top: document.scrollingElement.scrollTop, left: document.scrollingElement.scrollLeft, sh: document.scrollingElement.scrollHeight, sw: document.scrollingElement.scrollWidth, ih: innerHeight, iw: innerWidth})');
      assert.equal(s.top, 0, where + ': page scrolled'); assert.equal(s.left, 0, where + ': page scrolled sideways');
      assert.ok(s.sh <= s.ih && s.sw <= s.iw, `${where}: page overflows the window (${s.sw}x${s.sh} > ${s.iw}x${s.ih})`);
      scrollChecks++;
    }
    const screenIs = name => js(`PL.screen === '${name}'`);
    const ask = () => js("document.getElementById('askDialog').open && document.getElementById('askTitle').textContent");
    async function answer(label) { await until(ask, 'dialog'); await click(`#askActions button:nth-child(${label})`); await sleep(150); }

    // ---- 1 Welcome + consent
    await noScroll('welcome'); await shot('welcome');
    assert.equal(await js("document.getElementById('cFilmed').disabled"), true, 'first box locked until the consent text was opened');
    await click('#consentFold > summary');
    await shot('welcome-consent-open');
    await click('#cFilmed'); await click('#cAgree');
    assert.equal(await js("document.getElementById('startBtn').disabled"), true, 'Start needs all three boxes');
    assert.match(await js("document.getElementById('startMissing').textContent"), /18 or older/);
    await click('#cAdult'); await noScroll('welcome ticked');
    await click('#startBtn');
    await until(() => screenIs('load'), 'load screen');

    // ---- 2 Load video (the file input, as a person choosing a file would)
    const { root } = await send('DOM.getDocument');
    const { nodeId } = await send('DOM.querySelector', { nodeId: root.nodeId, selector: '#fileInput' });
    await send('DOM.setFileInputFiles', { nodeId, files: [path.resolve(video)] });
    await until(() => js("!document.getElementById('findBtn').disabled || document.querySelector('#vidMsg .error')"), 'video opened', 60000);
    const vidError = await js("(document.querySelector('#vidMsg .error')||{}).textContent || ''");
    assert.equal(vidError, '', 'the browser played the synthetic H.264 video');
    assert.match(await js("document.getElementById('vidFacts').textContent"), /1280 x 720/);
    await noScroll('load'); await shot('load-video');

    // ---- 3 Picking frames
    await click('#findBtn');
    await until(() => js("Number(document.getElementById('pickBar').value) >= 30"), 'picking progress', 120000);
    await noScroll('picking'); await shot('picking-progress');
    await until(() => js("!document.getElementById('labelBtn').disabled"), 'picking done', 600000);
    const frames = await js('PL.frames.map(f => ({id: f.id, time: f.time, w: f.width, h: f.height}))');
    assert.equal(frames.length, 12, '12 frames from a 90 s video');
    assert.ok(frames.every(f => f.w === truth.width && f.h === truth.height), 'frames at native size');
    const times = frames.map(f => f.time);
    assert.ok(Math.max(...times) - Math.min(...times) > 45, 'frames spread across the video');
    await noScroll('picking done'); await shot('picking-done');
    // swap one frame from the picker (sampler.swapCandidate)
    const before = await js('PL.frames[3].time');
    await click('#thumbs .thumb:nth-child(4)');
    await until(async () => (await js('PL.frames[3].time')) !== before, 'swap in the picker');

    // ---- practice on a drawn pitch: one wrong name, then 4 right
    await click('#labelBtn');
    assert.match(await until(ask, 'practice prompt'), /practice/);
    await answer(1);
    await until(() => js("PL.screen==='label' && !!PL.practiceFrame"), 'practice frame');
    await sleep(300);
    const imageToScreen = (x, y) => js(`(()=>{const c=document.getElementById('image'),r=c.getBoundingClientRect();return [r.left+${x}*r.width/c.width, r.top+${y}*r.height/c.height]})()`);
    async function place(name, x, y) {
      const s = await imageToScreen(x, y);
      await clickAt(s[0], s[1]); await sleep(60);
      await click(`#diagram g.cell[data-name="${name}"]`);
    }
    const practiceAt = name => js(`(()=>{const p=PL.catalog['${name}'].pitch;return PitchFit.applyH(PL.practiceFrame.G,[p.x,p.y])})()`);
    let q = await practiceAt('halfway_x_touchline_a');
    await place('ten_m_a_x_touchline_a', q[0], q[1]);
    assert.match(await js("document.getElementById('checkMessage').textContent"), /^Close, but that crossing is the halfway line x far touchline/);
    await shot('practice-feedback');
    for (const name of ['halfway_x_touchline_a', 'twenty_two_a_x_touchline_a', 'halfway_x_fifteen_m_touch_a', 'twenty_two_b_x_touchline_a']) {
      q = await practiceAt(name); await place(name, q[0], q[1]);
    }
    await until(ask, 'practice finished'); await noScroll('practice end');
    await answer(1);
    await until(() => js("PL.screen==='label' && !PL.practiceFrame"), 'first real frame');
    await sleep(400);

    // ---- 4 label frame 1 with the tutorial showing; 2 with keys; frame 3 skipped with a reason
    assert.equal(await js("document.getElementById('coach').hidden"), false, 'tutorial on the first frame');
    await noScroll('label tutorial'); await shot('label-tutorial');
    async function labelFrame(useKeys) {
      for (const [i, name] of Object.keys(truth.clicks).entries()) {
        const [x, y] = truth.clicks[name], s = await imageToScreen(x, y);
        await clickAt(s[0], s[1]); await sleep(50);
        if (useKeys && name.includes('_x_')) {   // 1-9 then 1-6
          const X = ['goal_line_a', 'five_m_a', 'twenty_two_a', 'ten_m_a', 'halfway', 'ten_m_b', 'twenty_two_b', 'five_m_b', 'goal_line_b'];
          const Y = ['touchline_a', 'five_m_touch_a', 'fifteen_m_touch_a', 'fifteen_m_touch_b', 'five_m_touch_b', 'touchline_b'];
          const [xl, yl] = name.split('_x_'); await key(String(X.indexOf(xl) + 1)); await key(String(Y.indexOf(yl) + 1));
        } else await click(`#diagram g.cell[data-name="${name}"]`);
        if (i === 3) { await noScroll('label 4 points'); }
      }
    }
    await labelFrame(false);
    const st = await js('PitchLabel.state()');
    assert.equal(st.points.length, 7);
    assert.match(st.feedback, /^Good: your 7 points agree/);
    await noScroll('label points'); await shot('label-points');
    await key('Enter', 2);   // Ctrl+Enter
    await until(() => js("!document.getElementById('afterCard').hidden"), 'after-frame card');
    assert.match(await js("document.getElementById('afterTitle').textContent"), /Frame 1 done: good fit/);
    await noScroll('after card'); await shot('label-after-frame');
    await key('Enter');
    await until(() => js("PitchLabel.state().points.length === 0 && !PitchLabel.state().after"), 'frame 2').catch(async e => { throw new Error(e.message + ' ' + JSON.stringify(await js('({s: PitchLabel.state(), screen: PL.screen, active: document.activeElement && document.activeElement.outerHTML.slice(0, 120), todo: PL.frames.map(f => f.status)})'))); });
    await sleep(300);
    await labelFrame(true);
    assert.equal((await js('PitchLabel.state()')).points.length, 7, 'keyboard naming');
    await click('#doneBtn');
    await until(() => js("!document.getElementById('afterCard').hidden"), 'after card 2');
    await key('Enter'); await sleep(300);
    // frame 3: an E-FIT-1 refusal, then skip with a reason
    await click('#doneBtn');
    assert.match(await js("document.getElementById('checkMessage').textContent"), /Place at least 4 points/);
    await key('u'); await until(() => js("!document.getElementById('skipBox').hidden"), 'skip chooser');
    await noScroll('skip'); await shot('label-skip-reasons');
    await click('#skipReasons button:nth-child(2)');   // Too blurry
    assert.equal(await js("PitchLabel.current().status"), 'skipped');
    await click('#skipReasons button:nth-child(2)');   // Just skip
    await sleep(300);
    // Finish now
    await click('#finishBtn'); assert.match(await until(ask, 'finish prompt'), /Finish with 2 frames done/);
    await answer(2);
    await until(() => screenIs('results'), 'results');

    // ---- 5 Results
    assert.match(await js("document.getElementById('resSummary').textContent"), /2 frames labelled, 1 skipped\. 2 good fit, 0 to check/);
    await noScroll('results'); await shot('results');
    await key('v'); assert.match(await js("document.getElementById('linesBtn').textContent"), /Off/); await key('v');
    // mark players and measure on the selected frame: known pitch spots, so the metres are known
    await sleep(300);
    const mark = async (x, y) => {
      const p = truth.marks[x + ',' + y], s = await js(`(()=>{const c=document.getElementById('resImage'),r=c.getBoundingClientRect();return [r.left+${p[0]}*r.width/c.width, r.top+${p[1]}*r.height/c.height]})()`);
      await clickAt(s[0], s[1]); await sleep(80);
    };
    for (const [x, y] of [[40, 12], [41, 25], [39, 34], [40, 52]]) await mark(x, y);
    await key('2');
    for (const [x, y] of [[50, 16], [52, 30], [51, 47]]) await mark(x, y);
    await key('m'); await mark(22, 40); await mark(40, 40);
    await noScroll('results marked'); await shot('results-map');
    const stats = await js("document.getElementById('mapStats').textContent");
    const width = t => Number(stats.match(new RegExp("Team " + t + " \\([0-9]+\\): width ([0-9.]+) m"))[1]);
    assert.ok(Math.abs(width("A") - 40) < 0.5 && Math.abs(width("B") - 31) < 0.5, stats);
    const kept = () => js("PL.frames.reduce((n, f) => n + (f.marks || []).length, 0)");
    assert.equal(await kept(), 8); await key('z'); assert.equal(await kept(), 7); await key('1');
    await key('Enter');
    await until(() => screenIs('export'), 'export');

    // ---- 6 Export: tier 2 (<a download>) first
    await click('#fHandle'); await send('Input.insertText', { text: 'browser test' });
    await click('#fGround'); await send('Input.insertText', { text: 'Synthetic Park' });
    await click('input[name=fFilmer][value=me]');
    await js('document.activeElement.blur()');
    await noScroll('export'); await shot('export-form');
    await click('#makeZip');
    await until(() => js("!document.getElementById('exportDone').hidden"), 'zip made', 60000);
    assert.equal(await js("document.getElementById('saveCapability').hidden"), true, 'no platform capability outside claude.ai');
    const files = () => fs.readdirSync(downloads).filter(f => f.endsWith('.zip'));
    await click('#saveLink');
    const zipFile = await until(() => files()[0], 'download', 30000);
    await until(() => { try { return fs.statSync(path.join(downloads, zipFile)).size > 1000 && !fs.readdirSync(downloads).some(f => f.endsWith('.crdownload')); } catch (e) { return false; } }, 'download complete');
    assert.match(zipFile, /^pitchlab-PL-[A-Z2-9]{4}-[A-Z2-9]{4}\.zip$/);
    assert.match(await js("document.getElementById('doneLine').textContent"), /Downloaded: pitchlab-PL-/);
    await noScroll('export done'); await shot('export-done');
    // tier 3: the copy-and-save fallback
    await click('#noFileBtn');
    assert.equal(await js("document.querySelectorAll('#fallbackTexts textarea').length"), 3);
    const labelsText = JSON.parse(await js("document.querySelector('#fallbackTexts textarea').value"));
    assert.equal(labelsText.schema, 'contribution-v1');
    assert.equal(await js("document.querySelectorAll('#fallbackImages img').length"), 2);
    await noScroll('export fallback'); await shot('export-fallback');
    // tier 1: a stand-in for the platform capability (claude.use('downloads')) receives the zip from a click
    await js(`window.claude = { use: async name => name === 'downloads' ? { save: async req => { window.__saved = { filename: req.filename, size: req.data.size }; return { status: 'saved' }; } } : null }`);
    await click('#expBack'); await until(() => screenIs('results'), 'back to results'); await key('Enter');
    await until(() => screenIs('export'), 'export again');
    await click('#makeZip');
    await until(() => js("!document.getElementById('saveCapability').hidden"), 'capability button');
    await click('#saveCapability');
    const saved = await until(() => js('window.__saved'), 'capability save');
    assert.match(saved.filename, /^pitchlab-PL-.*\.zip$/); assert.ok(saved.size > 1000);
    assert.equal(files().length, 1, 'tier 1 does not also download through the link');

    // ---- every screen at the other window sizes: never scrolls
    for (const sz of SIZES.slice(1)) {
      await size(sz); await sleep(200);
      for (const scr of ['welcome', 'load', 'pick', 'results', 'export']) { await js(`PL.show('${scr}')`); await noScroll(scr + ' ' + sz.join('x')); }
      await js('PL.openFrame(PL.frames[0])'); await sleep(200); await noScroll('label ' + sz.join('x'));
      await js("document.getElementById('helpDialog').showModal()"); await noScroll('help ' + sz.join('x')); await js("document.getElementById('helpDialog').close()");
    }
    await size(SIZES[0]); await js('PL.openFrame(PL.frames[0])'); await sleep(200);
    await key('?'); await until(() => js("document.getElementById('helpDialog').open"), 'help'); await shot('help'); await key('Escape');

    const external = requests.filter(u => !/^(file|blob|data):/.test(u));
    assert.ok(external.every(u => u.startsWith('https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/')), 'only the pinned CDN was contacted: ' + external.join(', '));
    assert.deepEqual(problems, [], 'no page exceptions or native dialogs');
    console.log(`browser checks passed (${scrollChecks} no-scroll checks at ${SIZES.map(s => s.join('x')).join(', ')}; ${shotNo} screenshots; CDN requests: ${external.length})`);
    await Promise.race([send('Browser.close').catch(() => {}), sleep(3000)]);
  } finally {
    if (ws) ws.close();
    proc.kill();
  }
})().then(() => process.exit(0), e => { console.error(e.stack || e.message); if (pageProblems.length) console.error('page problems: ' + pageProblems.join(' | ')); process.exit(1); });
