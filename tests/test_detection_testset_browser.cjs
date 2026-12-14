// Drives the built labeling page in headless Chrome over the DevTools protocol (no dependencies, Node >= 22).
// Mouse, wheel and key input are real browser input events. Uses a throwaway browser profile.
// usage: node test_detection_testset_browser.cjs <chrome.exe> <index.html> <work dir> [--screenshots]
// Writes <work dir>/downloads/*.json (a partial export, then one with every frame complete).
const {spawn} = require('child_process'), fs = require('fs'), path = require('path'), assert = require('node:assert/strict');
const {pathToFileURL} = require('url');
const [chrome, page, work, ...flags] = process.argv.slice(2);
const shots = flags.includes('--screenshots');
const profile = path.join(work, 'profile'), downloads = path.join(work, 'downloads');
fs.mkdirSync(downloads, {recursive: true});
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function until(fn, what, ms = 15000) {
  const end = Date.now() + ms;
  for (;;) { const v = await fn(); if (v) return v; if (Date.now() > end) throw new Error('timeout: ' + what); await sleep(50); }
}

(async () => {
  const proc = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--no-default-browser-check', '--disable-background-networking', '--disable-sync', '--disable-component-update',
    '--window-size=1600,900', 'about:blank'], {stdio: 'ignore'});
  let ws;
  try {
    const portFile = path.join(profile, 'DevToolsActivePort');
    const port = await until(() => fs.existsSync(portFile) && fs.readFileSync(portFile, 'utf8').split('\n')[0], 'chrome start', 30000);
    const target = await until(async () => (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page'), 'page target');
    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
    let n = 0; const waiting = new Map(), problems = [];
    ws.onmessage = m => {
      const d = JSON.parse(m.data);
      if (d.id) { const [ok, bad] = waiting.get(d.id); waiting.delete(d.id); d.error ? bad(new Error(d.error.message)) : ok(d.result); }
      else if (d.method === 'Runtime.exceptionThrown') problems.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
    };
    const send = (method, params = {}) => new Promise((ok, bad) => { waiting.set(++n, [ok, bad]); ws.send(JSON.stringify({id: n, method, params})); });
    const js = async expression => {
      const r = await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result.value;
    };
    await send('Runtime.enable'); await send('Page.enable'); await send('DOM.enable');
    await send('Emulation.setDeviceMetricsOverride', {width: 1600, height: 900, deviceScaleFactor: 1, mobile: false});
    await send('Browser.setDownloadBehavior', {behavior: 'allow', downloadPath: path.resolve(downloads)});
    const ready = () => until(() => js("typeof imgOk !== 'undefined' && imgOk && cv.width !== 300"), 'image shown');
    await send('Page.navigate', {url: pathToFileURL(path.resolve(page)).href});
    await ready(); await sleep(300); await js('fit()');

    const origin = await js('(()=>{const r=cv.getBoundingClientRect();return [r.left,r.top]})()');
    const mouse = (type, p, extra = {}) => send('Input.dispatchMouseEvent', {type, x: p[0] + origin[0], y: p[1] + origin[1], ...extra});
    const move = p => mouse('mouseMoved', p);
    async function drag(a, b, button = 'left') {
      const buttons = {left: 1, right: 2}[button];
      await move(a); await mouse('mousePressed', a, {button, buttons, clickCount: 1});
      await mouse('mouseMoved', [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], {button, buttons});
      await mouse('mouseMoved', b, {button, buttons});
      await mouse('mouseReleased', b, {button, buttons: 0, clickCount: 1});
    }
    async function click(p) { await move(p); await mouse('mousePressed', p, {button: 'left', buttons: 1, clickCount: 1}); await mouse('mouseReleased', p, {button: 'left', clickCount: 1}); }
    const VK = {Escape: 27, Delete: 46, ArrowRight: 39};
    async function key(k, modifiers = 0) {
      const code = /^[a-z]$/i.test(k) ? 'Key' + k.toUpperCase() : /^\d$/.test(k) ? 'Digit' + k : k;
      const vk = VK[k] || k.toUpperCase().charCodeAt(0);
      await send('Input.dispatchKeyEvent', {type: 'keyDown', key: k, code, modifiers, windowsVirtualKeyCode: vk});
      await send('Input.dispatchKeyEvent', {type: 'keyUp', key: k, code, modifiers, windowsVirtualKeyCode: vk});
    }
    async function pressButton(id) {
      const p = await js(`(()=>{const r=document.getElementById('${id}').getBoundingClientRect();return [r.left+r.width/2,r.top+r.height/2]})()`);
      await click([p[0] - origin[0], p[1] - origin[1]]);
    }
    async function shot(name) {
      if (!shots) return;
      await sleep(150);
      const r = await send('Page.captureScreenshot', {format: 'png'});
      fs.writeFileSync(path.join(work, name + '.png'), Buffer.from(r.data, 'base64'));
    }
    const S = () => js('state()');
    const screen = p => js(`toScreen(${JSON.stringify(p)})`);
    await shot('1-fit');

    // Zoom keeps the image point under the cursor; 1:1 is one image pixel per device pixel; right drag pans.
    const at = [500, 350];
    const before = await js(`toImage(${JSON.stringify(at)})`), s0 = await js('view.s');
    await move(at); await mouse('mouseWheel', at, {deltaX: 0, deltaY: -1200});
    await until(async () => await js('view.s') > s0 * 3, 'wheel zoom');
    const after = await js(`toImage(${JSON.stringify(at)})`);
    assert(Math.hypot(after[0] - before[0], after[1] - before[1]) < 1, 'zoom is anchored at the cursor');
    assert.equal(await js('ctx.imageSmoothingEnabled'), false, 'nearest-neighbour when magnified');
    const x0 = await js('view.x');
    await drag([600, 400], [650, 400], 'right');
    assert(Math.abs(await js('view.x') - x0 - 50) < 1, 'right drag pans');
    await key('o'); assert.equal(await js('view.s*devicePixelRatio'), 1, '1:1');
    await shot('2-one-to-one');
    await key('f');

    // Accept one suggestion by clicking it: pick one that is the smallest thing under its own centre.
    const clickable = () => js(`(()=>{for(const s of visibleSuggestions()){const c=toScreen([(s.box[0]+s.box[2])/2,(s.box[1]+s.box[3])/2]);
      const h=hits(c)[0];if(h&&h.kind==='suggestion'&&h.id===s.id)return {s,c}}return null})()`);
    const total = await js('pending().length');
    assert(total >= 3, 'the first frame needs at least 3 suggestions');
    const first = await clickable();
    await click(first.c);
    let st = await S();
    assert.equal(st.boxes.length, 1); assert.equal(st.boxes[0].suggestion_id, first.s.id); assert.equal(st.boxes[0].accept_method, 'single');
    assert.deepEqual(st.boxes[0].box, first.s.box);
    // A accepts the hovered suggestion; X rejects the hovered one.
    const second = await clickable(); await move(second.c); await key('a');
    assert.equal((await S()).boxes.length, 2, 'A accepts the hovered suggestion');
    const third = await clickable(); await move(third.c); await key('x');
    st = await S(); assert.deepEqual(st.rejected, [third.s.id], 'X rejects the hovered suggestion');
    assert.equal(await js('pending().length'), total - 3);

    // Zoom in on an empty spot and draw a 22 x 28 image px player box.
    const spot = await js(`(()=>{const f=frame(),all=state().boxes.map(b=>b.box).concat(f.suggest.map(s=>s.box));
      for(let y=f.h-90;y>40;y-=40)for(let x=40;x<f.w-80;x+=40)if(!all.some(b=>x<b[2]+20&&x+60>b[0]-20&&y<b[3]+20&&y+60>b[1]-20))return [x,y]})()`);
    await js(`(()=>{const [w,h]=[stage.clientWidth,stage.clientHeight];view.s=8;view.x=w/2-(${spot[0]}+30)*8;view.y=h/2-(${spot[1]}+30)*8;draw()})()`);
    const want = [spot[0] + 10, spot[1] + 10, spot[0] + 32, spot[1] + 38];
    await drag(await screen([want[0], want[1]]), await screen([want[2], want[3]]));
    st = await S(); const drawn = st.boxes[2];
    assert.equal(drawn.cls, 'player'); assert.equal(drawn.suggestion_id, null);
    drawn.box.forEach((v, i) => assert(Math.abs(v - want[i]) <= 0.2, `drawn coordinate ${v} vs ${want[i]}`));
    // Select, resize by the south-east handle, move, nudge, change class, delete, undo.
    const mid = [(want[0] + want[2]) / 2, (want[1] + want[3]) / 2];
    await click(await screen(mid));
    assert.equal(await js('sel && sel.id'), drawn.id, 'click selects');
    await drag(await screen([want[2], want[3]]), await screen([want[2] + 4, want[3] + 6]));
    let box = (await S()).boxes[2].box;
    assert(Math.abs(box[2] - want[2] - 4) <= 0.2 && Math.abs(box[3] - want[3] - 6) <= 0.2, 'resize');
    await drag(await screen(mid), await screen([mid[0] + 5, mid[1]]));
    box = (await S()).boxes[2].box; assert(Math.abs(box[0] - want[0] - 5) <= 0.2, 'move');
    await key('ArrowRight'); assert(Math.abs((await S()).boxes[2].box[0] - box[0] - 1) < 0.05, 'nudge');
    await key('3'); assert.equal((await S()).boxes[2].cls, 'substitute', 'class key changes the selected box');
    await shot('3-zoomed-selected');
    await key('Delete'); assert.equal((await S()).boxes.length, 2, 'delete');
    await key('z', 2); assert.equal((await S()).boxes.length, 3, 'undo');
    await key('Escape');

    // Edit an accepted suggestion (class only): it must export as edited.
    await js(`(()=>{sel={kind:'box',id:state().boxes[1].id}})()`);
    const newClass = (await S()).boxes[1].cls === 'referee' ? '1' : '2';
    await key(newClass); await key('Escape');

    // Ignore region.
    await key('5');
    await drag(await screen([spot[0] + 40, spot[1] + 40]), await screen([spot[0] + 58, spot[1] + 55]));
    assert.equal((await S()).ignore.length, 1, 'ignore region');
    await key('1');

    // Completion needs a ball answer and an explicit confirmation.
    await pressButton('complete');
    assert((await js("modalBody.textContent")).includes('Not complete'), 'refused without a ball answer');
    await pressButton('modalNo');
    assert.equal((await S()).complete, false);
    await pressButton('noball'); assert.equal((await S()).noBall, true);
    await pressButton('complete'); await shot('4-complete-dialog');
    assert.equal((await S()).complete, false, 'opening the dialog does not complete the frame');
    await pressButton('modalYes'); assert.equal((await S()).complete, true);
    // Any edit withdraws completion; drawing a ball clears "no ball".
    await key('4');
    await drag(await screen([spot[0] + 2, spot[1] + 45]), await screen([spot[0] + 9, spot[1] + 52]));
    st = await S(); assert.equal(st.complete, false, 'edit withdraws completion'); assert.equal(st.noBall, false);
    await pressButton('noball'); assert.equal((await S()).noBall, false, 'cannot tick no-ball with a ball boxed');
    await pressButton('complete'); await pressButton('modalYes'); assert.equal((await S()).complete, true);
    await key('1');

    // Bulk accept on the second frame asks first.
    await key('n'); await ready(); await sleep(150);
    const open = await js('visibleSuggestions().length');
    await key('A', 8);
    assert.equal((await S()).boxes.length, 0, 'bulk waits for confirmation');
    await pressButton('modalYes');
    st = await S(); assert.equal(st.boxes.length, open); assert(st.boxes.every(b => b.accept_method === 'bulk'));
    await shot('5-bulk');

    // Unaccepted suggestions are not exported.
    await key('p'); await ready();
    let data = await js('exportData()');
    assert.equal(data.frames[0].boxes.length, 4);
    assert.deepEqual(data.frames[0].boxes.map(b => b.origin), ['suggestion_accepted', 'suggestion_edited', 'drawn', 'drawn']);

    // Progress survives a reload.
    const saved = await js('JSON.stringify(store.frames)');
    await send('Page.reload'); await sleep(200); await ready();
    assert.equal(await js('JSON.stringify(store.frames)'), saved, 'localStorage resume');

    // Export needs a reviewer; then a real download.
    await pressButton('export');
    assert((await js('msg.textContent')).includes('Reviewer'));
    await send('Input.insertText', {text: 'browser-test'});
    await js('document.activeElement.blur()');
    const files = () => fs.readdirSync(downloads).filter(f => f.endsWith('.json'));
    await pressButton('export');
    const partial = await until(() => files()[0], 'download');
    await sleep(300);
    const exported = JSON.parse(fs.readFileSync(path.join(downloads, partial), 'utf8'));
    assert.equal(exported.frames.filter(f => f.complete).length, 1);

    // Import into an empty page restores the same export; a foreign file is refused.
    await js('localStorage.clear()'); await send('Page.reload'); await sleep(200); await ready();
    assert.equal(await js('Object.values(store.frames).reduce((n,s)=>n+s.boxes.length,0)'), 0);
    const {root} = await send('DOM.getDocument');
    const {nodeId} = await send('DOM.querySelector', {nodeId: root.nodeId, selector: '#importFile'});
    const foreign = path.join(work, 'foreign.json');
    fs.writeFileSync(foreign, JSON.stringify({...exported, manifest_sha256: 'x'}));
    await send('DOM.setFileInputFiles', {nodeId, files: [path.resolve(foreign)]});
    await until(() => js("modal.classList.contains('open')"), 'refusal dialog');
    assert((await js('modalBody.textContent')).includes('refused'));
    await pressButton('modalNo');
    await send('DOM.setFileInputFiles', {nodeId, files: [path.resolve(downloads, partial)]});
    await until(async () => (await S()).boxes.length === 4, 'import');
    const again = await js('exportData()');
    assert.deepEqual({...again, exported_at: 0}, {...exported, exported_at: 0}, 'export -> import -> export is identical');
    await sleep(200); await shot('6-after-import');

    // Complete every remaining frame through the page's own flow and download the full export.
    const count = await js('DATA.frames.length');
    for (let i = 1; i < count; i++) {
      await js(`go(${i})`); await ready();
      await js(`(()=>{if(!state().boxes.length){bulkAccept();closeModal(true)} if(!state().boxes.some(b=>b.cls==='ball'))edit(s=>{s.noBall=true}); askComplete(); closeModal(true)})()`);
      assert.equal((await S()).complete, true, 'frame ' + i);
    }
    fs.renameSync(path.join(downloads, partial), path.join(downloads, 'partial.json'));
    await pressButton('export');
    const full = await until(() => files().find(f => f !== 'partial.json'), 'full download');
    await sleep(500);
    fs.renameSync(path.join(downloads, full), path.join(downloads, 'full.json'));
    assert.deepEqual(problems, [], 'no page exceptions');
    console.log('browser checks passed');
    await Promise.race([send('Browser.close').catch(() => {}), sleep(3000)]);
  } finally {
    if (ws) ws.close();
    proc.kill();
  }
})().then(() => process.exit(0), e => { console.error(e.stack || e.message); process.exit(1); });
