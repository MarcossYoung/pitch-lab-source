// Tests for the Pitch Lab language switch (static/pitch_lab_i18n.js): English and Spanish have the same keys and parameters, every key the
// page asks for exists, the English in the HTML source matches the English dictionary, stored data names stay English.
// Run: node tests/test_pitch_lab_i18n.cjs
const path = require('path'), fs = require('fs');
const assert = require('node:assert/strict');
const STATIC = path.join(__dirname, '..', 'src', 'videoanalyst', 'labeling_app', 'static');
const I = require(path.join(STATIC, 'pitch_lab_i18n.js')), C = require(path.join(STATIC, 'pitch_lab_core.js'));
const read = name => fs.readFileSync(path.join(STATIC, name), 'utf8');
const html = read('pitch_lab_shell.html');
const JS = ['pitch_lab_app.js', 'pitch_lab_label.js', 'pitch_lab_core.js', 'pitch_lab_map.js', 'pitch_lab_players.js', 'pitch_lab_video.js', 'pitch_lab_draw.js'];
let passed = 0;
const test = (name, fn) => { fn(); passed++; console.log('ok - ' + name); };
const params = s => [...new Set([...s.matchAll(/\{(\w+)\}/g)].map(m => m[1]))].sort();
const keys = Object.keys(I.EN);
// Spanish may equal English only where the text is a name, a number or a key label.
const SAME = new Set(['step.2', 'pt.H', 'e.size3', 'lb.100.title']);

test('every English key has a Spanish value and vice versa, none empty', () => {
  assert.deepEqual(Object.keys(I.ES).sort(), keys.slice().sort());
  assert.ok(keys.length > 300, 'the dictionary has the screens in it');
  for (const k of keys) {
    for (const [lang, d] of [['en', I.EN], ['es', I.ES]]) {
      assert.equal(typeof d[k], 'string', lang + ' ' + k);
      assert.ok(d[k].trim().length > 0, lang + ' value is empty: ' + k);
    }
  }
  assert.deepEqual(Object.keys(I.DICT).sort(), keys.slice().sort());
});
test('{parameters} match between English and Spanish', () => {
  for (const k of keys) assert.deepEqual(params(I.ES[k]), params(I.EN[k]), k);
});
test('Spanish is really translated (not a copy of the English)', () => {
  const same = keys.filter(k => I.ES[k] === I.EN[k] && !SAME.has(k));
  assert.deepEqual(same, []);
});
test('HTML values use only our own tags, and no script or link can slip in', () => {
  for (const k of keys) for (const v of [I.EN[k], I.ES[k]]) {
    assert.ok(!/<\/?script|<!--|https?:|javascript:/i.test(v), k);
    const tags = (v.match(/<\/?\w+/g) || []).map(t => t.replace('</', '<').toLowerCase());
    if (!k.endsWith('.html')) { for (const t of tags) assert.ok(k.startsWith('zip.') || t === '<time' || t === '<tiempo', 'tag in a text value: ' + k); continue; }
    for (const t of tags) assert.ok(['<strong', '<br', '<kbd'].includes(t), k + ' ' + t);
  }
  assert.ok(!/<\/script|<!--/.test(read('pitch_lab_i18n.js')), 'the page inlines this file');
});

// ---- every key the code and the HTML ask for exists, and every key is asked for
const KEYLIKE = /^[a-z][a-z0-9]*(\.[A-Za-z0-9_]+)+$/, PREFIX = /^[a-z][a-z0-9]*(\.[A-Za-z0-9_]+)*\.$/;
const NOT_KEYS = /\.(json|js|jpg|png|zip|html|css|onnx)$/, SELECTORS = new Set(['g.cell', 'tr.selected']);   // CSS selectors, not keys
function literals(src) { return [...src.matchAll(/'([^'\\\n]*)'/g)].map(m => m[1]); }
const used = new Set(), prefixes = new Set();
for (const name of JS) for (const lit of literals(read(name))) {
  if (SELECTORS.has(lit)) continue; if (KEYLIKE.test(lit) && !(NOT_KEYS.test(lit) && !I.EN[lit])) used.add(lit); else if (PREFIX.test(lit)) prefixes.add(lit);
}
for (const m of html.matchAll(/data-i18n(?:-html)?="([^"]+)"/g)) used.add(m[1]);
for (const name of JS) for (const m of read(name).matchAll(/\b(?:tt|T_)\('([a-z]+)'/g)) used.add(m[1]);   // one-word keys: tt('ok')
used.add('title'); for (const k of Object.values(I.BY_ID)) used.add(k);   // the page <title> and elements done by id
for (const m of html.matchAll(/data-i18n-attr="([^"]+)"/g)) for (const pair of m[1].split(';')) used.add(pair.split(':')[1].trim());
test('every key in the code and the HTML exists in the dictionary', () => {
  const missing = [...used].filter(k => !(k in I.EN) && !keys.some(d => d.startsWith(k + '.')) && !/^(sb\.pts|fin\.title|tx\.title|v\.\d)$/.test(k));
  assert.deepEqual(missing, []);
  for (const p of prefixes) assert.ok(keys.some(k => k.startsWith(p)), 'prefix with no keys: ' + p);
});
test('every key in the dictionary is used somewhere (no dead words)', () => {
  const dead = keys.filter(k => !used.has(k) && ![...used].some(u => k.startsWith(u + '.')) && ![...prefixes].some(p => k.startsWith(p)));
  assert.deepEqual(dead, []);
});
test('keys built from lists exist for every item', () => {
  for (const x of C.X_LINES) assert.ok(I.EN['ln.x.' + x], x);
  for (const y of C.Y_LINES) assert.ok(I.EN['ln.y.' + y], y);
  for (const p of C.POSTS) assert.ok(I.EN['ln.post.' + p], p);
  for (let i = 0; i < 6; i++) assert.ok(I.EN['sk.r.' + i]);
  for (let i = 0; i < 4; i++) assert.ok(I.EN['coach.' + i]);
  for (let i = 1; i <= 5; i++) assert.ok(I.EN['zip.' + i]);
  for (const t of ['A', 'B', 'ref', 'x', 'm']) assert.ok(I.EN['th.' + t]);
  for (const k of ['sb.pts', 'fin.title', 'tx.title']) for (const s of ['one', 'other']) assert.ok(I.EN[k + '.' + s], k + '.' + s);
  for (const k of ['v.1', 'v.2', 'v.3']) assert.ok(I.EN[k + '.t'] && I.EN[k + '.b']);
});

// ---- the English in the HTML source is what the English dictionary says (so switching back to English changes nothing)
const ENT = { '&lsaquo;': '‹', '&rsaquo;': '›', '&larr;': '←', '&rarr;': '→', '&times;': '×', '&ndash;': '–', '&gt;': '>', '&lt;': '<', '&amp;': '&', '&nbsp;': ' ', '&#10003;': '✓', '&#9888;': '⚠' };
const decode = s => s.replace(/&#?\w+;/g, e => (e in ENT ? ENT[e] : e));
const norm = s => s.replace(/\s+/g, ' ').replace(/ ?<br> ?/g, '<br>').trim();
test('the English text in the HTML equals the English dictionary', () => {
  let n = 0;
  for (const m of html.matchAll(/<(\w+)\b([^>]*\bdata-i18n(-html)?="([^"]+)"[^>]*)>([\s\S]*?)<\/\1>/g)) {
    const key = m[4], isHtml = !!m[3], inner = m[5].replace(/\{\{SEND_TO\}\}/g, '{sendTo}').replace(/\{\{GROUNDS_LINE\}\}/g, '{grounds}');
    assert.ok(key in I.EN, 'unknown key ' + key);
    if (isHtml) assert.equal(norm(inner), norm(I.EN[key]), key);
    else { assert.ok(!/</.test(inner), 'markup inside a text element: ' + key); assert.equal(norm(decode(inner)), norm(I.EN[key]), key); }
    n++;
  }
  assert.ok(n > 100, 'found ' + n);
});
test('the <title> and the id-driven elements match the English dictionary', () => {
  assert.equal(decode(/<title>([^<]+)<\/title>/.exec(html)[1]), I.EN.title);
  for (const id in I.BY_ID) assert.equal(norm(decode(new RegExp('id="' + id + '"[^>]*>([^<]*)<').exec(html)[1])), I.EN[I.BY_ID[id]], id);
});
test('attribute keys: the English attribute in the HTML equals the dictionary', () => {
  let n = 0;
  for (const m of html.matchAll(/<\w+\b([^>]*\bdata-i18n-attr="([^"]+)"[^>]*)>/g)) {
    for (const pair of m[2].split(';')) {
      const i = pair.indexOf(':'), attr = pair.slice(0, i).trim(), key = pair.slice(i + 1).trim();
      const v = new RegExp('\\b' + attr + '="([^"]*)"').exec(m[1].replace(/data-i18n-attr="[^"]*"/, ''));
      assert.ok(v, key + ': no ' + attr + ' attribute'); assert.equal(decode(v[1]), I.EN[key], key); n++;
    }
  }
  assert.ok(n > 20);
});
test('the skip reasons that go into sampler.json are the English dictionary texts', () => {
  const src = /const SKIP_REASONS = \[(.*?)\];/.exec(read('pitch_lab_label.js'))[1];
  const reasons = eval('[' + src + ']');
  assert.deepEqual(reasons, [0, 1, 2, 3, 4, 5].map(i => I.EN['sk.r.' + i]));
});

// ---- behaviour
test('English is the default and Spanish switches the contributor rules too, data names stay English', () => {
  assert.equal(I.getLang(), 'en');
  assert.equal(C.labName('halfway_x_touchline_a'), 'halfway line x far touchline');
  assert.equal(C.CAVEAT, I.EN['fb.caveat']);
  I.setLang('es', false);
  try {
    assert.equal(I.getLang(), 'es');
    assert.equal(C.labName('halfway_x_touchline_a'), 'línea de mitad de cancha × línea de banda lejana');
    assert.equal(C.labName('goal_line_a_x_touchline_a'), 'línea de ensayo izquierda × línea de banda lejana');
    assert.equal(C.labName('twenty_two_a_x_touchline_a'), 'línea de 22 izquierda × línea de banda lejana');
    assert.equal(C.labName('goal_post_c'), 'poste derecho, base del poste lejano');
    assert.equal(C.labName('goal_post_c', 'en'), 'right goal, far post base');
    assert.equal(C.alias('goal_line_a_x_touchline_b'), 'esquina izquierda, lado cercano');
    for (const n of C.LAB_NAMES) { const v = C.labName(n); assert.ok(v && !/ln\./.test(v) && !/[_]/.test(v), n); }
    assert.equal(C.feedback([], null, {}).text, 'Haz clic donde se crucen dos líneas pintadas.');
    assert.equal(C.feedback([], null, { pending: true, nearIndex: 3 }).text, 'Esto está muy cerca del punto 3. ¿Querías hacer clic dos veces en el mismo cruce?');
    assert.equal(C.gradeText({ grade: 'good' }, []).title, 'buen ajuste');
    assert.match(C.doneCheck([1, 2], {}).message, /^Pon al menos 4 puntos/);
    assert.equal(C.feedback([], null, {}).id, 'start', 'ids are data, never translated');
    // the filter finds a name in either language, with or without accents
    assert.ok(C.filterNames(new Set(), 'mitad banda', 50).includes('halfway_x_touchline_a'));
    assert.ok(C.filterNames(new Set(), 'halfway far touchline', 50).includes('halfway_x_touchline_a'));
    assert.ok(C.filterNames(new Set(), 'LINEA 22', 100).includes('twenty_two_a_x_touchline_a'));
    assert.equal(I.t('e.thanks.html', null, 'es', true), 'Gracias. Cada fotograma de una cancha nueva es de gran ayuda: {grounds}', 'no config: placeholders are left alone');
  } finally { I.setLang('en', false); }
  assert.equal(C.labName('halfway_x_touchline_a'), 'halfway line x far touchline');
});
test('the contact address and grounds line come from the build config in both languages, HTML-escaped', () => {
  I.configure({ sendTo: 'a<b>@example.org', groundsLine: 'our model knows 2 grounds.', groundsLineEs: 'nuestro modelo conoce 2 canchas.' });
  try {
    assert.match(I.t('w.consent.html', null, 'en', true), /<strong>a&lt;b&gt;@example\.org<\/strong>/);
    assert.match(I.t('w.consent.html', null, 'es', true), /<strong>a&lt;b&gt;@example\.org<\/strong>/);
    assert.match(I.t('e.byhand.html', { subject: 'Pitch Lab PL-1' }, 'es', true), /a&lt;b&gt;@example\.org<\/strong> con el asunto "Pitch Lab PL-1"/);
    assert.ok(I.t('e.thanks.html', null, 'es', true).endsWith('nuestro modelo conoce 2 canchas.'));
    assert.ok(I.t('e.thanks.html', null, 'en', true).endsWith('our model knows 2 grounds.'));
    I.configure({ sendTo: 'x@y.z', groundsLine: 'english only.' });
    assert.ok(I.t('e.thanks.html', null, 'es', true).endsWith('english only.'), 'no Spanish grounds line in the config: the English one is used');
  } finally { I.configure({}); }
});
test('plurals and nested parameters', () => {
  assert.equal(I.tn('sb.pts', 1), '1 point (min 4, aim 6)');
  assert.equal(I.tn('sb.pts', 3), '3 points (min 4, aim 6)');
  assert.equal(I.t('sk.done', { reason: () => 'Other' }), 'Skipped (Other). That is fine.');
  assert.equal(I.t('no.such.key'), 'no.such.key');
});
console.log(passed + ' tests passed');
