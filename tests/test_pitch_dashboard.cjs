// Dependency-free controller tests: DOM/canvas stand-ins, real dashboard JavaScript.
// Run: node tests/test_pitch_dashboard.cjs
const fs = require('fs');
const vm = require('vm');
const assert = require('node:assert/strict');
class Element {
  constructor(tag = '') { this.tag = tag; this.children = []; this.style = {}; this.value = ''; this.clientWidth = 960; this.classList = {toggle(){}}; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; if (this.tag === 'select') this.value = items[0]?.value || ''; }
  add(item) { this.children.push(item); if (this.children.length === 1) this.value = item.value; }
  get options() { return this.children; }
  setAttribute() {}
  getContext() { return new Proxy({}, {get: () => () => {}}); }
  getBoundingClientRect() { return {left: 0, top: 0, width: parseFloat(this.style.width), height: parseFloat(this.style.height)}; }
}
const goals = Object.fromEntries(['a','b','c','d'].map(s=>['goal_post_'+s,{status:'unreviewed',pixel:null}]));
const frame = {sample_id:'cuba-hindu:100',video_id:'cuba-hindu',frame_index:100,time:10,split:'train',
  width:1920,height:1080,image:'raw.png',image_sha256:'image-hash',alignment_reviewed:false,goals,
  landmarks:[{name:'halfway_x_touchline_a',pixel:{x:10,y:20},obstructed:null}],
  intersection_catalog:[{name:'halfway_x_touchline_a'},{name:'ten_m_a_x_touchline_a'}]};
const base={sources:[{video_id:'cuba-hindu',corpus_sha256:'new'}],frames:[frame],
  compatible_reviews:[{sources:[{video_id:'cuba-hindu',corpus_sha256:'old'}],excluded_sample_ids:['cuba-hindu:8340']}],
  curve:{results:[],trials:[],status:'pending_review',fixed_validation_ids:[],manifest_sha256:'manifest'}};
const elements = new Map();
const selectIds = new Set(['frame','video','zoom','goal','goalStatus','intersectionChoice','metric']);
const get = id => { if(!elements.has(id))elements.set(id,new Element(selectIds.has(id)?'select':'')); return elements.get(id); };
get('collection').textContent=JSON.stringify(base);get('video').value='all';get('zoom').value='fit';get('goal').value='goal_post_a';
get('metric').value='median_error_px';
const saved = new Map();
const context=vm.createContext({structuredClone,console,Map,Set,Math,JSON,Number,Error,Boolean,String,
  document:{getElementById:get,createElement:tag=>new Element(tag),createElementNS:(_,tag)=>new Element(tag)},
  window:{addEventListener(){}},localStorage:{getItem:key=>saved.get(key),setItem:(key,value)=>saved.set(key,value)},
  Option:class {constructor(text,value){this.text=text;this.value=value;}},
  Image:class {constructor(){this.complete=true;this.naturalWidth=1920;} set src(value){this.onload?.();}},setTimeout});
const html=fs.readFileSync('src/videoanalyst/pitch_dashboard.html','utf8');
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
assert.equal(get('collectionTitle').textContent,'/ 1 frames');
assert.equal(get('intersectionChoice').options.length,1,'Existing names are not offered');
get('addIntersection').onclick();
assert.match(get('notice').textContent,/Confirm frame alignment/);
get('alignment').checked=true;get('alignment').onchange();
get('addIntersection').onclick();
get('image').onclick({clientX:50,clientY:75});
const added=JSON.parse(vm.runInContext('JSON.stringify(current.landmarks.at(-1))',context));
assert.equal(added.name,'ten_m_a_x_touchline_a');
assert.deepEqual(added.pixel,{x:100,y:150},'Preview click maps to original image pixels');
assert.equal(added.obstructed,null,'New clicks require explicit visibility review');
assert.equal(get('intersectionChoice').options.length,0,'Duplicate addition disabled');
const button=get('landmarks').children.at(-1).children[0].children[0];
button.onclick({stopPropagation(){}});
assert.equal(vm.runInContext('current.landmarks.length',context),1,'New draft is removable');
assert.equal(get('intersectionChoice').options.length,1);
// Advisory check uses native pixels and keeps the draft, even when the chosen side is wrong.
vm.runInContext(`current.stored_pitch_to_pixel=[[10,0,50],[0,10,150],[0,0,1]];
current.intersection_catalog=[{name:'ten_m_a_x_touchline_a',pitch:{x:40,y:0}},
 {name:'ten_m_b_x_touchline_a',pitch:{x:60,y:0}}];renderIntersectionChoices();`,context);
get('intersectionChoice').value='ten_m_a_x_touchline_a';get('addIntersection').onclick();
get('image').onclick({clientX:325,clientY:75}); // fit preview is half native size
assert.match(get('clickWarning').textContent,/200.0 native-image px/);
assert.match(get('clickWarning').textContent,/B-side equivalent ten_m_b_x_touchline_a/);
assert.equal(vm.runInContext('current.landmarks.at(-1).name',context),'ten_m_a_x_touchline_a');
assert.equal(vm.runInContext('current.landmarks.at(-1).pixel.x',context),650);
assert.equal(vm.runInContext('current.landmarks.at(-1).obstructed',context),null);
get('landmarks').children.at(-1).children[0].children[0].onclick({stopPropagation(){}});
assert.equal(get('clickWarning').textContent,'','Undo clears stale warning');

context.checkFrame={...structuredClone(frame),stored_pitch_to_pixel:[[10,0,50],[0,10,150],[0,0,1]],
  intersection_catalog:[{name:'five_m_a_x_touchline_a',pitch:{x:5,y:0}},
    {name:'five_m_b_x_touchline_a',pitch:{x:95,y:0}},
    {name:'halfway_x_touchline_a',pitch:{x:50,y:0}},
    {name:'dead_ball_line_a_x_touchline_a',pitch:{x:-6,y:0}},
    {name:'dead_ball_line_b_x_touchline_a',pitch:{x:106,y:0}}],
  point_landmark_catalog:[{name:'goal_post_a',pitch:{x:0,y:32.2}},
    {name:'goal_post_c',pitch:{x:100,y:32.2}}]};
const check=(name,x,y)=>{
  context.checkName=name;context.checkPixel={x,y};
  return JSON.parse(vm.runInContext('JSON.stringify(clickCheck(checkFrame,checkName,checkPixel))',context));
};
assert.equal(check('five_m_a_x_touchline_a',150,150).kind,'near','Exactly 50px is not warned');
assert.equal(check('five_m_a_x_touchline_a',150.01,150).kind,'warning');
assert.equal(check('five_m_a_x_touchline_a',1000,150).suggestion,'five_m_b_x_touchline_a');
assert.equal(check('five_m_b_x_touchline_a',100,150).suggestion,'five_m_a_x_touchline_a');
assert.equal(check('dead_ball_line_a_x_touchline_a',1110,150).suggestion,'dead_ball_line_b_x_touchline_a');
assert.equal(check('halfway_x_touchline_a',1000,150).suggestion,null,'Halfway has no opposite end');
assert.equal(check('five_m_a_x_touchline_a',600,150).suggestion,null,'Do not suggest a counterpart still >50px away');
assert.equal(check('goal_post_a',1050,472).suggestion,'goal_post_c');
vm.runInContext('current.point_landmark_catalog=structuredClone(checkFrame.point_landmark_catalog)',context);
get('arm').onclick();get('image').onclick({clientX:525,clientY:236});
assert.match(get('clickWarning').textContent,/B-side equivalent goal_post_c/);
assert.equal(vm.runInContext('current.goals.goal_post_a.pixel.x',context),1050,'Goal click is not renamed');
get('clearGoal').onclick();assert.equal(get('clickWarning').textContent,'');
context.checkFrame.landmarks.push({name:'five_m_b_x_touchline_a',pixel:{x:1000,y:150}});
assert.match(check('five_m_a_x_touchline_a',1000,150).message,/already has a click/);
context.checkFrame.width=900;
assert.equal(check('five_m_a_x_touchline_a',899,150).suggestion,null,'Off-image counterpart is not offered');
context.checkFrame.width=1920;
// Invalid/missing transforms, unknown coordinates and horizon singularities skip the advisory safely.
for(const matrix of [null,[],[[1,0,0],[0,1,0]],[[1,0,0],[0,1,0],[0,0,0]],
  [[1,0,NaN],[0,1,0],[0,0,1]],[[1,0,0],[0,1,0],[null,0,1]],
  [[1,0,0],[0,1,0],[1,0,-5]]]){
  context.checkFrame.stored_pitch_to_pixel=matrix;
  assert.equal(check('five_m_a_x_touchline_a',1000,150).kind,'unavailable');
}
context.checkFrame.stored_pitch_to_pixel=[[1,0,0],[0,1,0],[0,0,1]];
assert.equal(check('unknown',100,100).kind,'unavailable');
context.checkFrame.stored_pitch_to_pixel=[[10e-20,0,50e-20],[0,10e-20,150e-20],[0,0,1e-20]];
assert.equal(check('five_m_a_x_touchline_a',1000,150).suggestion,'five_m_b_x_touchline_a','Homography scale invariant');
context.checkFrame.projection_advisory={mode:'fixed_position',points:{five_m_a_x_touchline_a:{x:1000,y:150}}};
assert.equal(check('five_m_a_x_touchline_a',1000,150).kind,'near','Physical projection overrides bare H');
context.checkFrame.projection_advisory.points.five_m_a_x_touchline_a=null;
assert.equal(check('five_m_a_x_touchline_a',1000,150).kind,'unavailable','Invalid camera does not fall back to bare H');
const old={sources:base.compatible_reviews[0].sources,frames:[structuredClone(frame),{...structuredClone(frame),sample_id:'cuba-hindu:8340'}]};
old.frames[0].landmarks[0].obstructed=true;
old.frames[0].stored_pitch_to_pixel=[[999,0,0],[0,999,0],[0,0,1]];
context.oldReview=old;
assert.match(vm.runInContext('restoreReview(oldReview)',context),/Migrated review/);
assert.equal(vm.runInContext('data.frames.length',context),1);
assert.equal(vm.runInContext('data.frames[0].landmarks[0].obstructed',context),true);
assert.equal(vm.runInContext('data.frames[0].stored_pitch_to_pixel',context),undefined,'Draft cannot replace trusted base geometry');
old.frames[0].landmarks[0].pixel.x=50;
assert.throws(()=>vm.runInContext('restoreReview(oldReview)',context),/Existing clicks changed/);
console.log('Dashboard controls, native-pixel homography warnings, counterpart suggestions, invalid transforms, and draft migration passed.');
