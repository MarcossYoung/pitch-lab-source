// Dependency-free checks against the real offline review controller.
const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
class Element{
  constructor(tag=''){this.tag=tag;this.children=[];this.style={};this.value='';this.clientWidth=960;this.width=1920;this.height=1080;this.checked=false;}
  replaceChildren(...items){this.children=items;if(this.tag==='select')this.value=items[0]?.value||'';}
  get options(){return this.children;}
  get selectedIndex(){return this.children.findIndex(v=>v.value===this.value);}
  set selectedIndex(i){this.value=this.children[i]?.value;}
  getContext(){return new Proxy({},{get:()=>()=>{}});}
  getBoundingClientRect(){return{left:0,top:0,width:parseFloat(this.style.width),height:parseFloat(this.style.height)};}
  click(){}
}
const frames=[30,60].map((i,n)=>({frame_index:i,timestamp_seconds:i/30,image_sha256:'hash'+i,width:1920,height:1080,first_pass:n===0,image:'frame.png',reference_candidates:[],reference_status:'missing_manual_reference'}));
const manifest={benchmark_id:'test',source:{sha256:'source'},frames,teams:['unknown','blue','white'],setup_frame_indices:[1],protocol:{},exposure:{}};
const draft={schema_version:1,kind:'manual_player_review',benchmark_id:'test',manifest_sha256:'manifest',source_video_sha256:'source',reviewer:'',frames:frames.map(f=>({frame_index:f.frame_index,timestamp_seconds:f.timestamp_seconds,image_sha256:f.image_sha256,frame_status:'pending',frame_reason:'',inventory_complete:false,unresolved_groups:false,notes:'',players:[]}))};
const elements=new Map(),selects=new Set(['filter','frame','zoom','frameStatus','role','team','visibility','identityStatus']);
const get=id=>{if(!elements.has(id))elements.set(id,new Element(selects.has(id)?'select':''));return elements.get(id);};
get('payload').textContent=JSON.stringify({manifest,draft});get('filter').value='first';get('zoom').value='fit';
const saved=new Map();
const ctx=vm.createContext({structuredClone,console,Math,JSON,Number,String,Error,Set,Map,Boolean,Blob,
 document:{getElementById:get,createElement:t=>new Element(t)},window:{addEventListener(){}},confirm:()=>true,setTimeout:()=>{},
 localStorage:{getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v)},
 Option:class{constructor(text,value){this.text=text;this.value=value;}},
 Image:class{constructor(){this.naturalWidth=1920;this.naturalHeight=1080;}set src(v){this.onload?.();}},
 URL:{createObjectURL:()=> 'blob:mock',revokeObjectURL(){}}});
const html=fs.readFileSync('src/videoanalyst/positioning_review.html','utf8');
vm.runInContext(html.match(/<script>\s*([\s\S]*?)<\/script>/)[1],ctx);
const evaluate=s=>vm.runInContext(s,ctx);
assert.equal(get('frame').options.length,1,'First pass filter');
get('box').onclick();get('canvas').onpointerdown({clientX:10,clientY:20});
assert.equal(evaluate('current.players.length'),0,'Usability must be reviewed');
get('frameStatus').value='usable';get('frameStatus').onchange();
get('canvas').onpointerdown({clientX:10,clientY:20});get('canvas').onpointerup({clientX:60,clientY:100});
assert.equal(evaluate('current.players.length'),1);
assert.deepEqual(JSON.parse(evaluate('JSON.stringify(person().bbox_xyxy)')),[20,40,120,200],'Native pixels, not preview pixels');
assert.equal(evaluate('person().ground_pixel'),null,'No guessed feet');
assert.equal(evaluate('person().identity_id'),null,'No guessed identity');
get('ground').onclick();get('canvas').onpointerdown({clientX:35,clientY:99});
assert.deepEqual(JSON.parse(evaluate('JSON.stringify(person().ground_pixel)')),{x:70,y:198});
get('visibility').value='occluded';get('visibility').onchange();
assert.equal(evaluate('person().ground_pixel'),null,'Hidden feet erase the coordinate');
get('identityStatus').value='confirmed';get('identityStatus').onchange();get('identity').value='blue-01';get('identity').onchange();
get('box').onclick();get('canvas').onpointerdown({clientX:200,clientY:20});get('canvas').onpointerup({clientX:230,clientY:100});
get('identityStatus').value='confirmed';get('identityStatus').onchange();get('identity').value='blue-01';get('identity').onchange();
assert.match(get('notice').textContent,/already assigned/);
assert.equal(evaluate('person().identity_id'),null);
get('filter').value='all';get('filter').onchange();get('next').onclick();
assert.equal(evaluate('current.frame_index'),60);
assert.equal(evaluate('current.players.length'),0,'No copying predictions/identities across frames');
const bad=structuredClone(draft);bad.manifest_sha256='wrong';ctx.bad=bad;
assert.throws(()=>evaluate('validateDraft(bad)'),/different source/);
bad.manifest_sha256='manifest';bad.frames[0].frame_index=1;
assert.throws(()=>evaluate('validateDraft(bad)'),/Frame identity/);
get('reviewer').value='tester';get('reviewer').onchange();
assert.equal(JSON.parse(saved.get('player-review-v1:manifest')).reviewer,'tester');
console.log('Player review: native coordinates, visibility, duplicate identity, setup/source isolation, resume and storage checks passed.');
