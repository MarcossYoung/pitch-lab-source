// Run the actual map controller without third-party dependencies.
const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
class Element {
 constructor(){this.children=[];this.attrs={};this.listeners={};this.value='';this.checked=true;this.textContent='';}
 append(...nodes){this.children.push(...nodes);}
 replaceChildren(...nodes){this.children=nodes;}
 setAttribute(k,v){this.attrs[k]=v;}
 addEventListener(k,f){this.listeners[k]=f;}
}
const p={observation_id:'p1',identity_id:'ms_1',identity_status:'confirmed',role:'player',team_id:'miami_sharks',ground_status:'visible',ground_pixel:{x:80,y:90},bbox_xyxy:[60,40,100,95],outside_landmark_support:true,positions:{fixed_position:{status:'projected_provisional',x_m:120,y_m:30,outside_playing_area:true},legacy_homography:{status:'projected_provisional',x_m:90,y_m:35,outside_playing_area:false}}};
const hidden={...p,observation_id:'p2',identity_id:null,identity_status:'unknown',ground_status:'occluded',ground_pixel:null,positions:{},not_mapped_reason:'ground_occluded'};
const frame={frame_index:30,timestamp_seconds:1,width:1920,height:1080,players:[p,hidden],inventory_complete:false,unresolved_groups:true,reference:{visibility_review_pending:false},counts:{eligible_ground_points:1,observations:2,outside_landmark_support:1}};
const data={map:{pitch:{playing_area_length_m:100,playing_area_width_m:70,in_goal_depth_a_m:6,in_goal_depth_b_m:6},frames:[frame,{...frame,frame_index:60,timestamp_seconds:574}]},images:{30:'data:image/png;base64,test',60:'data:image/png;base64,test'}};
const elements=new Map();const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
get('data').textContent=JSON.stringify(data);get('mode').value='fixed_position';
const document={getElementById:get,createElement:()=>new Element(),createElementNS:()=>new Element()};
const html=fs.readFileSync('src/videoanalyst/positioning_map.html','utf8');
const script=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
vm.runInNewContext(script,{document,console});
assert.equal(get('rows').children.length,2);
assert.match(get('summary').textContent,/1\/1 eligible/);
assert.match(get('frameWarnings').textContent,/NOT marked complete/);
assert.ok(Number(get('pitch').attrs.viewBox.split(' ')[2])>120,'off-pitch point expands view');
get('rows').children[0].listeners.click();
assert.match(get('details').textContent,/120.000/);
get('mode').value='legacy_homography';get('mode').listeners.change();
assert.match(get('details').textContent,/90.000/);
get('rows').children[1].listeners.click();assert.match(get('details').textContent,/Not mapped: ground_occluded/);
get('next').listeners.click();assert.match(get('frameWarnings').textContent,/574s/);assert.equal(get('next').disabled,true);
get('prev').listeners.click();assert.equal(get('prev').disabled,true);
console.log('Map controller: source/pitch selection, mode toggle, hidden-point exclusion, unclamped extent, navigation and warnings passed.');

// R1 shares the controller but adds automatic boxes, paired markers and exclusions.
elements.clear();
data.map.variant='R1_vs_R0';
for(const f of data.map.frames){
 f.players=JSON.parse(JSON.stringify([p,hidden]));
 f.players[0].r1={positions:{fixed_position:{status:'projected_provisional',x_m:121,y_m:30},legacy_homography:{status:'projected_provisional',x_m:91,y_m:35}},disagreement_metres:{fixed_position:1,legacy_homography:1},ground_pixel:{x:81,y:90},association_status:'matched_unreviewed',match_iou:.8};
 f.players[1].r1={positions:{},disagreement_metres:{},exclusion_reason:'ground_occluded',association_status:'unmatched'};
 f.detections=[{detection_id:'d1',bbox_xyxy:[60,40,100,95],confidence:.9,association_status:'matched_unreviewed',matched_observation_id:'p1',estimated_ground_pixel:{x:80,y:95}}];
 f.r1_metrics={fixed_position:{count:1,eligible_ground_points:1,median:1,p95:1},legacy_homography:{count:1,eligible_ground_points:1,median:1,p95:1}};
 f.r1_counts={unmatched_reviewed_players:1,ambiguous_player_matches:0,unmatched_detections_needing_review:0};
}
get('data').textContent=JSON.stringify(data);get('mode').value='fixed_position';
vm.runInNewContext(script,{document,console});
assert.equal(get('detectionPanel').hidden,false);
assert.match(get('heading').textContent,/Automatic ground/);
assert.match(get('r1Summary').textContent,/1\/1 ground points compared/);
assert.equal(get('detectionRows').children.length,1);
get('detectionRows').children[0].listeners.click();assert.match(get('details').textContent,/d1.*matched_unreviewed/);
get('rows').children[0].listeners.click();assert.match(get('details').textContent,/1.00m disagreement/);
get('rows').children[1].listeners.click();assert.match(get('details').textContent,/ground_occluded/);
console.log('R1 viewer: paired comparison, detection inspection, exclusions and provisional metrics passed.');

// Pitch-aware preview: toggle appears only for filtered output and hides outside candidates, not table rows.
elements.clear();
data.map.pitch_filter_policy={mode:'advisory_preview_only'};
for(const f of data.map.frames){
 f.detections=[{...f.detections[0],pitch_filter:{state:'inside',preview_hide_candidate:false}},
  {detection_id:'d2',bbox_xyxy:[10,10,40,80],confidence:.5,association_status:'unmatched_needs_review',estimated_ground_pixel:{x:25,y:80},pitch_filter:{state:'outside',preview_hide_candidate:true}}];
}
get('data').textContent=JSON.stringify(data);get('mode').value='fixed_position';
vm.runInNewContext(script,{document,console});
assert.equal(get('hideOutsideLabel').hidden,false);
const boxes=()=>get('source').children.filter(n=>n.attrs.width!==undefined&&n.attrs.stroke!==undefined&&n.attrs.fill==='none'&&n.attrs['stroke-width']!==2).length;
get('hideOutside').checked=false;get('hideOutside').listeners.change();
const before=boxes();
get('hideOutside').checked=true;get('hideOutside').listeners.change();
assert.equal(boxes(),before-1,'outside candidate box hidden');
assert.equal(get('detectionRows').children.length,2,'detection table keeps every row');
console.log('Pitch filter viewer: toggle visibility and outside-candidate hiding passed.');
