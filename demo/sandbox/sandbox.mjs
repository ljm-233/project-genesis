/* SPDX-License-Identifier: AGPL-3.0-only */
import {simulate} from './physics.mjs?v=wallrange1';
import {DEFAULTS,FIELDS,checkScenario,pack,unpack,decodeExperimentText,csvTimes,isUnderflow} from './scenario.mjs?v=import2';

const initial={...DEFAULTS,x:32,y:32,vx:-3,vy:0,ax:0,ay:0,duration:5,walls:false};
const presets={
 still:{...initial,vx:0},
 drift:initial,
 gravity:{...initial,x:13,y:44,vx:6,vy:5,ay:-9.8,duration:5,walls:true},
 bounce:{...initial,x:48,y:22,vx:11,vy:7,duration:8,walls:true}
};
const fields=FIELDS.filter(key=>key!=='walls');
// Single motion decision shared with theme.js/site-flow.js:
// data-motion="full"|"reduce" on <html> or <body> is the explicit setting;
// explicit full overrides the OS preference, explicit reduce forces reduced
// motion, and without the attribute the OS media query decides.
const systemReduce=matchMedia('(prefers-reduced-motion: reduce)');
function motionSetting(){
 const root=document.documentElement;
 return root.dataset.motion||document.body?.dataset.motion||'';
}
function prefersReduce(setting=motionSetting(),system=systemReduce.matches){
 if(setting==='full')return false;
 if(setting==='reduce')return true;
 return system;
}
const all=[...document.querySelectorAll('[data-sandbox]')];
const q=(s,k)=>s.querySelector('[data-'+k+']');
const controls=all.map(root=>({
 root, en:root.lang==='en', form:q(root,'settings'), field:q(root,'plot'), impact:q(root,'impact'),
 keys:Object.fromEntries(['state','pos','vel','gap','hits','time','time-range','play','future','route-b','trail','vector','halo','ball','ball-b','boundary','legend-b','boundary-b','legend-walls-b','feedback','error','show-vector','rate','share-fallback','share-url','clear','pin','restore-a','export','export-config','share','back','forward','rewind'].map(k=>[k,q(root,k)]))
}));
const localLabStates=new WeakMap();
function settleLab(state,error){
 const api=globalThis.__genesisLabLoading;
 for(const p of controls){
  const root=p.root;
  if(api&&typeof api[state]==='function'){
   if(state==='ready')api.ready(root,{degraded:invalid});
   else api.fail(root,error);
   continue;
  }
  // Fallback if the inline loading controller is unavailable.
  const current=localLabStates.get(root)??'loading';
  const v={loading:q(root,'loading'),title:q(root,'loading-title'),detail:q(root,'loading-detail'),retry:q(root,'retry'),grid:q(root,'ready')};
  if(state==='ready'){
   if(current==='ready'||current==='error')continue;
   localLabStates.set(root,'ready');
   root.setAttribute('aria-busy','false');root.dataset.labState=invalid?'degraded':'ready';
   if(v.loading){v.loading.hidden=true;v.loading.dataset.loadingState='ready';}
   if(v.retry)v.retry.hidden=true;
   if(v.grid)v.grid.hidden=false;
  }else{
   if(current==='ready'||current==='error')continue;
   localLabStates.set(root,'error');
   root.setAttribute('aria-busy','false');root.dataset.labState='error';
   if(v.grid)v.grid.hidden=true;
   if(v.loading){
    v.loading.hidden=false;v.loading.dataset.loadingState='error';
    if(v.title)v.title.textContent=v.loading.dataset.errorTitle||'无法启动实验台';
    if(v.detail){
     const base=v.loading.dataset.errorDetail||'初始化没有完成，请重试。';
     const reason=error&&typeof error==='object'&&typeof error.message==='string'?error.message.trim():typeof error==='string'?error.trim():'';
     v.detail.textContent=reason&&reason.length<=160?base+'（'+reason+'）':base;
    }
    if(v.retry)v.retry.hidden=false;
   }
  }
 }
}
let A,B,time,rate,vector,preset;
let raf=0,running=false,started=0,from=0,lastDraw=-1,invalid=false;
const clampTime=t=>Math.min(A.duration,Math.max(0,t));
let invalidReason='';
// A pending file read must not overwrite a newer explicit local edit.
let editGeneration=0;
let unfinished=null; // Local form values only; never serialized to a shared link.
const traces=new WeakMap();
function checkRun(c){
 checkScenario(c);
 // Between preview samples, a seek still must have a representable wall-contact window.
 if(c.walls&&!Number.isFinite(c.duration+8*Number.EPSILON*c.duration))throw new Error('wall-range');
 traces.set(c,samples(c,c.duration,180));
 return c;
}

function readAddress() {
 const u=new URL(location.href);
 A={...initial};B=null;invalid=false;invalidReason='';
 try {
  if(u.searchParams.has('a'))A=checkRun(unpack(u.searchParams.get('a')));
  if(u.searchParams.has('b'))B=checkRun(unpack(u.searchParams.get('b')));
 }catch(e){invalid=true;invalidReason=e.message;}

 const t=u.searchParams.get('t'),speed=u.searchParams.get('r'),arrow=u.searchParams.get('v');
 const parsedTime=Number(t);
 const tValid=t===null||(/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(t)&&Number.isFinite(parsedTime)&&!isUnderflow(parsedTime,t)&&parsedTime>=0&&parsedTime<=A.duration);
 const rateValid=speed===null||['0.5','1','2'].includes(speed), arrowValid=arrow===null||['0','1'].includes(arrow);
 if(!invalid&&(!tValid||!rateValid||!arrowValid)){invalid=true;invalidReason='view';}
 time=tValid?parsedTime:0;
 rate=rateValid&&speed!==null?Number(speed):1;
 vector=arrow!=='0';
 preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
}
function atB(t){return B&&t<=B.duration?at(B,Math.min(t,B.duration)):null;}
let W=64,H=64,scaleUnit=64;
function screen(n){return (n/scaleUnit)*64;}
function onField(s){return s&&s.x>=0&&s.x<=W&&s.y>=0&&s.y<=H;}
function short(n){return Math.abs(n)>999999 || (Math.abs(n)>0&&Math.abs(n)<.001)?n.toExponential(3):String(Number(n.toPrecision(7)));}
function rect(node,x,y,width,height){for(const [k,v] of Object.entries({x,y,width,height}))node.setAttribute(k,v);}
function arrange(p){
 const k=p.keys,w=screen(W),h=screen(H),aw=screen(A.width),ah=screen(A.height);
 rect(q(p.root,'field-clip'),0,64-h,w,h);
 rect(q(p.root,'field-bg'),0,64-ah,aw,ah);
 const frameB=q(p.root,'arena-b');
 frameB.style.visibility=B&&(B.width!==A.width||B.height!==A.height)?'visible':'hidden';
 if(B)rect(frameB,0,64-screen(B.height),screen(B.width),screen(B.height));
 rect(q(p.root,'arena-a'),0,64-ah,aw,ah);

 rect(q(p.root,'grid-cover'),0,64-h,w,h);
 q(p.root,'axes').setAttribute('d',`M0 ${64-ah/2}H${aw}M${aw/2} ${64-ah}V64`);
 q(p.root,'world-size').textContent=`${short(A.width)} × ${short(A.height)} m / XY`;
 const x=q(p.root,'axis-x'),y=q(p.root,'axis-y');x.setAttribute('x',w);x.textContent=short(W)+' · x';y.setAttribute('y',Math.max(2,64-h));y.textContent=short(H)+' · y';
 const boundary=(node,c)=>{const r=screen(c.radius);rect(node,r,64-screen(c.height)+r,screen(c.width)-2*r,screen(c.height)-2*r);};
 boundary(k.boundary,A);if(B)boundary(k['boundary-b'],B);
 k.ball.setAttribute('r',screen(A.radius));k.halo.setAttribute('r',screen(A.radius)+1.1);
 if(B)k['ball-b'].setAttribute('r',screen(B.radius));
}
function active(){return controls[location.hash.endsWith('-en')?1:0];}
function tr(p,zh,en){return p.en?en:zh;}
function reportFeedback(zh,en,confirm=false){
 // Async work (file import/CSV export) can finish after a language switch.
 for(const p of controls)p.keys.feedback.textContent=tr(p,zh,en);
 if(confirm)confirmScene(active().keys.feedback);
}
function point(el,x,y){el.setAttribute('cx',screen(x));el.setAttribute('cy',64-screen(y));}
function at(config,t){return simulate(config,t);}
function pathPoint(p){
 const x=screen(p.x),y=64-screen(p.y);
 if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>1e6||Math.abs(y)>1e6)return '';
 return x.toFixed(3)+' '+y.toFixed(3);
}
function pathPrefixes(samples){
 let next='M',d='';
 return samples.map(p=>{
  const xy=pathPoint(p);
  if(xy)d+=next+xy;
  next=xy?'L':'M';
  return {d,next};
 });
}
// Velocity, gap and hit count often remain unchanged across playback frames.
function display(el,text){if(el.textContent!==text)el.textContent=text;}
function samples(config,t,count){return Array.from({length:count+1},(_,i)=>at(config,i===count?t:t*(i/count)));}
let trailPrefixes=[], priorB=null,priorEnd=-1,priorBTrace=[];
function draw(p,t,flash=false) {
 const s=at(A,t), b=atB(t), k=p.keys;
 const inside=onField(s);
 q(p.root,'offstage').hidden=inside;
 q(p.root,'outside-a').hidden=!inside||(s.x>=0&&s.x<=A.width&&s.y>=0&&s.y<=A.height);

 if(inside){point(k.ball,s.x,s.y);point(k.halo,s.x,s.y);}
 k.ball.style.visibility=inside?'visible':'hidden';
 k.halo.style.visibility=inside?'visible':'hidden';
 if(onField(b))point(k['ball-b'],b.x,b.y);
 k['ball-b'].style.visibility=onField(b)?'visible':'hidden';
 if (inside && flash && !prefersReduce() && p.lastHits!==undefined && s.hits>p.lastHits) {
   point(p.impact,s.x,s.y);
   p.impact.getAnimations().forEach(a=>a.cancel());
   p.impact.animate([{opacity:.9,r:'1.5px'},{opacity:0,r:'5.2px'}],{duration:360,easing:'ease-out'});
 }
 p.lastHits=s.hits;
 const lastIndex=Math.floor(t/A.duration*(trailPrefixes.length-1));
 const prefix=trailPrefixes[lastIndex], endpoint=pathPoint(s);
 k.trail.setAttribute('d',prefix.d+(endpoint?prefix.next+endpoint:''));
 const dx=screen(s.vx),dy=screen(s.vy),m=Math.hypot(dx,dy),len=Math.min(16,m*.37);
 if(inside&&Number.isFinite(m)&&m>0){
  k.vector.setAttribute('x1',screen(s.x));k.vector.setAttribute('y1',64-screen(s.y));
  k.vector.setAttribute('x2',screen(s.x)+dx/m*len);k.vector.setAttribute('y2',64-screen(s.y)-dy/m*len);
 }
 k.vector.style.visibility=inside&&vector&&Number.isFinite(m)&&m>.01?'visible':'hidden';
 display(k.pos,short(s.x)+', '+short(s.y)+' m');
 display(k.vel,short(s.vx)+', '+short(s.vy)+' m/s');
 const sep=b?Math.hypot(s.x-b.x,s.y-b.y):null;
 display(k.gap,b?(Number.isFinite(sep)?short(sep)+' m':tr(p,'超出数值范围','Out of numerical range')):B?tr(p,'B 已结束','B finished'):'—');
 display(k.hits,String(s.hits));display(k.time,short(t)+' s');
 k['time-range'].value=String(t);
 k['time-range'].setAttribute('aria-valuetext',k.time.textContent);
 k.back.setAttribute('aria-disabled',String(invalid||t<=0));
 k.forward.setAttribute('aria-disabled',String(invalid||t>=A.duration));
 k.rewind.setAttribute('aria-disabled',String(invalid||t<=0));
}
// Preserve experiment state on current-page header/footer links, never on other routes.
const sceneLinks=[...document.querySelectorAll('[data-scene-link]')];
function updateSceneLinks(here=new URL(location.href)){
 for(const link of sceneLinks){
  const target=new URL(link.href);
  const canonical=path=>path.endsWith('/index.html')?path.slice(0,-10):path;
  if(target.origin!==here.origin||canonical(target.pathname)!==canonical(here.pathname))continue;
  target.pathname=here.pathname;
  target.search=here.search;
  link.href=target.pathname+target.search+target.hash;
 }
}
function commitURL(next){
 if(next.href!==location.href){
  history.replaceState(history.state,'',next);
  // replaceState does not emit hashchange or popstate; refresh language links now.
  dispatchEvent(new Event('genesis:scene-url-changed'));
 }
 updateSceneLinks(next);
 for(const p of controls) {
  if(!p.keys['share-fallback'].hidden)p.keys['share-url'].value=next.href;
 }
 return next.href;
}
function persist(){
 if(invalid)return location.href;
 const next=new URL(location.href);
 next.searchParams.set('a',pack(A));
 if(B)next.searchParams.set('b',pack(B));else next.searchParams.delete('b');
 next.searchParams.set('t',String(time));
 next.searchParams.set('r',String(rate));
 next.searchParams.set('v',vector?'1':'0');
 return commitURL(next);
}
function persistTime(){
 // An invalid form draft cannot serialize its scene, but the stopped clock is
 // valid view state and must survive a language switch or reload.
 const next=new URL(location.href);
 const raw=next.searchParams.get('t'),stored=raw===null?0:Number(raw);
 if(stored===time)return location.href;
 next.searchParams.set('t',String(time));
 return commitURL(next);
}
function updateButtons() {
 for (const p of controls) {
  const k=p.keys;p.root.dataset.running=String(running);
  const step=short(stepTime());
  k.back.textContent='−'+step+' s';k.forward.textContent='+'+step+' s';
  k.back.setAttribute('aria-label',tr(p,'后退 '+step+' 秒','Back '+step+' s'));
  k.forward.setAttribute('aria-label',tr(p,'前进 '+step+' 秒','Forward '+step+' s'));
  k.state.textContent=invalid?tr(p,'条件无效','Invalid inputs'):running?tr(p,'播放中','Playing'):time>=A.duration?tr(p,'已结束','Finished'):time>0?tr(p,'已暂停','Paused'):tr(p,'就绪','Ready');
  k.play.textContent=running?tr(p,'暂停','Pause'):time>=A.duration?tr(p,'重播','Replay'):tr(p,'播放','Play');
  for(const key of ['play','pin','export','export-config','share','time-range','rate','show-vector'])k[key].disabled=invalid;
  k.back.setAttribute('aria-disabled',String(invalid||time<=0));
  k.forward.setAttribute('aria-disabled',String(invalid||time>=A.duration));
  k.rewind.setAttribute('aria-disabled',String(invalid||time<=0));
  if(invalid)k['share-fallback'].hidden=true;
 }
}
function refresh(syncForm) {
 W=Math.max(A.width,B?.width??0);H=Math.max(A.height,B?.height??0);scaleUnit=Math.max(W,H);
 const trace=traces.get(A)??samples(A,A.duration,180);
 traces.set(A,trace);
 const end=B?Math.min(A.duration,B.duration):0;
 if(B!==priorB||end!==priorEnd){priorB=B;priorEnd=end;priorBTrace=B?samples(B,end,180):[];}
 // The scale can change when B changes, even if the physical trace is reused.
 trailPrefixes=pathPrefixes(trace);
 const da=trailPrefixes.at(-1).d,db=B?pathPrefixes(priorBTrace).at(-1).d:'';
 for(const p of controls){
  const k=p.keys;
  arrange(p);
  q(p.root,'force-status').textContent=(A.fx!==0||A.fy!==0)&&A.forceEnd>A.forceStart&&A.forceStart>=A.duration?
   tr(p,'外力开始时实验已结束，本次轨迹不受这段力影响。','The force starts at or after the end, so it does not affect this run.'):'';

  if(syncForm){
   for(const key of fields)p.form.elements[key].value=unfinished?.fields[key]??String(A[key]);
   p.form.elements.walls.checked=unfinished?.walls??A.walls;
   k.rate.value=String(rate);k['show-vector'].checked=vector;
  }
  for(const btn of p.root.querySelectorAll('[data-preset]'))btn.setAttribute('aria-pressed',String(btn.dataset.preset===preset));
  k.boundary.style.visibility=A.walls?'visible':'hidden';
  k.future.setAttribute('d',da);k['route-b'].setAttribute('d',db);
  k['boundary-b'].style.visibility=B?.walls&&(!A.walls||A.width!==B.width||A.height!==B.height||A.radius!==B.radius)?'visible':'hidden';
  k['legend-walls-b'].hidden=!(B?.walls&&(!A.walls||A.width!==B.width||A.height!==B.height||A.radius!==B.radius));
  k['legend-b'].hidden=!B;
  if(B){
   const label=k['legend-b'];
   if(!label.lastChild||label.lastChild.nodeType!==Node.TEXT_NODE)label.append(document.createTextNode(''));
   label.lastChild.textContent=tr(p,'已固定的 B','Pinned B')+` · ${short(B.width)} × ${short(B.height)} m`;
  }
  k.clear.disabled=invalid||!B;
  k['restore-a'].disabled=!B;
  k['time-range'].max=String(A.duration);
  k['time-range'].step='any';
  const messages={
   clearance:tr(p,'场地宽和高都必须大于球的直径。','Both dimensions must exceed the ball diameter.'),
   launch:tr(p,'起点侵入了墙面，请改坐标或关闭墙面。','The starting disk overlaps a wall. Change its center or turn walls off.'),
   'force-order':tr(p,'施力开始不能小于零，结束不能早于开始。','Force start must be nonnegative and stop cannot be earlier than start.'),
   'wall-range':tr(p,'开启墙面时，这个时长超出了可可靠判断碰壁的范围。请缩短时长或关闭墙面。','With walls on, this duration exceeds the reliable wall-contact range. Shorten it or turn off walls.'),
   shape:tr(p,'这不是有效的场景数据。','This is not valid scene data.'),
   view:tr(p,'链接中的时间、播放速度或箭头设置无效。请选择预设或导入 JSON 修复。','The link has an invalid time, rate or arrow setting. Use a preset or import JSON to repair it.')
  };
  const field=p.form.elements[invalidReason];
  k.error.textContent=invalid?(messages[invalidReason]??(field?tr(p,`请检查「${field.labels?.[0]?.textContent.trim()}」的数值。`,`Check the value for ${field.labels?.[0]?.textContent.trim()}.`):tr(p,'无法应用：文件格式无效，或数值、碰撞次数超出了计算能力。','Cannot apply: invalid file format, or numerical or impact workload exceeds the solver limit.'))):'';
  // Associate the live message with actual form edits, not a rejected URL payload.
  const linked=invalid&&unfinished?({
   clearance:['width','height','radius'],launch:['x','y'],
   'force-order':['forceStart','forceEnd'],'wall-range':['duration']
  }[invalidReason]??(field?[invalidReason]:[])):[];
  for(const key of fields){
   const input=p.form.elements[key];
   const described=(input.getAttribute('aria-describedby')??'').split(/\s+/).filter(id=>id&&id!==k.error.id);
   if(linked.includes(key)){
    input.setAttribute('aria-invalid','true');
    described.push(k.error.id);
   }else input.removeAttribute('aria-invalid');
   if(described.length)input.setAttribute('aria-describedby',described.join(' '));
   else input.removeAttribute('aria-describedby');
  }
  if(p.root.dataset.labState==='ready'||p.root.dataset.labState==='degraded')p.root.dataset.labState=invalid?'degraded':'ready';
  draw(p,time);
 }
 updateButtons();
}
// Reduced-motion playback may advance the clock without moving the visible cursor.
const playhead=()=>running&&lastDraw>=0?lastDraw:time;
function stop(save=true) {
 if(raf)cancelAnimationFrame(raf);
 raf=0;
 if(!running)return;
 time=playhead();
 running=false;
 for(const p of controls)draw(p,time);
 updateButtons();if(save)persist();
}
function frame(now) {
 time=clampTime(from+(now-started)*rate/1000);
 const step=stepTime();
 const d=prefersReduce()&&time<A.duration?Math.max(from,Math.floor(time/step)*step):time;
 if(d!==lastDraw){lastDraw=d;draw(active(),d,true);}
 if(time>=A.duration){stop();return;}
 raf=requestAnimationFrame(frame);
}
function seek(value) {
 if(invalid || !Number.isFinite(value))return;
 ++editGeneration;stop(false);time=clampTime(value);
 for(const p of controls)draw(p,time);
 updateButtons();persist();
}
const stepTime=()=>A.duration>2500?A.duration/10000:.25;
function toggle() {
 if(invalid)return;
 if(running){stop();return;}
 if(time>=A.duration){
  time=0;persist();
  for(const p of controls)draw(p,time);
 }
 running=true;from=time;started=performance.now();lastDraw=-1;
 updateButtons();raf=requestAnimationFrame(frame);
}
let sceneMotion;
function confirmScene(node){
 if(prefersReduce()||typeof node.animate!=='function')return;
 sceneMotion?.cancel();
 sceneMotion=node.animate([{opacity:.58,transform:'translateY(3px)'},{opacity:1,transform:'none'}],
  {duration:205,easing:'cubic-bezier(.2,.72,.25,1)'});
}
try {
readAddress();
for(const p of controls){
 const k=p.keys,listen=(key,fn)=>q(p.root,key).addEventListener('click',fn);
 p.form.addEventListener('submit',e=>e.preventDefault());
 // The wheel over a focused number field should scroll the article, not edit the experiment.
 p.form.addEventListener('wheel',e=>{
  if(e.target===document.activeElement&&e.target.matches('input[type="number"]'))e.target.blur();
 },{capture:true,passive:true});
 p.field.addEventListener('click',event=>{
  if(invalid){k.feedback.textContent=tr(p,'先修正实验条件，再在图上放球。','Correct the experiment settings before placing the disk.');return;}
  const transform=p.field.getScreenCTM();
  if(!transform)return;
  const world=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse());
  const x=(world.x/64)*scaleUnit,y=((64-world.y)/64)*scaleUnit;
  if(x<0||x>A.width||y<0||y>A.height){k.feedback.textContent=tr(p,'这个点不在 A 场地。可用坐标输入设置图外起点。','That point is outside Arena A. Enter coordinates for an outside start.');return;}
  try{
   const next=checkRun({...A,x,y});
   stop(false);++editGeneration;A=next;time=0;preset=null;invalid=false;invalidReason='';unfinished=null;
   k.feedback.textContent='';refresh(true);persist();
  }catch(e){k.feedback.textContent=tr(p,'这个起点不能应用，原场景未改。','This starting point cannot be applied. The scene is unchanged.');}
 });
 p.form.addEventListener('input',e=>{
  if(!e.target.name)return;
  ++editGeneration;stop(false);
  try {
   const values=Object.fromEntries(fields.map(key=>{
    const field=p.form.elements[key],n=field.valueAsNumber;
    if(isUnderflow(n,field.value))throw new Error(key);
    return [key,n];
   }));
   const next=checkRun({...values,walls:p.form.elements.walls.checked});
   A=next;invalid=false;invalidReason='';unfinished=null;k.feedback.textContent='';
   preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
   time=clampTime(time);refresh(false);persist();
  }catch(e){
   const wasInvalid=invalid;
   invalid=true;invalidReason=e.message;
   unfinished={scene:pack(A),fields:Object.fromEntries(fields.map(key=>[key,p.form.elements[key].value])),walls:p.form.elements.walls.checked,reason:invalidReason};
   k.feedback.textContent='';
   if(!wasInvalid)persistTime();
   refresh(false);
  }
 });
 const file=q(p.root,'import');
 file.addEventListener('change',async()=>{
  const pick=file.files[0];if(!pick)return;
  const generation=++editGeneration;
  file.value=''; // Allow reselecting the same file while a read is pending.
  try{
   if(pick.size>1048576)throw new Error('shape');
   const raw=await pick.text();
   if(generation!==editGeneration)return;
   const next=decodeExperimentText(raw);
   checkRun(next.A);if(next.B)checkRun(next.B);
   stop(false);A=next.A;B=next.B;time=next.view.t_s;rate=next.view.rate;vector=next.view.showVelocity;
   invalid=false;invalidReason='';preset=null;unfinished=null;refresh(true);persist();
   reportFeedback(next.B?'已导入场景及对照。':'已导入实验场景；文件未包含 B 对照。',
    next.B?'Scene and comparison imported.':'Scene imported. The file did not include comparison B.',true);
  }catch(e){
   if(generation===editGeneration)reportFeedback('导入失败，原场景未改。请选择有效的实验 JSON。','Import failed. The current scene is unchanged. Choose a valid experiment JSON.');
  }
 });
 p.root.querySelectorAll('[data-preset]').forEach(btn=>btn.addEventListener('click',()=>{
  ++editGeneration;stop(false);A={...presets[btn.dataset.preset]};preset=btn.dataset.preset;time=0;invalid=false;invalidReason='';unfinished=null;refresh(true);persist();confirmScene(k.state);
 }));
 k['time-range'].addEventListener('input',()=>seek(k['time-range'].valueAsNumber));
 k.rate.addEventListener('change',()=>{
  ++editGeneration;rate=Number(k.rate.value);
  if(running){
   // In reduced-motion mode the visible cursor may trail the clock; anchor to
   // the displayed playhead so a rate change never exposes a fractional jump.
   const anchor=prefersReduce()?playhead():time;
   from=anchor;if(prefersReduce())time=anchor;started=performance.now();
  }
  for(const o of controls)o.keys.rate.value=String(rate);
  persist();
 });
 k['show-vector'].addEventListener('change',()=>{
  ++editGeneration;vector=k['show-vector'].checked;
  for(const o of controls){o.keys['show-vector'].checked=vector;if(!running)draw(o,time);}
  if(running)lastDraw=-1;
  persist();
 });
 listen('play',toggle);listen('back',()=>{const t=playhead();if(t>0)seek(t-stepTime());});listen('forward',()=>{const t=playhead();if(t<A.duration)seek(t+stepTime());});listen('rewind',()=>{if(playhead()>0)seek(0);});
 listen('pin',()=>{if(invalid)return;++editGeneration;stop(false);B={...A};refresh(false);persist();k.feedback.textContent=tr(p,'已固定当前条件。现在修改 A 做对照。','Setup pinned. Change A to compare.');confirmScene(k['legend-b']);});
 listen('restore-a',()=>{
  if(!B)return;
  ++editGeneration;stop(false);
  A={...B};time=clampTime(time);
  invalid=false;invalidReason='';unfinished=null;
  preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
  refresh(true);persist();
  k.feedback.textContent=tr(p,'已用 B 恢复 A，基准 B 未变。','A restored from B; baseline B is unchanged.');
  confirmScene(k.feedback);
 });
 listen('clear',()=>{if(invalid)return;++editGeneration;stop(false);B=null;refresh(false);persist();k.feedback.textContent=tr(p,'已移除 B。','B removed.');confirmScene(k.feedback);});
 listen('share',async()=>{
  if(invalid)return;
  stop();const href=persist();k['share-fallback'].hidden=true;
  try{
   await navigator.clipboard.writeText(href);
   if(href===location.href && active()===p && !invalid)k.feedback.textContent=tr(p,'已复制当前实验链接。','Current experiment link copied.');
  }catch{
   if(href!==location.href || active()!==p || invalid)return;
   k['share-fallback'].hidden=false;k['share-url'].value=href;k['share-url'].focus();k['share-url'].select();k.feedback.textContent=tr(p,'浏览器未授权自动复制，可手动复制。','Clipboard unavailable. Copy the selected link manually.');
  }
 });
 listen('export',async()=>{
  if(invalid||k.export.dataset.busy)return;
  const sceneA=A,sceneB=B;
  const row=['t_s','a_x_m','a_y_m','a_vx_m_s','a_vy_m_s','a_wall_impacts'];
  if(sceneB)row.push('b_x_m','b_y_m','b_vx_m_s','b_vy_m_s','b_wall_impacts','separation_m');
  const lines=[row.join(',')],{times}=csvTimes(sceneA.duration);
  k.export.dataset.busy='1';
  try{
   for(let i=0;i<times.length;i++){
    if(i>0&&i%100===0)await new Promise(resolve=>setTimeout(resolve,0));
    const t=times[i],a=at(sceneA,t),b=sceneB&&t<=sceneB.duration?at(sceneB,t):null;
    const cells=[t,a.x,a.y,a.vx,a.vy,a.hits];
    const sep=b?Math.hypot(a.x-b.x,a.y-b.y):null;
    if(sceneB)cells.push(...(b?[b.x,b.y,b.vx,b.vy,b.hits,Number.isFinite(sep)?sep:'']:['','','','','','']));
    lines.push(cells.join(','));
   }
   saveFile('genesis-motion.csv','text/csv;charset=utf-8',lines.join('\n')+'\n');
  }catch(e){reportFeedback('无法导出：轨迹超出求解范围，没有下载部分结果。','Export failed: trajectory exceeds the solver limits. No partial data was downloaded.');}
  finally{delete k.export.dataset.busy;}
 });
 listen('export-config',()=>{
  if(invalid)return;
  stop();
  const data={
   schema:'genesis-sandbox/v2',
   physics:{id:'timed-force-elastic-axis-box/v2',coordinates:'x-right, y-up',cornerCount:'two-axis-impacts'},
   A,B,view:{t_s:time,rate,showVelocity:vector},
   csv:{interval_s:csvTimes(A.duration).interval,includeExactFinal:true,maxSamples:10001,bAfterEnd:'empty'}
  };
  saveFile('genesis-experiment.json','application/json',JSON.stringify(data,null,2)+'\n');
 });
}
function saveFile(name,type,text) {
 const url=URL.createObjectURL(new Blob([text],{type}));
 const a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1500);
}
function updateReturn() {
 const here=new URL(location.href);
 for(const a of document.querySelectorAll('[data-demo-return]')){
  const back=new URL(a.href);
  for(const [key,pattern] of [['step',/^[0-5]$/],['compare',/^[01]$/]]){
   const value=here.searchParams.get(key);
   if(pattern.test(value??''))back.searchParams.set(key,value);else back.searchParams.delete(key);
  }
  a.href=back.pathname+back.search+back.hash;
 }
}
function restore(){
 stop(false);
 readAddress();
 if(unfinished?.scene===pack(A)){invalid=true;invalidReason=unfinished.reason;}
 else unfinished=null;
 for(const p of controls){p.keys['share-fallback'].hidden=true;p.keys.feedback.textContent='';}
 refresh(true);updateReturn();updateSceneLinks();
}
// In-page jumps must not restore an older view time from the URL.
for(const link of document.querySelectorAll('.lab-skip,.lab-jump')){
 link.addEventListener('click',event=>{
  if(event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
  const editor=document.getElementById(link.hash.slice(1));
  if(!editor||!editor.getClientRects().length)return;
  event.preventDefault();
  editor.focus({preventScroll:true});
  editor.scrollIntoView({block:'start',behavior:'instant'});
 });
}
addEventListener('popstate',restore);
addEventListener('hashchange',restore);
addEventListener('pageshow',event=>{if(event.persisted)restore();});
document.addEventListener('click',event=>{
 if(!(event.target instanceof Element))return;
 if(event.target.closest('[data-lang-to]'))stop();
 else if(event.target.closest('[data-scene-link]')&&!event.defaultPrevented&&event.button===0&&
         !event.metaKey&&!event.ctrlKey&&!event.shiftKey&&!event.altKey)stop();
},true);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
function syncMotion(){
 stop();
 if(prefersReduce()){
  sceneMotion?.cancel();sceneMotion=undefined;
  for(const p of controls)p.impact.getAnimations().forEach(animation=>animation.cancel());
 }
 refresh(false);
}
systemReduce.addEventListener('change',syncMotion);
const motionAttributes=new MutationObserver(syncMotion);
motionAttributes.observe(document.documentElement,{attributes:true,attributeFilter:['data-motion']});
if(document.body)motionAttributes.observe(document.body,{attributes:true,attributeFilter:['data-motion']});
refresh(true);updateReturn();updateSceneLinks();
settleLab('ready');
} catch (error) {
 settleLab('fail', error);
}
