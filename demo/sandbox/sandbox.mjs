/* SPDX-License-Identifier: AGPL-3.0-only */
import {simulate} from './physics.mjs?v=wallrange1';
import {DEFAULTS,FIELDS,checkScenario,pack,unpack,decodeExperimentText,csvTimes,isUnderflow,PLOT_BOUNDS,MAX_DRAG_SPEED,dragMoved,svgToWorld,clampArenaPoint,roundDrag,velocityFromDrag,clampVelocityToPlot,arrowKeyDelta,pickPlotHandle,sceneSettingsDiff,motionDiff,formatNumber,formatDelta} from './scenario.mjs?v=lab9';

const initial={...DEFAULTS,x:32,y:32,vx:-3,vy:0,ax:0,ay:0,duration:5,walls:false};
const VELOCITY_ARROW_SCALE=1.5;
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
 keys:Object.fromEntries(['state','pos','vel','gap','hits','time','time-range','play','future','route-b','trail','vector','halo','ball','ball-b','boundary','legend-b','boundary-b','legend-walls-b','feedback','error','show-vector','rate','share-fallback','share-url','clear','pin','restore-a','export','export-config','share','back','forward','rewind','ball-handles','vector-handles','ball-handle','ball-hit','vector-handle','vector-hit','compare','compare-badge','compare-summary','compare-gap','compare-pos','compare-vel','compare-hits','compare-setup','compare-live'].map(k=>[k,q(root,k)]))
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
let drag=null,suppressClick=false,announceTimer=0;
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
const short=formatNumber;
const inPlot=(x,y)=>Number.isFinite(x)&&Number.isFinite(y)&&x>=PLOT_BOUNDS.minX&&x<=PLOT_BOUNDS.maxX&&y>=PLOT_BOUNDS.minY&&y<=PLOT_BOUNDS.maxY;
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
 syncHandleRadii(p);
}
function syncHandleRadii(p){
 const k=p.keys,rect=p.field.getBoundingClientRect();
 const unitPx=rect.width>0?rect.width/74:0;
 const hit=unitPx>0?Math.max(2.6,Math.min(8,22/unitPx)):3;
 k['ball-hit'].setAttribute('r',String(hit));
 k['vector-hit'].setAttribute('r',String(hit));
 k['ball-handle'].setAttribute('r',String(screen(A.radius)+.55));
 k['vector-handle'].setAttribute('r','1.2');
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
function reasonMessage(p,reason){
 const messages={
  clearance:tr(p,'场地宽和高都必须大于球的直径。','Both dimensions must exceed the ball diameter.'),
  launch:tr(p,'起点侵入了墙面，请改坐标或关闭墙面。','The starting disk overlaps a wall. Change its center or turn walls off.'),
  'force-order':tr(p,'施力开始不能小于零，结束不能早于开始。','Force start must be nonnegative and stop cannot be earlier than start.'),
  'wall-range':tr(p,'开启墙面时，这个时长超出了可可靠判断碰壁的范围。请缩短时长或关闭墙面。','With walls on, this duration exceeds the reliable wall-contact range. Shorten it or turn off walls.'),
  shape:tr(p,'这不是有效的场景数据。','This is not valid scene data.'),
  view:tr(p,'链接中的时间、播放速度或箭头设置无效。请选择预设或导入 JSON 修复。','The link has an invalid time, rate or arrow setting. Use a preset or import JSON to repair it.')
 };
 return messages[reason]??null;
}
function setHandleState(p,name,active){
 const group=p.keys[name+'-handles'],ring=p.keys[name+'-handle'];
 group.dataset.active=active?'true':'false';
 ring.setAttribute('tabindex',active?'0':'-1');
 ring.setAttribute('aria-disabled',String(!active));
 if(active)ring.removeAttribute('aria-hidden');else ring.setAttribute('aria-hidden','true');
}
function updateHandleLabels(p){
 const k=p.keys;
 const ball=tr(p,`A 球起点：x ${short(A.x)} 米，y ${short(A.y)} 米。拖动或按方向键移动（Shift 每次 5 米）。`,`Ball A start: x ${short(A.x)} m, y ${short(A.y)} m. Drag or use arrow keys to move (Shift moves 5 m).`);
 const vel=tr(p,`A 初速度箭头：vₓ ${short(A.vx)} 米/秒，vᵧ ${short(A.vy)} 米/秒。拖动或按方向键调整（Shift 每次 5 米/秒）。`,`Ball A initial velocity arrow: vₓ ${short(A.vx)} m/s, vᵧ ${short(A.vy)} m/s. Drag or use arrow keys to adjust (Shift changes 5 m/s).`);
 if(k['ball-handle'].getAttribute('aria-label')!==ball)k['ball-handle'].setAttribute('aria-label',ball);
 if(k['vector-handle'].getAttribute('aria-label')!==vel)k['vector-handle'].setAttribute('aria-label',vel);
}
const settingNames={
 zh:{width:'场地宽',height:'场地高',radius:'球半径',mass:'质量',x:'x',y:'y',vx:'vₓ',vy:'vᵧ',ax:'aₓ',ay:'aᵧ',duration:'时长',walls:'墙面',fx:'Fₓ',fy:'Fᵧ',forceStart:'开始',forceEnd:'停止'},
 en:{width:'Width',height:'Height',radius:'Radius',mass:'Mass',x:'x',y:'y',vx:'vₓ',vy:'vᵧ',ax:'aₓ',ay:'aᵧ',duration:'Duration',walls:'Walls',fx:'Fₓ',fy:'Fᵧ',forceStart:'Start',forceEnd:'Stop'}
};
const settingLabel=(p,k)=>settingNames[p.en?'en':'zh'][k]??k;
const settingValue=(p,k,v)=>k==='walls'?tr(p,v?'开':'关',v?'On':'Off'):short(v);
function settingsDiffText(p){
 if(!B)return tr(p,'初始条件差异：—','Initial settings difference: —');
 const changed=sceneSettingsDiff(A,B);
 if(!changed.length)return tr(p,'初始条件与 B 相同。','Initial settings match B.');
 return tr(p,'初始条件差异（B → A）：','Initial settings difference (B → A): ')+
  changed.map(k=>`${settingLabel(p,k)} ${settingValue(p,k,B[k])} → ${settingValue(p,k,A[k])}`).join(tr(p,'；','; '))+tr(p,'。','.');
}
function renderCompare(p,s,b){
 const k=p.keys,hasB=!!B;
 k.compare.dataset.hasB=String(hasB);
 if(!B){
  display(k['compare-badge'],tr(p,'B 未固定','B not pinned'));
  for(const key of ['compare-gap','compare-pos','compare-vel','compare-hits'])display(k[key],'—');
  display(k['compare-summary'],tr(p,'固定 A 为 B 后，这里会按当前时刻汇总 A 与 B 的差异。','Pin A as B to summarize A/B differences at the current time.'));
  display(k['compare-setup'],tr(p,'初始条件差异：—','Initial settings difference: —'));
  return;
 }
 display(k['compare-setup'],settingsDiffText(p));
 if(!b){
  display(k['compare-badge'],tr(p,'B 已结束','B ended'));
  for(const key of ['compare-gap','compare-pos','compare-vel','compare-hits'])display(k[key],'—');
  display(k['compare-summary'],tr(p,`B 已在 ${short(B.duration)} s 结束；当前时刻没有 B 数据。`,`B ended at ${short(B.duration)} s; there is no B data at the current time.`));
  return;
 }
 const d=motionDiff(s,b);
 display(k['compare-badge'],tr(p,'B 已固定','B pinned'));
 const sepText=Number.isFinite(d.separation)?short(d.separation)+' m':tr(p,'超出数值范围','Out of numerical range');
 display(k['compare-gap'],sepText);
 display(k['compare-pos'],`Δx ${formatDelta(d.dx)}, Δy ${formatDelta(d.dy)} m`);
 display(k['compare-vel'],`Δvₓ ${formatDelta(d.dvx)}, Δvᵧ ${formatDelta(d.dvy)} m/s`);
 display(k['compare-hits'],tr(p,`A ${s.hits} / B ${b.hits} / 差 ${formatDelta(d.dHits)}`,`A ${s.hits} / B ${b.hits} / Δ ${formatDelta(d.dHits)}`));
 const stamp=tr(p,`t = ${short(time)} s${time>=A.duration?'（终态）':''}`,`t = ${short(time)} s${time>=A.duration?' (final)':''}`);
 let summary;
 if(d.same){
  summary=tr(p,`${stamp}：A 与 B 相距 ${sepText}，位置、速度和碰壁次数相同。`,`${stamp}: A and B are ${sepText} apart; position, velocity and wall impacts match.`);
 }else{
  const parts=[tr(p,`相距 ${sepText}`,`${sepText} apart`)];
  if(d.dx!==0||d.dy!==0)parts.push(tr(p,`位置差 (Δx ${formatDelta(d.dx)}, Δy ${formatDelta(d.dy)}) m`,`position Δ (Δx ${formatDelta(d.dx)}, Δy ${formatDelta(d.dy)}) m`));
  if(d.dvx!==0||d.dvy!==0)parts.push(tr(p,`速度差 (Δvₓ ${formatDelta(d.dvx)}, Δvᵧ ${formatDelta(d.dvy)}) m/s`,`velocity Δ (Δvₓ ${formatDelta(d.dvx)}, Δvᵧ ${formatDelta(d.dvy)}) m/s`));
  if(d.dHits!==0)parts.push(tr(p,`碰壁 A ${s.hits} / B ${b.hits}（差 ${formatDelta(d.dHits)}）`,`wall impacts A ${s.hits} / B ${b.hits} (Δ ${formatDelta(d.dHits)})`));
  summary=stamp+tr(p,'：',': ')+parts.join(tr(p,'；','; '))+tr(p,'。','.');
 }
 display(k['compare-summary'],summary);
}
function compareAnnouncement(p){
 const summary=(p.keys['compare-summary'].textContent||'').trim();
 return tr(p,'A/B 对照：','A/B comparison: ')+summary;
}
function scheduleAnnounce(delay=350){
 if(announceTimer)clearTimeout(announceTimer);
 announceTimer=0;
 // Invalid settings retain the last valid plot, not a current comparison.
 if(invalid){active().keys['compare-live'].textContent='';return;}
 if(running||drag)return;
 announceTimer=setTimeout(()=>{
  announceTimer=0;
  if(invalid){active().keys['compare-live'].textContent='';return;}
  if(running||drag)return;
  const p=active(),text=compareAnnouncement(p);
  if(text&&text!==p.keys['compare-live'].textContent)p.keys['compare-live'].textContent=text;
 },delay);
}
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
 const bx=screen(s.x),by=64-screen(s.y);
 const velocityFinite=Number.isFinite(s.vx)&&Number.isFinite(s.vy)&&Number.isFinite(bx)&&Number.isFinite(by);
 const tipX=velocityFinite?bx+s.vx*VELOCITY_ARROW_SCALE:NaN,tipY=velocityFinite?by-s.vy*VELOCITY_ARROW_SCALE:NaN;
 const m=Math.hypot(s.vx,s.vy);
 const clampSvg=n=>Math.max(-1e6,Math.min(1e6,n));
 if(inside&&velocityFinite){
  k.vector.setAttribute('x1',bx);k.vector.setAttribute('y1',by);
  k.vector.setAttribute('x2',clampSvg(tipX));k.vector.setAttribute('y2',clampSvg(tipY));
 }
 k.vector.style.visibility=inside&&vector&&velocityFinite&&m>.01?'visible':'hidden';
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
 // Direct-manipulation targets follow the visible ball and velocity arrow tip.
 const ballActive=inside&&!invalid;
 setHandleState(p,'ball',ballActive);
 if(inside&&Number.isFinite(bx)&&Number.isFinite(by)){
  for(const el of [k['ball-handle'],k['ball-hit']]){el.setAttribute('cx',bx);el.setAttribute('cy',by);}
 }
 const vectorOnPlot=velocityFinite&&inPlot(tipX,tipY);
 if(inside&&vectorOnPlot){
  for(const el of [k['vector-handle'],k['vector-hit']]){el.setAttribute('cx',tipX);el.setAttribute('cy',tipY);}
 }
 const vectorActive=inside&&vector&&!invalid&&vectorOnPlot;
 setHandleState(p,'vector',vectorActive);
 p.handles={
  ball:{active:ballActive,x:bx,y:by,r:Number(k['ball-hit'].getAttribute('r'))||2.8,priority:.15},
  velocity:{active:vectorActive,x:tipX,y:tipY,r:Number(k['vector-hit'].getAttribute('r'))||2.8}
 };
 renderCompare(p,s,b);
 if(!running&&!drag)updateHandleLabels(p);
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
  const field=p.form.elements[invalidReason];
  const reason=invalid?reasonMessage(p,invalidReason):null;
  k.error.textContent=invalid?(reason??(field?tr(p,`请检查「${field.labels?.[0]?.textContent.trim()}」的数值。`,`Check the value for ${field.labels?.[0]?.textContent.trim()}.`):tr(p,'无法应用：文件格式无效，或数值、碰撞次数超出了计算能力。','Cannot apply: invalid file format, or numerical or impact workload exceeds the solver limit.'))):'';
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
 updateButtons();if(save){persist();scheduleAnnounce(200);}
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
 updateButtons();persist();scheduleAnnounce(300);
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
function pointerSvg(p,event){
 const transform=p.field.getScreenCTM();
 if(!transform)return null;
 const svg=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse());
 return Number.isFinite(svg.x)&&Number.isFinite(svg.y)?{x:svg.x,y:svg.y}:null;
}
function ballSvgPoint(scene){return {x:screen(scene.x),y:64-screen(scene.y)};}
function dragFeedback(p,kind,e){
 if(kind==='velocity')return tr(p,'这个速度不能应用，原场景未改。','This velocity cannot be applied. The scene is unchanged.');
 const base=reasonMessage(p,e?.message);
 if(base)return base+(drag?.applied
  ? tr(p,'已保留最后有效位置。',' The last valid position was kept.')
  : tr(p,'原场景未改。',' The scene is unchanged.'));
 return tr(p,'这个起点不能应用，原场景未改。','This starting point cannot be applied. The scene is unchanged.');
}
function applyDragCandidate(p,patch,key){
 if(drag&&drag.lastKey===key)return drag.lastOk;
 try{
  const next=checkRun({...A,...patch});
  A=next;invalid=false;invalidReason='';time=0;preset=null;unfinished=null;
  refresh(true);
  p.keys.feedback.textContent='';
  if(drag){drag.lastKey=key;drag.lastOk=true;drag.applied=true;}
  const now=performance.now();
  if(!drag||now-drag.lastPersist>=250){if(drag)drag.lastPersist=now;persist();}
  return true;
 }catch(e){
  p.keys.feedback.textContent=dragFeedback(p,drag?.kind,e);
  if(drag){drag.lastKey=key;drag.lastOk=false;}
  return false;
 }
}
function startDrag(p,event){
 if(!drag||drag.started)return;
 ++editGeneration;
 stop(false);
 time=0;preset=null;unfinished=null;
 drag.started=true;
 drag.startSvg=drag.startSvg??pointerSvg(p,event)??{x:0,y:0};
 drag.startWorld=svgToWorld(drag.startSvg.x,drag.startSvg.y,scaleUnit);
 drag.startA=drag.startA??{x:A.x,y:A.y};
 drag.startV=drag.startV??{vx:A.vx,vy:A.vy};
 drag.lastPersist=0;
 p.field.dataset.dragging=drag.kind;
 p.field.classList.add('is-dragging');
 refresh(true);
}
function updateDrag(p,event){
 if(!drag||!drag.started||drag.p!==p)return;
 const svg=pointerSvg(p,event);
 if(!svg)return;
 if(drag.kind==='ball'){
  let patch,key;
  try{
   const world=svgToWorld(svg.x,svg.y,scaleUnit);
   // Preserve where the pointer grabbed the handle: move by pointer delta
   // instead of snapping the ball center to the pointer.
   const dx=world.x-drag.startWorld.x,dy=world.y-drag.startWorld.y;
   const clamped=clampArenaPoint(drag.startA.x+dx,drag.startA.y+dy,A);
   const x=roundDrag(clamped.x),y=roundDrag(clamped.y);
   key='p:'+x+','+y;patch={x,y};
  }catch{return;}
  applyDragCandidate(p,patch,key);
 }else{
  let patch,key;
  try{
   const dx=(svg.x-drag.startSvg.x)/VELOCITY_ARROW_SCALE,dy=(drag.startSvg.y-svg.y)/VELOCITY_ARROW_SCALE;
   const raw=velocityFromDrag(drag.startV,dx,dy);
   const limited=clampVelocityToPlot(raw.vx,raw.vy,ballSvgPoint(A),PLOT_BOUNDS,MAX_DRAG_SPEED,VELOCITY_ARROW_SCALE);
   const vx=roundDrag(limited.vx),vy=roundDrag(limited.vy);
   key='v:'+vx+','+vy;patch={vx,vy};
  }catch{return;}
  applyDragCandidate(p,patch,key);
 }
}
function finishDrag(){
 if(!drag)return;
 const d=drag;
 drag=null;
 const p=d.p;
 delete p.field.dataset.dragging;
 p.field.classList.remove('is-dragging');
 try{if(p.field.hasPointerCapture?.(d.pointerId))p.field.releasePointerCapture(d.pointerId);}catch{}
 if(d.started){
  if(!d.applied){
   preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
   refresh(true);
  }else refresh(false);
  persist();
  scheduleAnnounce(150);
 }else if(!running)updateHandleLabels(p);
 setTimeout(()=>{suppressClick=false;},0);
}
function setupPlotInteraction(p){
 const field=p.field;
 field.addEventListener('pointerdown',event=>{
  if(event.pointerType==='mouse'&&event.button!==0)return;
  if(drag)return;
  const pt=pointerSvg(p,event);
  if(!pt)return;
  const kind=pickPlotHandle(pt,p.handles||{});
  if(!kind){suppressClick=false;return;}
  if(invalid){
   suppressClick=true;setTimeout(()=>{suppressClick=false;},0);
   p.keys.feedback.textContent=tr(p,'先修正实验条件，再拖动。','Correct the experiment settings before dragging.');
   return;
  }
  event.preventDefault();
  suppressClick=true;
  try{field.setPointerCapture(event.pointerId);}catch{}
  drag={pointerId:event.pointerId,kind,p,startClient:{x:event.clientX,y:event.clientY},started:false,applied:false,lastKey:null,lastOk:false,lastPersist:0,startSvg:{x:pt.x,y:pt.y},startA:{x:A.x,y:A.y},startV:{vx:A.vx,vy:A.vy}};
 });
 field.addEventListener('pointermove',event=>{
  if(!drag||drag.p!==p||drag.pointerId!==event.pointerId)return;
  if(!drag.started){
   const dx=event.clientX-drag.startClient.x,dy=event.clientY-drag.startClient.y;
   if(!dragMoved(dx,dy))return;
   startDrag(p,event);
  }
  if(event.cancelable)event.preventDefault();
  updateDrag(p,event);
 });
 const finish=event=>{
  if(!drag||drag.p!==p||drag.pointerId!==event.pointerId)return;
  finishDrag();
 };
 field.addEventListener('pointerup',finish);
 field.addEventListener('pointercancel',finish);
 field.addEventListener('lostpointercapture',event=>{
  if(drag&&drag.p===p&&drag.pointerId===event.pointerId)finishDrag();
 });
 // Chrome does not honor touch-action on SVG children for pan cancellation; prevent
 // scrolling only when the touch actually began on an active handle.
 field.addEventListener('touchstart',event=>{
  if(event.touches.length!==1)return;
  if(drag&&drag.p===p){if(event.cancelable)event.preventDefault();return;}
  const touch=event.touches[0];
  const pt=pointerSvg(p,{clientX:touch.clientX,clientY:touch.clientY});
  if(pt&&pickPlotHandle(pt,p.handles||{})&&event.cancelable)event.preventDefault();
 },{passive:false});
}
function setupHandleKeys(p){
 for(const [kind,handle] of [['ball',p.keys['ball-handle']],['velocity',p.keys['vector-handle']]]){
  handle.addEventListener('keydown',event=>{
   if(event.defaultPrevented||event.altKey||event.ctrlKey||event.metaKey)return;
   if(invalid)return;
   const delta=arrowKeyDelta(event.key,{shift:event.shiftKey});
   if(!delta)return;
   event.preventDefault();
   try{
    let patch;
    if(kind==='ball'){
     const c=clampArenaPoint(A.x+delta.dx,A.y+delta.dy,A);
     patch={x:roundDrag(c.x),y:roundDrag(c.y)};
    }else{
     const limited=clampVelocityToPlot(A.vx+delta.dx,A.vy+delta.dy,ballSvgPoint(A),PLOT_BOUNDS,MAX_DRAG_SPEED,VELOCITY_ARROW_SCALE);
     patch={vx:roundDrag(limited.vx),vy:roundDrag(limited.vy)};
    }
    const next=checkRun({...A,...patch});
    ++editGeneration;stop(false);A=next;invalid=false;invalidReason='';time=0;preset=null;unfinished=null;
    refresh(true);p.keys.feedback.textContent='';persist();scheduleAnnounce(150);
   }catch(e){
    p.keys.feedback.textContent=dragFeedback(p,kind==='velocity'?'velocity':'position',e);
   }
  });
 }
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
  if(suppressClick){suppressClick=false;return;}
  if(event.button!==0)return;
  if(invalid){k.feedback.textContent=tr(p,'先修正实验条件，再在图上放球。','Correct the experiment settings before placing the disk.');return;}
  const svg=pointerSvg(p,event);
  if(!svg)return;
  const world=svgToWorld(svg.x,svg.y,scaleUnit);
  const x=world.x,y=world.y;
  if(x<0||x>A.width||y<0||y>A.height){k.feedback.textContent=tr(p,'这个点不在 A 场地。可用坐标输入设置图外起点。','That point is outside Arena A. Enter coordinates for an outside start.');return;}
  try{
   const next=checkRun({...A,x,y});
   stop(false);++editGeneration;A=next;time=0;preset=null;invalid=false;invalidReason='';unfinished=null;
   k.feedback.textContent='';refresh(true);persist();scheduleAnnounce(200);
  }catch(e){k.feedback.textContent=tr(p,'这个起点不能应用，原场景未改。','This starting point cannot be applied. The scene is unchanged.');}
 });
 setupPlotInteraction(p);
 setupHandleKeys(p);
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
  scheduleAnnounce(400);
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
   scheduleAnnounce(200);
  }catch(e){
   if(generation===editGeneration)reportFeedback('导入失败，原场景未改。请选择有效的实验 JSON。','Import failed. The current scene is unchanged. Choose a valid experiment JSON.');
  }
 });
 p.root.querySelectorAll('[data-preset]').forEach(btn=>btn.addEventListener('click',()=>{
  ++editGeneration;stop(false);A={...presets[btn.dataset.preset]};preset=btn.dataset.preset;time=0;invalid=false;invalidReason='';unfinished=null;k.feedback.textContent='';refresh(true);persist();confirmScene(k.state);scheduleAnnounce(200);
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
 listen('pin',()=>{if(invalid)return;++editGeneration;stop(false);B={...A};refresh(false);persist();k.feedback.textContent=tr(p,'已固定当前条件。现在修改 A 做对照。','Setup pinned. Change A to compare.');confirmScene(k['legend-b']);scheduleAnnounce(150);});
 listen('restore-a',()=>{
  if(!B)return;
  ++editGeneration;stop(false);
  A={...B};time=clampTime(time);
  invalid=false;invalidReason='';unfinished=null;
  preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
  refresh(true);persist();
  k.feedback.textContent=tr(p,'已用 B 恢复 A，基准 B 未变。','A restored from B; baseline B is unchanged.');
  confirmScene(k.feedback);scheduleAnnounce(150);
 });
 listen('clear',()=>{if(invalid||!B)return;++editGeneration;stop(false);B=null;refresh(false);persist();k.feedback.textContent=tr(p,'已移除 B。','B removed.');confirmScene(k.feedback);scheduleAnnounce(150);});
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
 if(drag)finishDrag();
 if(announceTimer){clearTimeout(announceTimer);announceTimer=0;}
 stop(false);
 readAddress();
 if(unfinished?.scene===pack(A)){invalid=true;invalidReason=unfinished.reason;}
 else unfinished=null;
 for(const p of controls){p.keys['share-fallback'].hidden=true;p.keys.feedback.textContent='';p.keys['compare-live'].textContent='';}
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
document.addEventListener('visibilitychange',()=>{if(document.hidden){if(drag)finishDrag();stop();}});
let handleResizeFrame=0;
addEventListener('resize',()=>{
 if(handleResizeFrame)return;
 handleResizeFrame=requestAnimationFrame(()=>{handleResizeFrame=0;for(const p of controls)syncHandleRadii(p);});
});
let reducedMotion=prefersReduce();
function syncMotion(){
 const nextReduced=prefersReduce();
 if(nextReduced===reducedMotion)return;
 reducedMotion=nextReduced;
 stop();
 if(reducedMotion){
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
// The loaded grid becomes visible only now, so size hit targets against real layout.
if(typeof ResizeObserver==='function'){
 const handleObserver=new ResizeObserver(()=>{for(const p of controls)syncHandleRadii(p);});
 for(const p of controls)handleObserver.observe(p.field);
}
requestAnimationFrame(()=>{for(const p of controls)syncHandleRadii(p);});
} catch (error) {
 settleLab('fail', error);
}
