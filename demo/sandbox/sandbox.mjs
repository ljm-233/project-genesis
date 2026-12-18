/* SPDX-License-Identifier: AGPL-3.0-only */
import {simulate} from './physics.mjs';

const initial={x:32,y:32,vx:-3,vy:0,ax:0,ay:0,duration:5,walls:false};
const presets={
 still:{...initial,vx:0},
 drift:initial,
 gravity:{...initial,x:13,y:44,vx:6,vy:5,ay:-9.8,duration:5,walls:true},
 bounce:{...initial,x:48,y:22,vx:11,vy:7,duration:8,walls:true}
};
const fields=['x','y','vx','vy','ax','ay','duration'];
const bounds=[[1,63],[1,63],[-16,16],[-16,16],[-16,16],[-16,16],[.25,12]];
const reduce=matchMedia('(prefers-reduced-motion: reduce)');
const all=[...document.querySelectorAll('[data-sandbox]')];
const q=(s,k)=>s.querySelector('[data-'+k+']');
const controls=all.map(root=>({
 root, en:root.lang==='en', form:q(root,'settings'), field:q(root,'plot'), impact:q(root,'impact'),
 keys:Object.fromEntries(['state','pos','vel','gap','hits','time','time-range','play','future','route-b','trail','vector','halo','ball','ball-b','boundary','legend-b','boundary-b','legend-walls-b','feedback','error','show-vector','rate','share-fallback','share-url','clear','pin','export','export-config','share','back','forward','rewind'].map(k=>[k,q(root,k)]))
}));
function unpack(raw) {
 if(!raw) return null;
 const parts=raw.split(',');
 if(parts.length!==8 || !/^[01]$/.test(parts[7]) || parts.slice(0,7).some(p=>!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(p))) return null;
 const ns=parts.slice(0,7).map(n=>Number(Number(n).toFixed(2)));
 if(ns.some((n,i)=>!Number.isFinite(n) || n<bounds[i][0] || n>bounds[i][1])) return null;
 return {...Object.fromEntries(fields.map((key,i)=>[key,ns[i]])),walls:parts[7]==='1'};
}
function pack(item){return fields.map(key=>item[key]).concat(item.walls?1:0).join(',');}
let A,B,time,rate,vector,preset;
let raf=0,running=false,started=0,from=0,lastDraw=-1,invalid=false;
const clampTime=t=>Math.min(A.duration,Math.max(0,t));
function readAddress() {
 const u=new URL(location.href);
 A=unpack(u.searchParams.get('a'))??{...initial};
 B=unpack(u.searchParams.get('b'));
 const rawTime=Number(u.searchParams.get('t'));
 time=clampTime(Number.isFinite(rawTime)?rawTime:0);
 const speed=u.searchParams.get('r');
 rate=['0.5','1','2'].includes(speed)?Number(speed):1;
 vector=u.searchParams.get('v')!=='0';
 preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
}
function atB(t){return B&&t<=B.duration+1e-12?at(B,Math.min(t,B.duration)):null;}
function onField(s){return s&&s.x>=0&&s.x<=64&&s.y>=0&&s.y<=64;}
readAddress();
function active(){return controls[location.hash.endsWith('-en')?1:0];}
function tr(p,zh,en){return p.en?en:zh;}
function point(el,x,y){el.setAttribute('cx',x);el.setAttribute('cy',64-y);}
function at(config,t){return simulate(config,t);}
function path(samples){return samples.map((p,i)=>(i?'L':'M')+p.x.toFixed(3)+' '+(64-p.y).toFixed(3)).join('');}
function samples(config,t,count){return Array.from({length:count+1},(_,i)=>at(config,t*i/count));}
let trace=[];
function draw(p,t,flash=false) {
 const s=at(A,t), b=atB(t), k=p.keys;
 const inside=onField(s);
 point(k.ball,s.x,s.y);point(k.halo,s.x,s.y);
 k.ball.style.visibility=inside?'visible':'hidden';
 k.halo.style.visibility=inside?'visible':'hidden';
 if(b)point(k['ball-b'],b.x,b.y);
 k['ball-b'].style.visibility=onField(b)?'visible':'hidden';
 if (flash && !reduce.matches && p.lastHits!==undefined && s.hits>p.lastHits) {
   point(p.impact,s.x,s.y);
   p.impact.getAnimations().forEach(a=>a.cancel());
   p.impact.animate([{opacity:.9,r:'1.5px'},{opacity:0,r:'5.2px'}],{duration:360,easing:'ease-out'});
 }
 p.lastHits=s.hits;
 const lastIndex=Math.floor(t/A.duration*(trace.length-1));
 k.trail.setAttribute('d',path([...trace.slice(0,lastIndex+1),s]));
 k.vector.setAttribute('x1',s.x);k.vector.setAttribute('y1',64-s.y);
 k.vector.setAttribute('x2',s.x+s.vx*.37);k.vector.setAttribute('y2',64-s.y-s.vy*.37);
 k.vector.style.visibility=inside&&vector&&Math.hypot(s.vx,s.vy)>.05?'visible':'hidden';
 k.pos.textContent=s.x.toFixed(2)+', '+s.y.toFixed(2)+' m';
 k.vel.textContent=s.vx.toFixed(2)+', '+s.vy.toFixed(2)+' m/s';
 k.gap.textContent=b?Math.hypot(s.x-b.x,s.y-b.y).toFixed(2)+' m':B?tr(p,'B 已结束','B finished'):'—';
 k.hits.textContent=String(s.hits);
 k.time.textContent=t.toFixed(2)+' s';
 k['time-range'].value=String(t);
 k['time-range'].setAttribute('aria-valuetext',k.time.textContent);
 k.back.setAttribute('aria-disabled',String(t<=0));
 k.forward.setAttribute('aria-disabled',String(t>=A.duration));
 k.rewind.setAttribute('aria-disabled',String(t<=0));
}
function persist(){
 const next=new URL(location.href);
 next.searchParams.set('a',pack(A));
 if(B)next.searchParams.set('b',pack(B));else next.searchParams.delete('b');
 next.searchParams.set('t',String(time));
 next.searchParams.set('r',String(rate));
 next.searchParams.set('v',vector?'1':'0');
 if(next.href!==location.href)history.replaceState(history.state,'',next);
 for(const p of controls) {
  if(!p.keys['share-fallback'].hidden)p.keys['share-url'].value=next.href;
 }
 return next.href;
}
function updateButtons() {
 for (const p of controls) {
  const k=p.keys;p.root.dataset.running=String(running);
  k.state.textContent=invalid?tr(p,'条件无效','Invalid inputs'):running?tr(p,'播放中','Playing'):time>=A.duration?tr(p,'已结束','Finished'):time>0?tr(p,'已暂停','Paused'):tr(p,'就绪','Ready');
  k.play.textContent=running?tr(p,'暂停','Pause'):time>=A.duration?tr(p,'重播','Replay'):tr(p,'播放','Play');
  for(const key of ['play','pin','export','export-config','share'])k[key].disabled=invalid;
  k.back.setAttribute('aria-disabled',String(time<=0));
  k.forward.setAttribute('aria-disabled',String(time>=A.duration));
  k.rewind.setAttribute('aria-disabled',String(time<=0));
  if(invalid)k['share-fallback'].hidden=true;
 }
}
function refresh(syncForm) {
 trace=samples(A,A.duration,180);
 const da=path(trace), db=B?path(samples(B,Math.min(A.duration,B.duration),180)):'';
 for(const p of controls){
  const k=p.keys;
  if(syncForm){
   for(const key of fields)p.form.elements[key].value=String(A[key]);
   p.form.elements.walls.checked=A.walls;
   k.rate.value=String(rate);k['show-vector'].checked=vector;
  }
  for(const btn of p.root.querySelectorAll('[data-preset]'))btn.setAttribute('aria-pressed',String(btn.dataset.preset===preset));
  k.boundary.style.visibility=A.walls?'visible':'hidden';
  k.future.setAttribute('d',da);k['route-b'].setAttribute('d',db);
  k['boundary-b'].style.visibility=B?.walls&&!A.walls?'visible':'hidden';
  k['legend-walls-b'].hidden=!(B?.walls&&!A.walls);
  k['legend-b'].hidden=!B;k.clear.disabled=!B;
  k['time-range'].max=String(A.duration);
  k.error.textContent=invalid?tr(p,'请输入范围内的有限数值；画面暂时保留上一组有效条件。','Enter valid values in range. The preview still shows the last valid setup.'):'';
  draw(p,time);
 }
 updateButtons();
}
function stop(save=true) {
 if(raf)cancelAnimationFrame(raf);
 raf=0;
 if(!running)return;
 running=false;
 for(const p of controls)draw(p,time);
 updateButtons();if(save)persist();
}
function frame(now) {
 time=clampTime(from+(now-started)*rate/1000);
 const d=reduce.matches&&time<A.duration?Math.max(from,Math.floor(time*4)/4):time;
 if(d!==lastDraw){lastDraw=d;draw(active(),d,true);}
 if(time>=A.duration){stop();return;}
 raf=requestAnimationFrame(frame);
}
function seek(value) {
 stop(false);time=clampTime(value);
 for(const p of controls)draw(p,time);
 updateButtons();persist();
}
function toggle() {
 if(invalid)return;
 if(running){stop();return;}
 if(time>=A.duration)time=0;
 running=true;from=time;started=performance.now();lastDraw=-1;
 updateButtons();raf=requestAnimationFrame(frame);
}
for(const p of controls){
 const k=p.keys,listen=(key,fn)=>q(p.root,key).addEventListener('click',fn);
 q(p.root,'ready').hidden=false;
 p.form.addEventListener('submit',e=>e.preventDefault());
 p.field.addEventListener('click',event=>{
  const transform=p.field.getScreenCTM();
  if(!transform)return;
  const world=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse());
  if(world.x<0||world.x>64||world.y<0||world.y>64)return;
  const center=n=>Math.min(63,Math.max(1,Math.round(n*100)/100));
  stop(false);
  A={...A,x:center(world.x),y:center(64-world.y)};
  time=0;preset=null;invalid=false;refresh(true);persist();
 });
 p.form.addEventListener('input',e=>{
  if(!e.target.name)return;
  stop(false);
  const valid=p.form.checkValidity();
  invalid=!valid;
  if(!valid){refresh(false);return;}
  A={...Object.fromEntries(fields.map(key=>[key,p.form.elements[key].valueAsNumber])),walls:p.form.elements.walls.checked};
  preset=Object.keys(presets).find(key=>pack(presets[key])===pack(A))??null;
  time=clampTime(time);
  refresh(false);persist();
 });
 p.root.querySelectorAll('[data-preset]').forEach(btn=>btn.addEventListener('click',()=>{
  stop(false);A={...presets[btn.dataset.preset]};preset=btn.dataset.preset;time=0;invalid=false;refresh(true);persist();
 }));
 k['time-range'].addEventListener('input',()=>seek(k['time-range'].valueAsNumber));
 k.rate.addEventListener('change',()=>{
  rate=Number(k.rate.value);
  if(running){from=time;started=performance.now();}
  for(const o of controls)o.keys.rate.value=String(rate);
  persist();
 });
 k['show-vector'].addEventListener('change',()=>{
  vector=k['show-vector'].checked;
  for(const o of controls){o.keys['show-vector'].checked=vector;if(!running)draw(o,time);}
  if(running)lastDraw=-1;
  persist();
 });
 listen('play',toggle);listen('back',()=>{if(time>0)seek(time-.25);});listen('forward',()=>{if(time<A.duration)seek(time+.25);});listen('rewind',()=>{if(time>0)seek(0);});
 listen('pin',()=>{if(invalid)return;stop(false);B={...A};refresh(false);persist();k.feedback.textContent=tr(p,'已固定当前条件。现在修改 A 做对照。','Setup pinned. Change A to compare.');});
 listen('clear',()=>{stop(false);B=null;refresh(false);persist();k.feedback.textContent=tr(p,'已移除 B。','B removed.');});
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
 listen('export',()=>{
  if(invalid)return;
  const row=['t_s','a_x_m','a_y_m','a_vx_m_s','a_vy_m_s','a_wall_impacts'];
  if(B)row.push('b_x_m','b_y_m','b_vx_m_s','b_vy_m_s','b_wall_impacts','separation_m');
  const lines=[row.join(',')],times=Array.from({length:Math.floor(A.duration*4)+1},(_,i)=>i/4);
  if(times.at(-1)<A.duration)times.push(A.duration);
  for(const t of times){
   const a=at(A,t),b=atB(t), cells=[t,a.x,a.y,a.vx,a.vy,a.hits];
   if(B)cells.push(...(b?[b.x,b.y,b.vx,b.vy,b.hits,Math.hypot(a.x-b.x,a.y-b.y)]:['','','','','','']));
   lines.push(cells.map(n=>Number.isFinite(n)?Number(n.toFixed(6)):n).join(','));
  }
  saveFile('genesis-motion.csv','text/csv;charset=utf-8',lines.join('\n')+'\n');
 });
 listen('export-config',()=>{
  if(invalid)return;
  stop();
  const data={
   schema:'genesis-sandbox/v1',
   physics:{id:'constant-acceleration-elastic-axis-box/v1',width_m:64,height_m:64,radius_m:1,coordinates:'x-right, y-up',cornerCount:'two-axis-impacts'},
   A,B,view:{t_s:time,rate,showVelocity:vector},
   csv:{interval_s:.25,includeExactFinal:true,roundingDecimalPlaces:6,bAfterEnd:'empty'}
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
 readAddress();invalid=false;
 for(const p of controls){p.keys['share-fallback'].hidden=true;p.keys.feedback.textContent='';}
 refresh(true);updateReturn();
}
addEventListener('popstate',restore);
addEventListener('hashchange',restore);
addEventListener('pageshow',event=>{if(event.persisted)restore();});
document.addEventListener('click',event=>{if(event.target.closest('[data-lang-to]'))stop();},true);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
reduce.addEventListener('change',()=>{
 stop();
 if(reduce.matches)for(const p of controls)p.impact.getAnimations().forEach(animation=>animation.cancel());
 refresh(false);
});
refresh(true);updateReturn();
