/* SPDX-License-Identifier: AGPL-3.0-only */
export const LEGACY=['x','y','vx','vy','ax','ay','duration','walls'];
export const DEFAULTS=Object.freeze({width:64,height:64,radius:1,mass:1,fx:0,fy:0,forceStart:0,forceEnd:0});
export const FIELDS=[...LEGACY,...Object.keys(DEFAULTS)];
const numberPattern=/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
export const isUnderflow=(n,raw)=>n===0&&/[1-9]/.test(raw.split(/[eE]/,1)[0]);
export function checkScenario(input) {
 if(!input||typeof input!=='object'||Array.isArray(input))throw new Error('shape');
 const s={};
 for(const k of FIELDS){const v=input[k];if(k==='walls'?typeof v!=='boolean':!Number.isFinite(v))throw new Error(k);s[k]=v;}
 for(const k of ['width','height','radius','mass','duration'])if(!(s[k]>0))throw new Error(k);
 const {radius:r,width:w,height:h,x,y,forceStart,forceEnd,walls}=s;
 if(!(r<w-r&&r<h-r))throw new Error('clearance');
 if(walls&&(x<r||x>w-r||y<r||y>h-r))throw new Error('launch');
 if(forceStart<0||forceEnd<forceStart)throw new Error('force-order');
 return s;
}
export function pack(item){return FIELDS.map(k=>k==='walls'?Number(item[k]):item[k]).join(',');}
export function unpack(raw){
 const parts=raw.split(',');
 if(parts.length!==8&&parts.length!==16)throw new Error('shape');
 const s={...DEFAULTS};
 for(let i=0;i<parts.length;i++){
  const k=FIELDS[i],v=parts[i];
  if(k==='walls'){if(v!=='0'&&v!=='1')throw new Error(k);s[k]=v==='1';}
  else {const n=Number(v);if(!numberPattern.test(v)||!Number.isFinite(n)||isUnderflow(n,v))throw new Error(k);s[k]=n;}
 }
 return checkScenario(s);
}
export function decodeExperiment(data){
 if(!data||!['genesis-sandbox/v1','genesis-sandbox/v2'].includes(data.schema))throw new Error('schema');
 const legacy=data.schema.endsWith('/v1');
 const parse=s=>checkScenario(legacy?{...DEFAULTS,...s}:s);
 const A=parse(data.A),B=data.B===null?null:parse(data.B), view=data.view;
 if(!view||!Number.isFinite(view.t_s)||view.t_s<0||view.t_s>A.duration||![.5,1,2].includes(view.rate)||typeof view.showVelocity!=='boolean')throw new Error('view');
 return {A,B,view};
}
export function decodeExperimentText(text){
 const data=JSON.parse(text);
 // JSON.parse rounds tiny nonzero number tokens to zero. Match strings first
 // so escaped quotes, property names and strings containing numbers stay intact.
 const tokens=/"(?:[^"\\]|\\[\s\S])*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
 for(const [token] of text.matchAll(tokens)){
  if(token[0]!=='"'&&isUnderflow(Number(token),token))throw new Error('underflow');
 }
 return decodeExperiment(data);
}
export function csvTimes(duration){
 // Keep the historical sampling cadence until a CSV would exceed 10,001 rows.
 const count=Math.min(10000,Math.floor(duration*4));
 const interval=duration>2500?duration/10000:.25;
 const times=Array.from({length:count},(_,i)=>i*interval);
 if(count>0&&duration<=2500&&count*interval<duration)times.push(count*interval);
 if(!times.length)times.push(0);
 if(times.at(-1)<duration)times.push(duration);
 return {times,interval};
}

// Direct-manipulation helpers shared by the plot drag state machine and tests.
export const DRAG_THRESHOLD_PX=4;
export const MAX_DRAG_SPEED=1000;
export const KEY_STEP=1;
export const KEY_LARGE_STEP=5;
export const PLOT_BOUNDS=Object.freeze({minX:-5,minY:-4,maxX:69,maxY:69});
const finite=(...values)=>values.every(Number.isFinite);
export function dragMoved(dx,dy,threshold=DRAG_THRESHOLD_PX){
 if(!finite(dx,dy,threshold)||!(threshold>0))throw new Error('drag');
 return dx*dx+dy*dy>=threshold*threshold;
}
// Plot user units: the world origin is at the bottom-left of the 64 × 64 plot square.
export function svgToWorld(sx,sy,scaleUnit){
 if(!finite(sx,sy,scaleUnit)||!(scaleUnit>0))throw new Error('coords');
 return {x:(sx/64)*scaleUnit,y:((64-sy)/64)*scaleUnit};
}
export function clampArenaPoint(x,y,scene){
 if(!finite(x,y))throw new Error('coords');
 if(!scene||!finite(scene.width,scene.height)||!(scene.width>0)||!(scene.height>0))throw new Error('shape');
 return {x:Math.min(scene.width,Math.max(0,x)),y:Math.min(scene.height,Math.max(0,y))};
}
// Pointer drags use a 0.01 world-unit grid; huge imported values are left intact.
export function roundDrag(n){
 if(!finite(n))throw new Error('number');
 if(Math.abs(n)>=1e12)return n;
 const r=Math.round(n*100)/100;
 return r===0?0:r;
}
export function clampVelocity(vx,vy,max=MAX_DRAG_SPEED){
 if(!finite(vx,vy,max)||!(max>0))throw new Error('velocity');
 const clamp=n=>Math.min(max,Math.max(-max,n));
 return {vx:clamp(vx),vy:clamp(vy)};
}
// Dragging moves the velocity tip by the supplied delta; callers map pointer
// movement to m/s using the arrow's display scale.
export function velocityFromDrag(start,dx,dy,max=MAX_DRAG_SPEED){
 if(!start||!finite(start.vx,start.vy,dx,dy))throw new Error('velocity');
 return clampVelocity(start.vx+dx,start.vy+dy,max);
}
// Keep the velocity handle inside the plot while preserving its direction components.
export function clampVelocityToPlot(vx,vy,ball,plot=PLOT_BOUNDS,max=MAX_DRAG_SPEED,scale=1){
 if(!finite(vx,vy,max,scale)||!(max>0)||!(scale>0)||!ball||!finite(ball.x,ball.y)||!plot||
    !finite(plot.minX,plot.minY,plot.maxX,plot.maxY)||plot.maxX<plot.minX||plot.maxY<plot.minY)throw new Error('velocity');
 const loX=Math.max(-max,(plot.minX-ball.x)/scale),hiX=Math.min(max,(plot.maxX-ball.x)/scale);
 const loY=Math.max(-max,(ball.y-plot.maxY)/scale),hiY=Math.min(max,(ball.y-plot.minY)/scale);
 const clamp=(v,lo,hi)=>lo>hi?0:Math.min(hi,Math.max(lo,v));
 return {vx:clamp(vx,loX,hiX),vy:clamp(vy,loY,hiY)};
}
export function arrowKeyDelta(key,{step=KEY_STEP,shift=false}={}){
 if(!finite(step)||!(step>0))throw new Error('step');
 const size=shift?step*KEY_LARGE_STEP:step;
 if(key==='ArrowLeft')return {dx:-size,dy:0};
 if(key==='ArrowRight')return {dx:size,dy:0};
 if(key==='ArrowUp')return {dx:0,dy:size};
 if(key==='ArrowDown')return {dx:0,dy:-size};
 return null;
}
// Nearest active handle in normalized radius; earlier entries win exact ties.
// An optional priority biases overlapping hit targets (ball first) without
// hiding the velocity handle when its arrow tip is clearly closer.
export function pickPlotHandle(point,handles){
 if(!point||!finite(point.x,point.y)||!handles||typeof handles!=='object')return null;
 let best=null,bestRatio=Infinity;
 for(const [name,h] of Object.entries(handles)){
  if(!h||!h.active||!finite(h.x,h.y,h.r)||!(h.r>0))continue;
  const d=Math.hypot(point.x-h.x,point.y-h.y);
  if(d>h.r)continue;
  const bias=finite(h.priority)?h.priority:0;
  const ratio=d/h.r-bias;
  if(ratio<bestRatio){best=name;bestRatio=ratio;}
 }
 return best;
}
export function sceneSettingsDiff(a,b){
 if(!a||!b)return null;
 const changed=[];
 for(const k of FIELDS)if(a[k]!==b[k])changed.push(k);
 return changed;
}
export function motionDiff(a,b){
 if(!a||!b)return null;
 const dx=a.x-b.x,dy=a.y-b.y,dvx=a.vx-b.vx,dvy=a.vy-b.vy,dHits=a.hits-b.hits;
 return {dx,dy,dvx,dvy,dHits,separation:Math.hypot(dx,dy),same:dx===0&&dy===0&&dvx===0&&dvy===0&&dHits===0};
}
export function formatNumber(n){
 if(!Number.isFinite(n))return '—';
 return Math.abs(n)>999999||(Math.abs(n)>0&&Math.abs(n)<.001)?n.toExponential(3):String(Number(n.toPrecision(7)));
}
export function formatDelta(n){
 if(!Number.isFinite(n))return '—';
 if(n===0)return '0';
 return (n>0?'+':'−')+formatNumber(Math.abs(n));
}
