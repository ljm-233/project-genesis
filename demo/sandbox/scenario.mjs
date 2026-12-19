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
