/* SPDX-License-Identifier: AGPL-3.0-only */
/**
 * Ideal disk with adjustable bounds; defaults to radius one in a 64 × 64 m box.
 * Units: m, s, m/s, m/s², kg and N. Optional world-frame force adds
 * F/m to the baseline acceleration on [forceStart, forceEnd); no impulses.
 * Independent axes and perfectly elastic axis-aligned
 * walls, no drag or friction. Outward acceleration against a resting wall
 * is balanced by the normal reaction. The model is not a learned predictor.
 * hits counts wall impacts with nonzero normal velocity (corner: two).
 */
const MAX_EXPLICIT_EVENTS=8192;
const computed = (...values) => {
  if(!values.every(Number.isFinite))throw new RangeError("Motion exceeds the numerical range");
  return values;
};

// Return the positive root for motion approaching wall in outward direction.
// The equivalent form 2*d/(vOut + speed) avoids cancellation near the wall.
function contact(p,v,a,wall,direction) {
  const d=(wall-p)*direction, vOut=v*direction, aOut=a*direction;
  if(d===0){
    if(vOut>0)return [0,vOut];
    if(vOut<0 && aOut>0)return [-2*vOut/aOut,-vOut];
    return [Infinity,0];
  }
  // For tiny linear motion, squaring speed can erase a reachable contact.
  if(aOut===0 && vOut>0 && vOut*vOut===0)return [d/vOut,vOut];
  const [discriminant]=computed(vOut*vOut+2*aOut*d);
  // Include subtraction roundoff near the boundary: a decimal tangency
  // is a turning point, not an elastic impact with a tiny normal speed.
  const e=8*Number.EPSILON, ae=(e*Math.abs(aOut))*2;
  const [discEps]=computed((e*Math.abs(vOut))*Math.abs(vOut)+ae*d+ae*Math.abs(wall)+ae*Math.abs(p));
  if(discriminant<=0 || (aOut<0 && discriminant<=discEps))return [Infinity,0];
  const speed=Math.sqrt(discriminant), den=vOut+speed;
  // den can round to zero for small positive aOut and negative vOut;
  // solve through the non-cancelling numerator in that direction instead.
  if(aOut>0 && vOut<0)return [(speed-vOut)/aOut,speed];
  return den>0?[(d/den)*2,speed]:[Infinity,0];
}
function solveAxis(p,v,a,t,walls,LO,HI){
  if(!walls) return computed(p+(v+a*t/2)*t,v+a*t,0);
  const span=HI-LO;
  let hits=0,events=0;
  while(true){
    if(events++>=MAX_EXPLICIT_EVENTS)throw new RangeError("Explicit elastic event limit exceeded; try a shorter time range");
    const atLo=p===LO, atHi=p===HI;
    const dir=atLo?-1:atHi?1:0;
    if(dir && dir*a>0){
      if(v===0)return [p,0,hits];
      // Inward motion that turns before the far wall repeats exactly.
      if(dir*v<0 && v*v<=2*Math.abs(a)*span){
        const period=2*Math.abs(v)/Math.abs(a);
        if(period>0 && t>=period){
          const n=Math.floor(t/period);
          if(!Number.isSafeInteger(n) || !Number.isSafeInteger(hits+n))throw new RangeError('Impact count exceeds exact representation');
          hits+=n;
          t=Math.max(0,t-n*period);
        }
      }
    }
    const [loT,loS]=contact(p,v,a,LO,-1);
    const [hiT,hiS]=contact(p,v,a,HI,1);
    const left=loT<hiT, next=left?loT:hiT;
    const eps=Number.EPSILON*8*Math.max(Math.abs(t), Number.MIN_VALUE);
    // An infinite comparison horizon cannot establish pre-end contact.
    if(Number.isFinite(next) && next>t && !Number.isFinite(t+eps)){
      throw new RangeError("Wall contact could not be resolved at this numerical scale");
    }
    const wall=left?LO:HI, normal=left?-1:1;
    const after=p+(v+a*t/2)*t, endSpeed=v+a*t;
    const epsScale=8*Number.EPSILON;
    const spaceEps=epsScale*Math.abs(p)+epsScale*Math.abs(wall)+(epsScale*Math.abs(v))*t+(epsScale*Math.abs(a*t/2))*t;
    const endpointContact=t>0 && Number.isFinite(spaceEps) && Number.isFinite(after) && Number.isFinite(endSpeed) && endSpeed*normal>0 && Math.abs(after-wall)<=spaceEps;
    if(!Number.isFinite(next) || (next>t+eps && !endpointContact)){
      computed(after,endSpeed);
      if(!Number.isFinite(spaceEps) || after<LO-spaceEps || after>HI+spaceEps)throw new RangeError("Wall contact could not be resolved at this numerical scale");
      return [Math.min(HI,Math.max(LO,after)),endSpeed,hits];
    }
    p=left?LO:HI;
    v=left?loS:-hiS;
    t=Math.max(0,t-next);
    hits++;
    if(t===0)return [p,v,hits];
  }
}
function solveSchedule(p,v,a,f,t,walls,lo,hi,start,end){
  if(f===0 || end===start || t<=start)return solveAxis(p,v,a,t,walls,lo,hi);
  let state=[p,v,0], hits=0;
  function advance(acc,dt){
    if(dt<=0)return;
    state=solveAxis(state[0],state[1],acc,dt,walls,lo,hi);
    hits+=state[2];
    if(!Number.isSafeInteger(hits))throw new RangeError('Impact count exceeds exact representation');
  }
  advance(a,start);
  advance(a+f,Math.min(t,end)-start);
  advance(a,t-end);
  return [state[0],state[1],hits];
}

export function simulate(config,t){
  if(!config || typeof config!=='object') throw new TypeError('config must be an object');
  const {x,y,vx,vy,ax,ay,walls,width=64,height=64,radius=1,mass=1,fx=0,fy=0,
    forceStart=0,forceEnd=0}=config;
  if(![x,y,vx,vy,ax,ay,t,width,height,radius,mass,fx,fy,forceStart,forceEnd].every(Number.isFinite) ||
     typeof walls!=='boolean') throw new TypeError('Expected finite numbers and boolean walls');
  const ux=width-radius, uy=height-radius;
  if(t<0 || mass<=0 || radius<=0 || ux<=radius || uy<=radius || forceStart<0 || forceEnd<forceStart){
    throw new RangeError('Expected nonnegative time, ordered force interval, and positive mass and radius with a room larger than the ball diameter');
  }
  if(walls && (x<radius || x>ux || y<radius || y>uy)){
    throw new RangeError('Wall-enabled starting center must lie within [radius,width-radius] × [radius,height-radius]');
  }
  const forcing=forceEnd>forceStart && t>forceStart;
  const [forceAx,forceAy]=forcing?computed(fx/mass,fy/mass):[0,0];
  if(forcing)computed(ax+forceAx,ay+forceAy);
  const sx=solveSchedule(x,vx,ax,forceAx,t,walls,radius,ux,forceStart,forceEnd);
  const sy=solveSchedule(y,vy,ay,forceAy,t,walls,radius,uy,forceStart,forceEnd);
  const hits=sx[2]+sy[2];
  if(!Number.isSafeInteger(hits))throw new RangeError('Impact count exceeds exact representation');
  computed(sx[0],sy[0],sx[1],sy[1]);
  return {x:sx[0],y:sy[0],vx:sx[1],vy:sy[1],hits};
}
