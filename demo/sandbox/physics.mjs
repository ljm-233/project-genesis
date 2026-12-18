/* SPDX-License-Identifier: AGPL-3.0-only */
/**
 * Ideal radius-one disk in a 64 x 64 m box. Inputs in m, s, m/s, m/s².
 * Fixed independent axis accelerations, perfectly elastic axis-aligned
 * walls, no drag or friction. Outward acceleration against a resting wall
 * is balanced by the normal reaction. The model is not a learned predictor.
 * hits counts wall impacts with nonzero normal velocity (corner: two).
 */
const LO=1, HI=63;
const span=HI-LO;
const cap = x => Math.min(HI, Math.max(LO,x));

// Return the positive root for motion approaching wall in outward direction.
// The equivalent form 2*d/(vOut + speed) avoids cancellation near the wall.
function contact(p,v,a,wall,direction) {
  const d=(wall-p)*direction, vOut=v*direction, aOut=a*direction;
  if(d===0){
    if(vOut>0)return [0,vOut];
    if(vOut<0 && aOut>0)return [-2*vOut/aOut,-vOut];
    return [Infinity,0];
  }
  const discriminant=vOut*vOut+2*aOut*d;
  // Include subtraction roundoff near the boundary: a decimal tangency
  // is a turning point, not an elastic impact with a tiny normal speed.
  const discEps=8*Number.EPSILON*(vOut*vOut+Math.abs(2*aOut*d)+2*Math.abs(aOut)*(Math.abs(wall)+Math.abs(p)));
  if(discriminant<=0 || (aOut<0 && discriminant<=discEps))return [Infinity,0];
  const speed=Math.sqrt(discriminant), den=vOut+speed;
  // den can round to zero for small positive aOut and negative vOut;
  // solve through the non-cancelling numerator in that direction instead.
  if(aOut>0 && vOut<0)return [(speed-vOut)/aOut,speed];
  return den>0?[2*d/den,speed]:[Infinity,0];
}
function solveAxis(p,v,a,t,walls){
  if(!walls) return [p+(v+a*t/2)*t,v+a*t,0];
  let hits=0;
  while(true){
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
    const wall=left?LO:HI, normal=left?-1:1;
    const after=p+(v+a*t/2)*t, endSpeed=v+a*t;
    const spaceEps=8*Number.EPSILON*(Math.abs(p)+Math.abs(wall)+Math.abs(v*t)+Math.abs(a*t*t/2));
    const endpointContact=t>0 && endSpeed*normal>0 && Math.abs(after-wall)<=spaceEps;
    if(!Number.isFinite(next) || (next>t+eps && !endpointContact))return [cap(after),endSpeed,hits];
    p=left?LO:HI;
    v=left?loS:-hiS;
    t=Math.max(0,t-next);
    hits++;
    if(t===0)return [p,v,hits];
  }
}
export function simulate(config,t){
  if(!config || typeof config!=='object') throw new TypeError('config must be an object');
  const {x,y,vx,vy,ax,ay,walls}=config;
  if(![x,y,vx,vy,ax,ay,t].every(Number.isFinite) || typeof walls!=='boolean') throw new TypeError('Expected finite numbers and boolean walls');
  if(t<0 || t>12 || (walls && (x<LO || x>HI || y<LO || y>HI)))throw new RangeError('Expected t in [0,12] and wall-enabled starting center in [1,63]²');
  const sx=solveAxis(x,vx,ax,t,walls), sy=solveAxis(y,vy,ay,t,walls);
  return {x:sx[0],y:sy[0],vx:sx[1],vy:sy[1],hits:sx[2]+sy[2]};
}
