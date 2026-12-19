/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {simulate} from './physics.mjs';
const defaults={x:32,y:32,vx:0,vy:0,ax:0,ay:0,walls:true};
const run=(c,t)=>simulate({...defaults,...c},t);
const close=(a,b,e=1e-10)=>assert.ok(Math.abs(a-b)<e,`${a} != ${b}`);
test('stationary and uniform motion',()=>{
  assert.deepEqual(run({},12),{x:32,y:32,vx:0,vy:0,hits:0});
  assert.deepEqual(run({vx:-3,vy:2},1),{x:29,y:34,vx:-3,vy:2,hits:0});
});
test('constant acceleration, no walls can exit screen',()=>{
  const c={x:30,y:30,ax:2,ay:-4,vx:1,vy:3};
  assert.deepEqual(run(c,2),{x:36,y:28,vx:5,vy:-5,hits:0});
  assert.equal(run({...c,walls:false},12).y,-222);
});
test('exact impact reports post-impact velocity, corner ties count both axes',()=>{
  const c={vx:15.5,vy:-15.5};
  assert.deepEqual(run(c,2),{x:63,y:1,vx:-15.5,vy:15.5,hits:2});
  assert.deepEqual(run(c,3),{x:47.5,y:16.5,vx:-15.5,vy:15.5,hits:2});
  assert.equal(run(c,1.99999).hits,0);
});
test('exact t=0 outward reflection, inward departure, normal pinning',()=>{
  assert.deepEqual(run({x:1,y:63,vx:-3,vy:4},0),{x:1,y:63,vx:3,vy:-4,hits:2});
  assert.deepEqual(run({x:1,y:63,vx:3,vy:-4},1),{x:4,y:59,vx:3,vy:-4,hits:0});
  assert.deepEqual(run({x:1,ax:-9,ay:2},2),{x:1,y:36,vx:0,vy:4,hits:0});
  assert.deepEqual(run({x:1,ax:2},2),{x:5,y:32,vx:4,vy:0,hits:0});
});
test('parabolic impact is not linear; tangency is not impact',()=>{
  const c={x:62,ax:2};
  assert.deepEqual(run(c,1),{x:63,y:32,vx:-2,vy:0,hits:1});
  assert.deepEqual(run(c,2),{x:62,y:32,vx:0,vy:0,hits:1});
  assert.deepEqual(run(c,3),{x:63,y:32,vx:-2,vy:0,hits:2});
  const tangent=run({x:62,ax:-2,vx:2},1);
  assert.deepEqual(tangent,{x:63,y:32,vx:0,vy:0,hits:0});
});
test('same-wall repeated bounce supports short periods exactly',()=>{
  const s=run({x:63,vx:-1,ax:8},12);
  assert.deepEqual(s,{x:63,y:32,vx:-1,vy:0,hits:48});
  const inner=run({x:63,vx:-.0001,ax:8},10.125003);
  assert.equal(inner.hits,405000);
  assert.ok(inner.vx<0);
});
test('deterministic range, piecewise restart consistency, conservation',()=>{
  for(let i=1;i<=60;i++){
    const c={x:1+(91*i%63),y:1+(17*i%63),vx:(i*91%33)-16,vy:(i*29%33)-16,ax:(i*7%33)-16,ay:(i*19%33)-16};
    for(const t of [0,.01,.3,1,3,11.9]){
      const s=run(c,t);
      for(const p of [s.x,s.y])assert.ok(p>=1&&p<=63);
      const h=run(c,t/2), actual=run({...c,x:h.x,y:h.y,vx:h.vx,vy:h.vy},t/2);
      for(const key of ['x','y','vx','vy'])close(actual[key],s[key],1e-8);
      close(.5*s.vx*s.vx-c.ax*s.x, .5*c.vx*c.vx-c.ax*c.x,1e-8);
      close(.5*s.vy*s.vy-c.ay*s.y, .5*c.vy*c.vy-c.ay*c.y,1e-8);
    }
  }
});
test('invalid input is rejected',()=>{
  for(const c of [{x:0},{vx:NaN},{walls:'yes'}]) assert.throws(()=>run(c,12));
  assert.throws(()=>run({},-1));
});


test('decimal endpoint reflects, decimal turning-point touch does not', () => {
  const straight={x:61.16,y:32,vx:4.6,vy:0,ax:0,ay:0,walls:true};
  assert.equal(simulate(straight,.39).hits,0);
  const actual=simulate(straight,.4);
  assert.deepEqual([actual.x,actual.vx,actual.hits],[63,-4.6,1]);
  assert.equal(simulate(straight,.41).hits,1);
  const turns={...straight,x:62.99,vx:.02,ax:-.02};
  assert.equal(simulate(turns,1).hits,0);
  assert.equal(simulate(turns,1.1).hits,0);
  assert.ok(Math.abs(simulate(turns,1.1).x-62.9999)<1e-10);
});

test('share time round trips through the URL without losing an impact', () => {
  const a={x:62,y:32,vx:3,vy:0,ax:0,ay:0,walls:true};
  const t=.334, stored=Number(new URLSearchParams({t:String(t)}).get('t'));
  assert.equal(stored,t);
  assert.deepEqual([simulate(a,stored).vx,simulate(a,stored).hits],[-3,1]);
  assert.equal(simulate(a,Math.round(t*100)/100).hits,0);
});

test('custom rectangle and radius use correct center limits, including exact corners',()=>{
  const c={width:18,height:12,radius:2,x:8,y:6,vx:4,vy:-2};
  assert.deepEqual(run(c,2),{x:16,y:2,vx:-4,vy:2,hits:2});
  assert.deepEqual(run(c,3),{x:12,y:4,vx:-4,vy:2,hits:2});
  assert.deepEqual(run({...c,walls:false},3),{x:20,y:0,vx:4,vy:-2,hits:0});
});
test('baseline acceleration plus finite force over mass has three analytic pieces',()=>{
  const c={x:5,y:10,vx:1,vy:0,ax:1,ay:0,walls:false,mass:2,fx:4,fy:-2,forceStart:1,forceEnd:3};
  assert.deepEqual(run(c,.5),{x:5.625,y:10,vx:1.5,vy:0,hits:0});
  assert.deepEqual(run(c,1),{x:6.5,y:10,vx:2,vy:0,hits:0});
  assert.deepEqual(run(c,2),{x:10,y:9.5,vx:5,vy:-1,hits:0});
  assert.deepEqual(run(c,3),{x:16.5,y:8,vx:8,vy:-2,hits:0});
  assert.deepEqual(run(c,4),{x:25,y:6,vx:9,vy:-2,hits:0});
});
test('force boundary at impact reflects once; outward force support can then release',()=>{
  const impact={width:17,height:12,radius:1,x:14,y:6,vx:2,forceStart:1,forceEnd:2,fx:4};
  assert.deepEqual(run(impact,1),{x:16,y:6,vx:-2,vy:0,hits:1});
  assert.deepEqual(run(impact,1.5),{x:15.5,y:6,vx:0,vy:0,hits:1});
  assert.deepEqual(run(impact,2),{x:16,y:6,vx:-2,vy:0,hits:2});
  assert.deepEqual(run(impact,3),{x:14,y:6,vx:-2,vy:0,hits:2});
  const support={width:17,height:12,radius:1,x:16,y:6,ax:1,forceStart:1,forceEnd:2,fx:-3};
  assert.deepEqual(run(support,1),{x:16,y:6,vx:0,vy:0,hits:0});
  assert.deepEqual(run(support,2),{x:15,y:6,vx:-2,vy:0,hits:0});
});
test('zero-duration and out-of-window force cause no impulse',()=>{
  const c={x:60,y:50,vx:10,vy:-4,ax:3,ay:4};
  assert.deepEqual(run(c,3),run({...c,width:64,height:64,radius:1,mass:1,fx:7,fy:16,forceStart:1,forceEnd:1},3));
  assert.deepEqual(run(c,3),run({...c,fx:2,forceStart:18,forceEnd:20},3));
});
test('uncapped inputs work; invalid/extreme configurations explicitly fail',()=>{
  assert.deepEqual(run({height:1000,width:4000,vx:17,ax:23,walls:false},120),{x:167672,y:32,vx:2777,vy:0,hits:0});
  assert.throws(()=>run({walls:false,vx:Number.MAX_VALUE},10),/numerical range/);
  assert.throws(()=>run({vx:1e6},10),/elastic event limit/);
  for(const c of [{width:1.5},{height:2},{radius:0},{radius:100},{width:64,height:20,radius:2,y:19},{mass:0},{mass:-1},{fx:Infinity},{forceStart:2,forceEnd:1}])assert.throws(()=>run(c,2));
});

test('extreme but finite trajectories do not accept an infinite collision tolerance',()=>{
 const common={width:1.6e308,height:64,radius:1,x:8e307,y:32,vx:1e100,vy:0,ax:-1e-108,ay:0,walls:true};
 const noHit=simulate(common,2e208);
 assert.equal(noHit.hits,0);
 assert.ok(Math.abs(noHit.x/8e307-1)<1e-12);
 const hit=simulate({...common,width:1.2e308},1.5e208);
 assert.equal(hit.hits,1);
 assert.ok(Math.abs(hit.x/3.27786404500042e307-1)<1e-12);
 assert.ok(Math.abs(hit.vx/(-1.394427191e100)-1)<1e-9);
});


test('tiny linear wall impacts survive speed-squared underflow',()=>{
  const vx=2**-600,t=2**600,c={width:3,x:1,vx};
  assert.deepEqual(run(c,t/2),{x:1.5,y:32,vx,vy:0,hits:0});
  assert.deepEqual(run(c,t),{x:2,y:32,vx:-vx,vy:0,hits:1});
  assert.deepEqual(run(c,1.5*t),{x:1.5,y:32,vx:-vx,vy:0,hits:1});
  assert.deepEqual(run({...c,x:2,vx:-vx},t),{x:1,y:32,vx,vy:0,hits:1});
});

test('overflowing wall-contact slack does not claim a future rebound',()=>{
  const width=Number.MAX_VALUE,before=width*(1-4*Number.EPSILON),c={width,x:1,vx:1};
  assert.throws(()=>run(c,before),/Wall contact could not be resolved at this numerical scale/);
  assert.deepEqual(run(c,width),{x:width,y:32,vx:-1,vy:0,hits:1});
  assert.deepEqual(run({...c,walls:false},before),{x:before,y:32,vx:1,vy:0,hits:0});
});
