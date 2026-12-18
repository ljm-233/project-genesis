import {test} from 'node:test';
import assert from 'node:assert/strict';
import {unpack,pack,checkScenario,decodeExperiment,decodeExperimentText,csvTimes} from './scenario.mjs';

const original=unpack('32,32,-3,0,0,0,5,0');
test('old URL restores a 64m field, no timed force and the old trajectory inputs',()=>{
 assert.equal(original.width,64);assert.equal(original.radius,1);assert.equal(original.fx,0);assert.equal(original.vx,-3);
});
test('decimal and scientific notation round trip with no rounding, including out-of-frame starts',()=>{
 const custom={...original,width:401.25,height:201,radius:.123456789,x:-123.456789,vy:95.6165379,mass:.11111,fx:70.125,duration:120,forceStart:1e-6,forceEnd:301};
 assert.deepEqual(unpack(pack(custom)),custom);
});
test('invalid imports are atomic and report malformed data',()=>{
 for(const raw of ['','32,32,-3,0,0,0,5,1e0','1e-999,32,-3,0,0,0,5,0','1e999,32,-3,0,0,0,5,0'])assert.throws(()=>unpack(raw));
 assert.throws(()=>checkScenario({...original,width:2}),/clearance/);
 assert.throws(()=>checkScenario({...original,x:-1,walls:true}),/launch/);
 assert.throws(()=>checkScenario({...original,forceStart:1,forceEnd:0}),/force-order/);
 assert.throws(()=>checkScenario({...original,mass:0}),/mass/);
});
test('JSON v1 and v2 preserve sharing and comparisons',()=>{
 const view={t_s:.334,rate:2,showVelocity:false};
 assert.deepEqual(decodeExperiment({schema:'genesis-sandbox/v1',A:{x:32,y:32,vx:-3,vy:0,ax:0,ay:0,duration:5,walls:false},B:null,view}),{A:original,B:null,view});
 assert.deepEqual(decodeExperiment({schema:'genesis-sandbox/v2',A:original,B:{...original,vx:25},view}),{A:original,B:{...original,vx:25},view});
});
test('sampling at ordinary and customized durations preserves exact endpoints and bounds CSV size',()=>{
 for(const duration of [.1,.25,.75,5,5.125,2500,2510,1e308]){
   const {times}=csvTimes(duration);
   assert.equal(times[0],0);assert.equal(times.at(-1),duration);
   assert.ok(times.every((t,i)=>i===0||t>times[i-1]));
   assert.ok(times.length<=10001);
 }
 assert.deepEqual(csvTimes(.75).times,[0,.25,.5,.75]);
});

test('file import rejects nonzero decimal underflow without interpreting strings as numbers',()=>{
 const data={schema:'genesis-sandbox/v2',A:original,B:{...original,vx:111},view:{t_s:.334,rate:2,showVelocity:false},note:'escaped "\u005c value -1e-999'};
 const json=JSON.stringify(data);
 assert.deepEqual(decodeExperimentText(json),decodeExperiment(data));
 for(const number of ['-1e-999','1.2E-999','0.00001e-999']){
  assert.throws(()=>decodeExperimentText(json.replace('"vx":111','"vx":'+number)),/underflow/);
 }
 for(const [number,value] of [['-0',-0],['0e-999',0],['5e-324',5e-324]]){
  assert.equal(decodeExperimentText(json.replace('"vx":111','"vx":'+number)).B.vx,value);
 }
 assert.throws(()=>decodeExperimentText(json.replace('"vx":111','"vx":1e999')),/vx/);
});
