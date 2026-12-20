import {test} from 'node:test';
import assert from 'node:assert/strict';
import {unpack,pack,checkScenario,decodeExperiment,decodeExperimentText,csvTimes,DRAG_THRESHOLD_PX,MAX_DRAG_SPEED,PLOT_BOUNDS,dragMoved,svgToWorld,clampArenaPoint,roundDrag,velocityFromDrag,clampVelocityToPlot,arrowKeyDelta,pickPlotHandle,sceneSettingsDiff,motionDiff,formatNumber,formatDelta} from './scenario.mjs';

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

test('click vs drag threshold and non-finite pointer guards',()=>{
 assert.equal(DRAG_THRESHOLD_PX,4);
 assert.equal(dragMoved(3,0),false);
 assert.equal(dragMoved(0,-3.99),false);
 assert.equal(dragMoved(4,0),true);
 assert.equal(dragMoved(3,3,4),true);
 assert.equal(dragMoved(0,10,10),true);
 assert.throws(()=>dragMoved(NaN,0));
 assert.throws(()=>dragMoved(Infinity,0));
 assert.throws(()=>dragMoved(1,1,0));
});

test('plot-to-world mapping and arena clamping reject non-finite input',()=>{
 assert.deepEqual(svgToWorld(0,64,64),{x:0,y:0});
 assert.deepEqual(svgToWorld(64,0,64),{x:64,y:64});
 assert.deepEqual(svgToWorld(32,32,128),{x:64,y:64});
 assert.deepEqual(clampArenaPoint(-5,80,{width:64,height:64}),{x:0,y:64});
 assert.deepEqual(clampArenaPoint(30.5,20.25,{width:64,height:64}),{x:30.5,y:20.25});
 assert.throws(()=>svgToWorld(NaN,0,64));
 assert.throws(()=>svgToWorld(0,0,0));
 assert.throws(()=>clampArenaPoint(Infinity,0,{width:64,height:64}));
 assert.throws(()=>clampArenaPoint(1,1,null));
});

test('drag rounding keeps values clean and leaves huge values intact',()=>{
 assert.equal(roundDrag(1.2345),1.23);
 assert.equal(roundDrag(1.235),1.24);
 assert.equal(roundDrag(-0.004),0);
 assert.ok(Object.is(roundDrag(-0.004),0));
 assert.equal(roundDrag(1e15+0.123),1e15+0.123);
 assert.throws(()=>roundDrag(NaN));
});

test('velocity drag uses world deltas, clamps magnitude and non-finite input',()=>{
 assert.deepEqual(velocityFromDrag({vx:-3,vy:0},2,1),{vx:-1,vy:1});
 assert.deepEqual(velocityFromDrag({vx:999,vy:-999},5,-5),{vx:1000,vy:-1000});
 assert.deepEqual(velocityFromDrag({vx:0,vy:0},0,0),{vx:0,vy:0});
 assert.throws(()=>velocityFromDrag({vx:NaN,vy:0},1,0));
 assert.throws(()=>velocityFromDrag({vx:0,vy:0},Infinity,0));
});

test('velocity handle stays inside the plot bounds without changing direction sign',()=>{
 const ball={x:32,y:32};
 assert.deepEqual(clampVelocityToPlot(100,100,ball),{vx:PLOT_BOUNDS.maxX-32,vy:32-PLOT_BOUNDS.minY});
 assert.deepEqual(clampVelocityToPlot(-100,-100,ball),{vx:PLOT_BOUNDS.minX-32,vy:32-PLOT_BOUNDS.maxY});
 assert.deepEqual(clampVelocityToPlot(2,-3,ball),{vx:2,vy:-3});
 const edge=clampVelocityToPlot(1000,1000,{x:0,y:64});
 assert.ok(0+edge.vx<=PLOT_BOUNDS.maxX);
 assert.ok(64-edge.vy>=PLOT_BOUNDS.minY);
 assert.deepEqual(clampVelocityToPlot(1000,1000,{x:0,y:64},PLOT_BOUNDS,50),{vx:50,vy:50});
 assert.deepEqual(clampVelocityToPlot(1000,1000,{x:48,y:22},PLOT_BOUNDS,1000,1.5),{vx:(PLOT_BOUNDS.maxX-48)/1.5,vy:(22-PLOT_BOUNDS.minY)/1.5});
 assert.deepEqual(clampVelocityToPlot(2,-3,ball,PLOT_BOUNDS,MAX_DRAG_SPEED,1.5),{vx:2,vy:-3});
 assert.throws(()=>clampVelocityToPlot(1,1,ball,PLOT_BOUNDS,1000,0));
 assert.throws(()=>clampVelocityToPlot(1,1,ball,PLOT_BOUNDS,1000,NaN));
 assert.throws(()=>clampVelocityToPlot(NaN,0,ball));
 assert.throws(()=>clampVelocityToPlot(0,0,{x:0,y:NaN}));
});

test('arrow-key deltas follow screen/world axes and shift acceleration',()=>{
 assert.deepEqual(arrowKeyDelta('ArrowLeft'),{dx:-1,dy:0});
 assert.deepEqual(arrowKeyDelta('ArrowRight'),{dx:1,dy:0});
 assert.deepEqual(arrowKeyDelta('ArrowUp'),{dx:0,dy:1});
 assert.deepEqual(arrowKeyDelta('ArrowDown'),{dx:0,dy:-1});
 assert.deepEqual(arrowKeyDelta('ArrowUp',{shift:true}),{dx:0,dy:5});
 assert.deepEqual(arrowKeyDelta('ArrowLeft',{step:2}),{dx:-2,dy:0});
 assert.equal(arrowKeyDelta('Enter'),null);
 assert.throws(()=>arrowKeyDelta('ArrowUp',{step:0}));
});

test('handle picking prefers nearest active target and lets ball win ties',()=>{
 const handles={ball:{active:true,x:0,y:0,r:3},velocity:{active:true,x:3,y:0,r:3}};
 assert.equal(pickPlotHandle({x:0,y:0},handles),'ball');
 assert.equal(pickPlotHandle({x:1,y:0},handles),'ball');
 assert.equal(pickPlotHandle({x:1.5,y:0},handles),'ball');
 assert.equal(pickPlotHandle({x:2,y:0},handles),'velocity');
 assert.equal(pickPlotHandle({x:2.5,y:0},handles),'velocity');
 assert.equal(pickPlotHandle({x:3,y:0},handles),'velocity');
 assert.equal(pickPlotHandle({x:10,y:0},handles),null);
 assert.equal(pickPlotHandle({x:4,y:0},{ball:handles.ball,velocity:{...handles.velocity,active:false}}),null);
 assert.equal(pickPlotHandle({x:2,y:0},{ball:handles.ball,velocity:{...handles.velocity,active:false}}),'ball');
 assert.equal(pickPlotHandle({x:NaN,y:0},handles),null);
 const tie={ball:{active:true,x:0,y:0,r:2},velocity:{active:true,x:0,y:0,r:2}};
 assert.equal(pickPlotHandle({x:0,y:0},tie),'ball');
 const overlap={ball:{active:true,x:0,y:0,r:3,priority:.15},velocity:{active:true,x:3,y:0,r:3}};
 assert.equal(pickPlotHandle({x:1.6,y:0},overlap),'ball');
 assert.equal(pickPlotHandle({x:2,y:0},overlap),'velocity');
 assert.equal(pickPlotHandle({x:3,y:0},overlap),'velocity');
});

test('A/B comparison diffs, settings diffs and delta formatting',()=>{
 const a={...original,x:32,vx:-3,hits:1};
 const b={...original,x:30,vx:0,hits:4};
 assert.equal(sceneSettingsDiff(a,null),null);
 assert.deepEqual(sceneSettingsDiff(original,{...original}),[]);
 assert.deepEqual(sceneSettingsDiff({...original,vx:-1,walls:true,radius:2},{...original}),['vx','walls','radius']);
 assert.deepEqual(sceneSettingsDiff({...original,x:-0},{...original,x:0}),[]);
 assert.equal(motionDiff(a,null),null);
 const d=motionDiff({x:32,y:34,vx:-3,vy:1,hits:1},{x:30,y:34,vx:0,vy:0,hits:4});
 assert.deepEqual({dx:d.dx,dy:d.dy,dvx:d.dvx,dvy:d.dvy,dHits:d.dHits,separation:d.separation,same:d.same},{dx:2,dy:0,dvx:-3,dvy:1,dHits:-3,separation:2,same:false});
 assert.equal(motionDiff(a,{...a}).same,true);
 assert.equal(formatDelta(0),'0');
 assert.equal(formatDelta(-0),'0');
 assert.equal(formatDelta(2.5),'+2.5');
 assert.equal(formatDelta(-3),'−3');
 assert.equal(formatDelta(1e-4),'+1.000e-4');
 assert.equal(formatDelta(NaN),'—');
 assert.equal(formatNumber(32),'32');
 assert.equal(formatNumber(1/3),'0.3333333');
 assert.equal(formatNumber(1e6),'1.000e+6');
 assert.equal(formatNumber(Infinity),'—');
});

test('drag candidates validate against wall rules and round-trip through share/JSON',()=>{
 const withWalls={...original,walls:true,x:32,y:32};
 assert.throws(()=>checkScenario({...withWalls,x:0.5}),/launch/);
 const dragged={...withWalls,x:12.34,y:45.67,vx:-1.25,vy:2.5};
 assert.deepEqual(unpack(pack(dragged)),dragged);
 const view={t_s:0,rate:1,showVelocity:true};
 const decoded=decodeExperiment({schema:'genesis-sandbox/v2',A:dragged,B:withWalls,view});
 assert.deepEqual(sceneSettingsDiff(decoded.A,decoded.B),['x','y','vx','vy']);
 assert.deepEqual(decodeExperimentText(JSON.stringify({schema:'genesis-sandbox/v2',A:dragged,B:withWalls,view})),decoded);
});
