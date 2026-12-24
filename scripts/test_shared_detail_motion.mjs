/* SPDX-License-Identifier: AGPL-3.0-only */
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const read=path=>readFileSync(new URL('../'+path,import.meta.url),'utf8');
const flow=read('site-flow.js');
const lab=read('demo/sandbox/sandbox.mjs');
function part(text,from,to){
 const start=text.indexOf(from), end=text.indexOf(to,start);
 assert.ok(start>=0 && end>start);
 return text.slice(start,end);
}

test('shared detail scroll margins retain width bands, values and original selector specificity',()=>{
 const css=read('site-flow.css');
 const block=part(css,'/* Compensate for the reveal transform','/* Keep deep links visible');
 const scope=':has(.pg-header:where([data-route="about"],[data-route="research"]))';
 assert.equal(block.split(scope).length-1,10);
 assert.equal(block.split('scroll-margin-top:').length-1,10);
 for(const token of ['(max-width: 45rem)','(min-width: 347px) and (max-width: 416px)','(min-width: 52.25rem) and (max-width: 55.3125rem)','6.02rem + 2px + 1.1rem','8.97rem + 2px + 1.1rem','3.7rem + 1px + 1.25rem','5.7rem + 1px + 1.25rem'])assert.ok(block.includes(token),token);
 for(const page of ['about/about.css','research/research.css']){
  const css=read(page);
  assert.ok(!css.includes('/* Compensate for the reveal transform'));
  for(const token of ['@media (forced-colors: active)','@media print','@media (prefers-contrast: more)'])assert.ok(css.includes(token));
 }
});
test('the four affected pages use the same cache revision, including offline CSS fallback',()=>{
 for(const page of ['about/index.html','research/index.html','research/v7-2-1/index.html','research/v7-2-2/index.html']){
  const html=read(page);
  assert.match(html,/site-flow\.css\?v=nano1/);
  assert.match(html,/(?:about|research)\.css\?v=nano1/);
  assert.match(html,/data-route="(?:about|research)"/);
 }
 const html=read('demo/sandbox/index.html');
 assert.match(html,/site-flow\.js\?v=nano1/);
 assert.match(html,/sandbox\.mjs\?v=nano1/);
 assert.match(html,/<noscript>/);
});
test('motion helper and lab use identical root/body/system precedence with and without shared API',()=>{
 const flowBody=part(flow,' const prefersReduce =',' const hashId =');
 const labBody=part(lab,'const systemReduce=','const all=');
 const settings=[undefined,'','full','reduce','system','invalid'];
 for(const rootValue of settings)for(const bodyValue of settings)for(const hasBody of [false,true]){
  const root={dataset:{motion:rootValue}},body=hasBody?{dataset:{motion:bodyValue}}:null;
  const document={documentElement:root,body};
  const system={matches:false},flowSystem={matches:true},api={};
  vm.runInNewContext(flowBody,{root,document,motion:flowSystem,api});
  const sharedApi=vm.runInNewContext(labBody+';prefersReduce',{document,matchMedia:()=>system,__genesisSiteFlow:api});
  const fallback=vm.runInNewContext(labBody+';prefersReduce',{document,matchMedia:()=>system});
  for(const matches of [false,true,false]){
   system.matches=matches;
   const setting=rootValue||(hasBody?bodyValue:undefined);
   const expected=setting==='full'?false:setting==='reduce'?true:matches;
   assert.equal(api.prefersReduce(matches),expected);
   assert.equal(sharedApi(),expected);
   assert.equal(fallback(),expected);
  }
 }
});
test('motion decisions follow changed settings rather than a captured initial value',()=>{
 const root={dataset:{}},document={documentElement:root,body:{dataset:{}}},system={matches:true},api={};
 vm.runInNewContext(part(flow,' const prefersReduce =',' const hashId ='),{root,document,motion:system,api});
 assert.equal(api.prefersReduce(),true);
 document.body.dataset.motion='full';assert.equal(api.prefersReduce(),false);
 root.dataset.motion='reduce';assert.equal(api.prefersReduce(),true);
 delete root.dataset.motion;delete document.body.dataset.motion;
 system.matches=false;assert.equal(api.prefersReduce(),false);
});
