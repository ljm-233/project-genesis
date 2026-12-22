/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html=fs.readFileSync(process.env.READER_HTML || new URL('../docs/reader.html',import.meta.url),'utf8');
const code=html.match(/ const updateLocale=\(\)=>\{[\s\S]*?\n \};/);
assert.ok(code,'reader locale logic must be available');
const root='https://example.test/project-genesis/docs/reader.html';
const state={retained:'entry'};
function start(suffix){
  const entries=[{url:new URL(root+suffix),state}];
  let position=0,replacements=0;
  const loc=()=>entries[position].url;
  const browser={
    get href(){return loc().href;},get hash(){return loc().hash;},
  };
  const document={documentElement:{dataset:{}},querySelectorAll:()=>[]};
  const brand={href:'',setAttribute(_,value){this.href=value;}};
  const readerFilter={value:'',placeholder:''},pageTocTitle={textContent:''};
  const history={get state(){return entries[position].state;},
    replaceState(saved,_,url){assert.equal(saved,entries[position].state); entries[position]={url:new URL(url,loc()),state:saved};replacements++;}};
  const update=vm.runInNewContext('let en;'+code[0]+';updateLocale',{URL,location:browser,history,document,brand,brandHome:'../',readerFilter,pageTocTitle,runSearch(){throw Error('unexpected query');}});
  function verify(lang,query,hash){
    assert.equal(document.documentElement.lang,lang);
    assert.equal(document.documentElement.dataset.readerLocale,lang==='en'?'en':'zh');
    assert.equal(loc().search,query);
    assert.equal(loc().hash,hash);
    assert.equal(brand.href,lang==='en'?'../#main-en':'../');
    assert.equal(pageTocTitle.textContent,lang==='en'?'On this page':'本页目录');
  }
  update();
  return {verify,update,get replacements(){return replacements;},get historyLength(){return entries.length;},
    go(href){entries.splice(position+1);entries.push({url:new URL(href,loc()),state:{retained:href}});position++;update();},
    back(){assert.ok(position>0);position--;update();},forward(){assert.ok(position+1<entries.length);position++;update();}};
}
for(const hash of ['#start-en','#vision-en','#experiments-en','#start-en--verify-newly-saved-weights']){
  test('bare English source canonicalizes only the current entry: '+hash,()=>{
    const a=start(hash);a.verify('en','?lang=en',hash);
    a.update();a.update();assert.equal(a.replacements,1);assert.equal(a.historyLength,1);
    a.go('#contents');a.verify('en','?lang=en','#contents');
    a.go('#two-frame-motion');a.verify('en','?lang=en','#two-frame-motion');
    a.back();a.verify('en','?lang=en','#contents');a.back();a.verify('en','?lang=en',hash);
  });
}
test('Chinese index to English source and back/forward preserves each entry',()=>{
  const a=start('#contents');a.verify('zh-CN','','#contents');
  a.go('#start-en');a.verify('en','?lang=en','#start-en');
  a.go('#start-en--verify-newly-saved-weights');a.verify('en','?lang=en','#start-en--verify-newly-saved-weights');
  a.go('#contents');a.verify('en','?lang=en','#contents');
  assert.equal(a.historyLength,4);assert.equal(a.replacements,1);
  a.back();a.back();a.back();a.verify('zh-CN','','#contents');
  a.forward();a.verify('en','?lang=en','#start-en');
});
test('explicit Chinese on English body remains Chinese',()=>{
  const a=start('?lang=zh#start-en');a.verify('zh-CN','?lang=zh','#start-en');
  a.go('#contents');a.verify('zh-CN','?lang=zh','#contents');assert.equal(a.replacements,0);
});
test('explicit English retains locale across an original document and translated edition',()=>{
  const a=start('?lang=en#start');a.verify('en','?lang=en','#start');
  a.go('#start-en');a.verify('en','?lang=en','#start-en');assert.equal(a.replacements,0);
  a.go('#exact-wall-contact');a.verify('en','?lang=en','#exact-wall-contact');
});
test('unrelated queries and escaped fragment remain intact',()=>{
  const h='#start-en--verify-newly-saved-weights';
  const a=start('?foo=1'+h);a.verify('en','?foo=1&lang=en',h);
  const target='#motion-v4-2--%E5%9C%A8%E5%93%AA%E4%B8%80%E6%AD%A5%E5%B9%B2%E9%A2%84';
  a.go(target);a.verify('en','?foo=1&lang=en',target);assert.equal(a.replacements,1);
});
test('default Chinese and invalid non-English locale are not rewritten',()=>{
  const a=start('#start');a.verify('zh-CN','','#start');a.go('#motion-v4-2');a.verify('zh-CN','','#motion-v4-2');
  a.go('?lang=other#contents');a.verify('zh-CN','?lang=other','#contents');assert.equal(a.replacements,0);
});

// Exercise the actual navigation event handlers, rather than calling
// updateLocale manually after every simulated history traversal.
test('popstate alone restores the reader across a locale query boundary',()=>{
  const listeners={};
  const location={search:'?lang=en',hash:'#start-en'};
  let syncedSearch=location.search,linkFragment='#start-en';
  const synced=[],aligned=[];
  const sync=()=>{syncedSearch=location.search;synced.push(location.search+location.hash);};
  const handlers=[...html.matchAll(/ addEventListener\('(popstate|hashchange)',\(\)=>\{[\s\S]*?\n \}\);/g)].map(m=>m[0]);
  vm.runInNewContext(handlers.join('\n'),{
    get syncedSearch(){return syncedSearch;},
    get linkFragment(){return linkFragment;},set linkFragment(v){linkFragment=v;},
    location,sync,alignFragment(){aligned.push(location.hash);},
    addEventListener(type,fn){listeners[type]=fn;},
  });
  location.search='';location.hash='#contents';
  listeners.popstate?.();
  assert.deepEqual(synced,['#contents']);
  assert.equal(linkFragment,undefined);
  assert.deepEqual(aligned,[]);
  location.search='?lang=en';location.hash='#start-en';
  listeners.popstate?.();
  assert.deepEqual(synced,['#contents','?lang=en#start-en']);
  location.hash='#contents';linkFragment='#contents';
  listeners.popstate?.(); // same query; leave the normal hash handler in charge
  assert.equal(synced.length,2);
  listeners.hashchange();
  assert.deepEqual(synced,['#contents','?lang=en#start-en','?lang=en#contents']);
  assert.deepEqual(aligned,['#contents']);
});
