// Offline deterministic DOM/event regression. No browser, network or private data.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import vm from "node:vm";
import {createHash} from "node:crypto";

const source = readFileSync(process.argv[2] || new URL("../docs/docs-search.js", import.meta.url), "utf8");
const cases = [];
const add = (name, fn) => cases.push([name, fn]);

async function fixture(locale) {
  const timers = new Map();
  const navigations = [];
  let tick = 0, nextTimer = 0;
  let doc;
  class Element {
    constructor(tag = "div") {
      this.tag = tag; this.dataset = {}; this.children = []; this.listeners = {};
      this.attrs = {}; this.value = ""; this.className = ""; this.hidden = false; this.open = false;
    }
    setAttribute(k, v) { this.attrs[k] = v; }
    getAttribute(k) { return this.attrs[k] ?? null; }
    append(...values) {
      for (const value of values) {
        if (value.tag === "fragment") this.append(...value.children);
        else { this.children.push(value); value.parent = this; }
      }
    }
    contains(value) { return value === this || this.children.some(c => c.contains(value)); }
    replaceChildren(...values) {
      if (doc?.activeElement !== this && this.contains(doc?.activeElement)) doc.activeElement = doc.body;
      for (const child of this.children) child.parent = null;
      this.children = []; this.append(...values);
    }
    set textContent(v) { this.replaceChildren(); this.t = String(v); }
    get textContent() { return (this.t ?? "") + this.children.map(c => c.textContent).join(""); }
    matches(sel) {
      if (sel === "*") return true;
      if (sel.startsWith("#")) return this.id === sel.slice(1);
      if (sel === "a.docs-search-result") return this.tag === "a" && this.className === "docs-search-result";
      if (sel.startsWith(".")) return this.className.split(" ").includes(sel.slice(1));
      return false;
    }
    closest(sel) { return this.matches(sel) ? this : this.parent?.closest(sel) ?? null; }
    querySelectorAll(sel) {
      return this.children.flatMap(c => [...(c.matches(sel) ? [c] : []), ...c.querySelectorAll(sel)]);
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
    addEventListener(type, listener) { (this.listeners[type] ??= []).push(listener); }
    emit(type, props = {}, bubble = true) {
      const e = {target: this, button: 0, key: "", defaultPrevented: false, stopped: false,
        preventDefault() { this.defaultPrevented = true; }, stopPropagation() { this.stopped = true; }, ...props};
      for (let el = this; el; el = bubble && !e.stopped ? el.parent : null) {
        for (const listener of el.listeners[type] ?? []) listener(e);
      }
      return e;
    }
    focus() { if (doc.body.contains(this)) doc.activeElement = this; }
    scrollIntoView() {}
    showModal() { this.open = true; }
    close() { this.open = false; }
    click(props = {}) {
      if (!doc.body.contains(this)) return;
      const event = this.emit("click", props);
      if (this.tag === "a" && !event.defaultPrevented) navigations.push(this.href);
    }
  }
  const dialog = new Element("dialog"), input = new Element("input"), results = new Element("ul");
  const status = new Element("p"), trigger = new Element("button"), form = new Element("form");
  const clear = new Element("button"), retry = new Element("button"), close = new Element("button");
  const root = new Element("html"), body = new Element("body");
  root.lang = locale === "en" ? "en" : "zh-CN"; root.dataset.locale = locale; root.append(body);
  form.append(input, clear); dialog.append(close, form, status, retry, results); body.append(trigger, dialog);
  const map = {"[data-docs-search-input]": input, "#docs-search-results": results, "#docs-search-status": status,
    ".docs-search-form": form, "[data-docs-search-retry]": retry, "[data-docs-search-clear]": clear, "[data-docs-search-close]": close};
  const query = dialog.querySelector.bind(dialog); dialog.querySelector = s => map[s] ?? query(s);
  doc = {readyState: "complete", documentElement: root, body, baseURI: "https://example.test/docs/",
    getElementById: id => id === "docs-search-dialog" ? dialog : null,
    querySelectorAll: s => s === "[data-docs-search-open]" ? [trigger] : [], querySelector: () => null,
    createElement: t => new Element(t), createTextNode: t => Object.assign(new Element("text"), {textContent: t}),
    createDocumentFragment: () => new Element("fragment"), contains: el => root.contains(el), activeElement: body};
  const loc = {href: doc.baseURI, hash: ""};
  const setTimeout = (fn, delay = 0) => { const id = ++nextTimer; timers.set(id, {at: tick+delay,fn}); return id; };
  const clearTimeout = id => timers.delete(id);
  function advance(ms) {
    const end = tick + ms; let found;
    while ((found = [...timers].sort((a,b)=>a[1].at-b[1].at).find(([,v])=>v.at<=end))) {
      const [id,{at,fn}] = found; timers.delete(id); tick=at; fn();
    }
    tick=end;
  }
  const window = {addEventListener(){}, setTimeout};
  const dataset = [
    {id:"alpha-1",title: locale==="en"?"Wall contact":"墙面接触",body:"alpha",locale,kind:"entry",url:"/docs/#alpha"},
    {id:"alpha-2",title: locale==="en"?"Wall contact guide":"墙面接触指南",body:"alpha",locale,kind:"entry",url:"/docs/#alpha2"},
    {id:"beta",title: locale==="en"?"Motion guide":"运动指南",body:"beta",locale,kind:"entry",url:"/docs/#beta"},
    {id:"other",title:"alpha foreign",body:"alpha",locale:locale==="en"?"zh":"en",kind:"entry",url:"/docs/#foreign"}
  ];
  vm.runInNewContext(source,{
    document:doc, location:loc, window, Element, MutationObserver:class {observe(){}}, setTimeout, clearTimeout,
    requestAnimationFrame:fn=>setTimeout(fn,16), AbortController, URL,
    fetch:async()=>({ok:true,json:async()=>dataset})
  });
  trigger.focus(); trigger.click();
  // Flush the genuine async fetch/load/render promise chain before the first query.
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(dialog.open,true); assert.equal(input,doc.activeElement);
  function change(value,{focus=true}={}) { if(focus) input.focus(); input.value=value;input.emit("input"); }
  function links(){ return results.querySelectorAll(".docs-search-result"); }
  function tabCandidates() { return links().filter(link=>!results.hidden && doc.body.contains(link)); }
  function press(key,target=doc.activeElement){
    const event=target.emit("keydown",{key});
    if(!event.defaultPrevented && key==="Enter"){
      if(target===input) form.emit("submit"); else if(target.tag==="a") target.click();
    }
  }
  function populated(){ change("alpha");advance(140);assert.equal(links().length,2);assert.equal(dialog.dataset.state,"results"); }
  return {dialog,input,results,status,trigger,clear,doc,timers,navigations,advance,change,links,tabCandidates,press,populated};
}
add("no obsolete pointer or Tab candidates while new query is pending", async f=>{
  f.populated();const old=f.links()[0];f.change("no-result-ever");
  assert.equal(f.links().length,0);assert.equal(f.tabCandidates().length,0);
  assert.equal(f.results.hidden,true);assert.equal(f.status.textContent,"");
  assert.equal(f.dialog.getAttribute("aria-busy"),"true");
  old.click();assert.deepEqual(f.navigations,[]);assert.equal(f.doc.activeElement,f.input);
  f.advance(140);assert.equal(f.dialog.dataset.state,"empty");assert.equal(f.doc.activeElement,f.input);
});
add("rapid no-result ArrowDown keeps input focus and does not navigate", async f=>{
  f.populated();f.change("no-result-ever");f.press("ArrowDown");
  assert.equal(f.doc.activeElement,f.input);assert.equal(f.dialog.dataset.state,"empty");
  assert.equal(f.timers.size,0);f.press("Enter");assert.deepEqual(f.navigations,[]);
});
add("rapid valid query ArrowDown selects fresh result and Enter navigates", async f=>{
  f.populated();f.change("beta");f.press("ArrowDown");
  assert.equal(f.doc.activeElement.href,"/docs/#beta");assert.equal(f.timers.size,0);
  f.press("Enter");assert.deepEqual(f.navigations,["/docs/#beta"]);assert.equal(f.dialog.open,false);
});
add("rapid valid query ArrowUp selects fresh result", async f=>{
  f.populated();f.change("beta");f.press("ArrowUp");
  assert.equal(f.doc.activeElement.href,"/docs/#beta");assert.equal(f.timers.size,0);
});
add("programmatic input while old result has focus restores input", async f=>{
  f.populated();f.press("ArrowDown");assert.notEqual(f.doc.activeElement,f.input);
  f.change("beta",{focus:false});assert.equal(f.doc.activeElement,f.input);
  f.advance(140);assert.equal(f.links()[0].href,"/docs/#beta");assert.equal(f.doc.activeElement,f.input);
});
add("rapid successive changes honor latest query and reset timer",async f=>{
  f.populated();f.change("beta");f.advance(100);f.change("no-result-ever");f.advance(100);
  assert.equal(f.links().length,0);assert.equal(f.dialog.getAttribute("aria-busy"),"true");
  f.change("alpha");f.advance(139);assert.equal(f.links().length,0);
  f.advance(1);assert.equal(f.links().length,2);assert.equal(f.dialog.getAttribute("aria-busy"),"false");
});
add("Enter on input flushes current query before timer",async f=>{
  f.populated();f.change("beta");f.press("Enter");
  assert.deepEqual(f.navigations,["/docs/#beta"]);assert.equal(f.dialog.open,false);assert.equal(f.timers.size,0);
});
add("Escape closes pending search, restores opener and cancels timer",async f=>{
  f.populated();f.change("beta");f.press("Escape");
  assert.equal(f.dialog.open,false);assert.equal(f.doc.activeElement,f.trigger);assert.equal(f.timers.size,0);
  f.advance(140);assert.equal(f.links().length,0);assert.equal(f.status.textContent,"");
});
add("empty input cancels pending search without leaving a stale count",async f=>{
  f.populated();f.change("beta");f.change("");f.advance(140);
  assert.equal(f.links().length,0);assert.equal(f.status.textContent,"");assert.equal(f.dialog.dataset.state,"idle");
});
add("settled valid results retain normal ArrowDown/up cycling and pointer",async f=>{
  f.populated();f.press("ArrowDown");const first=f.doc.activeElement;
  f.press("ArrowDown");const second=f.doc.activeElement;assert.notEqual(first,second);
  f.press("ArrowUp");assert.equal(f.doc.activeElement,first);
  second.click();assert.deepEqual(f.navigations,[second.href]);
});
add("new valid result is normally clickable after debounce",async f=>{
  f.populated();f.change("beta");f.advance(140);assert.equal(f.links().length,1);f.links()[0].click();
  assert.deepEqual(f.navigations,["/docs/#beta"]);assert.equal(f.dialog.open,false);
});
let passed=0, failed=0;
for (const locale of ["zh","en"]) for (const [name,fn] of cases) {
  try {await fn(await fixture(locale)); console.log("PASS",locale,name);passed++}
  catch(error) {console.log("FAIL",locale,name,error.message.split("\n")[0]);failed++}
}
console.log(JSON.stringify({source_sha256:createHash("sha256").update(source).digest("hex"),passed,failed}));
process.exitCode = failed ? 1 : 0;
