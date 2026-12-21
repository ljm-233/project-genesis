/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const html = fs.readFileSync(new URL("../docs/index.html", import.meta.url), "utf8");
const [, script] = html.match(/<script>\s*([\s\S]+?)<\/script>/);
const baseURI = "https://example.test/project-genesis/docs/";

function element() {
  const listeners = {};
  return {
    children: [], dataset: {}, value: "",
    addEventListener(name, callback) { listeners[name] = callback; },
    emit(name, event) { listeners[name](event); },
    replaceChildren(...children) { this.children = children; },
    append(child) { this.children.push(child); },
    focus() { this.focused = true; },
  };
}

for (const lang of ["zh-CN", "en"]) {
  test(`inline docs search preserves distinct destinations (${lang})`, () => {
    const title = lang === "en" ? "Analytic wall contact" : "解析墙面接触";
    const query = lang === "en" ? "  ANALYTIC   wall CONTACT " : `  ${title}  `;
    const href = lang === "en" ? "./reader.html?lang=en#exact-wall-contact" : "./reader.html#exact-wall-contact";
    const deep = href + "--details";
    const cards = [href, new URL(href, baseURI).href, deep].map((url, i) => ({
      id: "fixture-" + i,
      matches: selector => selector === ".entry-card",
      querySelector: () => ({textContent: title + " " + i}),
      getAttribute: () => url,
    }));
    const input = element(), status = element(), results = element(), more = element();
    const filter = element();
    filter.dataset = {results: lang === "en" ? "results" : "条结果"};
    filter.querySelector = selector => ({
      input, ".search-status": status, ".search-results": results, ".search-more": more,
    })[selector];
    const edition = {
      lang,
      querySelector: () => filter,
      querySelectorAll: () => cards,
    };
    vm.runInNewContext(script, {
      URL,
      document: {
        baseURI, documentElement: {}, getElementById: () => null,
        querySelectorAll: selector => selector === ".edition" ? [edition] : [],
        createElement: element,
      },
      location: {hash: ""}, addEventListener() {},
    });
    input.value = query;
    input.emit("input");
    const links = results.children.map(item => item.children[0]);
    assert.deepEqual(links.map(link => link.href), [href, deep]);
    assert.equal(links[0].textContent, title + " 0");
    assert.equal(status.textContent, "2 " + filter.dataset.results);
    assert.equal(more.hidden, true);

    let prevented = false;
    filter.emit("keydown", {key: "Escape", preventDefault() { prevented = true; }});
    assert.equal(prevented, true);
    assert.equal(input.value, "");
    assert.equal(input.focused, true);
    assert.equal(results.hidden, true);
    assert.equal(status.textContent, "");
  });
}
