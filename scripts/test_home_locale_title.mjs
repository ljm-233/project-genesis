/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const html = fs.readFileSync(new URL("../index.html", import.meta.url), "utf8");
const script = fs.readFileSync(new URL("../site-flow.js", import.meta.url), "utf8");
const chineseTitle = "创世计划 · Project Genesis | 视觉世界模型";
const englishTitle = "Project Genesis | Visual World Model";

function start(hash) {
  const [, bodyTag] = html.match(/(<body\b[^>]*>)/);
  const dataset = {};
  for (const [, locale, title] of bodyTag.matchAll(/data-title-(zh|en)="([^"]*)"/g)) {
    dataset[locale === "en" ? "titleEn" : "titleZh"] = title;
  }
  const targets = new Map();
  for (const [, lang, id] of html.matchAll(/<article lang="([^"]+)" id="(main-(?:zh|en))"/g)) {
    targets.set(id, {closest: () => ({getAttribute: () => lang})});
  }
  assert.equal(targets.size, 2);
  const document = {
    title: html.match(/<title>([^<]+)<\/title>/)[1],
    readyState: "loading",
    body: {dataset},
    documentElement: {dataset: {}},
    querySelector: () => null,
    querySelectorAll: () => [],
    getElementById: id => targets.get(id),
  };
  const location = new URL("https://example.test/project-genesis/" + hash);
  const events = new Map();
  vm.runInNewContext(script, {
    window: {},
    document, location, URL,
    matchMedia: () => ({matches: true, addEventListener() {}}),
    addEventListener: (name, listener) => events.set(name, listener),
    MutationObserver: class { observe() {} },
  });
  return {
    assert(lang, title) {
      assert.equal(document.documentElement.lang, lang);
      assert.equal(document.title, title);
    },
    navigate(hash, event = "hashchange") {
      location.hash = hash;
      events.get(event)();
    },
  };
}

test("home starts Chinese and switches titles zh → en → zh", () => {
  const page = start("");
  page.assert("zh-CN", chineseTitle);
  page.navigate("#main-en");
  page.assert("en", englishTitle);
  page.navigate("#main-zh");
  page.assert("zh-CN", chineseTitle);
});

test("English deep link starts with its title and history restores both titles", () => {
  const page = start("#main-en");
  page.assert("en", englishTitle);
  page.navigate("#main-zh", "popstate");
  page.assert("zh-CN", chineseTitle);
  page.navigate("#main-en", "pageshow");
  page.assert("en", englishTitle);
});
