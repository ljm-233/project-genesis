/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const readPage = path => fs.readFileSync(new URL("../" + path, import.meta.url), "utf8");
const home = readPage("index.html");
const script = fs.readFileSync(new URL("../site-flow.js", import.meta.url), "utf8");
const chineseTitle = "创世计划 · Project Genesis | 视觉世界模型";
const englishTitle = "Project Genesis | Visual World Model";

function start(hash, html = home, anchors = ["main-zh", "main-en"]) {
  const [, bodyTag] = html.match(/(<body\b[^>]*>)/);
  const dataset = {};
  for (const [, locale, title] of bodyTag.matchAll(/data-title-(zh|en)="([^"]*)"/g)) {
    dataset[locale === "en" ? "titleEn" : "titleZh"] = title;
  }
  const targets = new Map();
  for (const id of anchors) {
    assert.ok(html.includes('id="' + id + '"'), "missing fixture target " + id);
    // Model the closest language-bearing ancestor of each known edition target.
    const lang = id.endsWith("-en") ? "en" : "zh-CN";
    targets.set(id, {closest: () => ({getAttribute: () => lang})});
  }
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

for (const {path, anchor, zh, en} of [
  {path: "docs/index.html", anchor: "docs", zh: "创世计划 · 文档中心 | Project Genesis Docs", en: "Docs · Project Genesis"},
  {path: "research/index.html", anchor: "timeline", zh: "创世计划 · 研究进展 | Project Genesis Research", en: "Research updates · Project Genesis"},
  {path: "about/index.html", anchor: "about", zh: "参与创世计划 · Project Genesis", en: "Contribute · Project Genesis"},
  {path: "demo/index.html", anchor: "demo", zh: "双帧实验介绍 · Project Genesis", en: "Two-frame tutorial · Project Genesis"},
]) {
  test(path + " preserves the default title and switches titles in both directions", () => {
    const html = readPage(path);
    const [zhId, enId] = [anchor + "-zh", anchor + "-en"];
    start("", html, [zhId, enId]).assert("zh-CN", zh);
    const page = start("#" + enId, html, [zhId, enId]);
    page.assert("en", en);
    page.navigate("#" + zhId);
    page.assert("zh-CN", zh);
    page.navigate("#" + enId);
    page.assert("en", en);
  });
}

for (const {path, deep, zh, en} of [
  {path: "research/v7-2-1/index.html", deep: "v721-noise", zh: "V7.2.1 自主推演诊断 | Project Genesis Research", en: "V7.2.1 Free-rollout diagnostics | Project Genesis Research"},
  {path: "research/v7-2-2/index.html", deep: "brightness", zh: "V7.2.2 负值排列诊断 | Project Genesis Research", en: "V7.2.2 Negative arrangement diagnostics | Project Genesis Research"},
]) {
  test(path + " switches title and restores it at deep section history entries", () => {
    const html = readPage(path);
    const anchors = ["research-zh", "research-en", deep+"-zh", deep+"-en"];
    start("", html, anchors).assert("zh-CN", zh);
    start("#research-en", html, anchors).assert("en", en);
    const page = start("#" + deep + "-en", html, anchors);
    page.assert("en", en);
    page.navigate("#" + deep + "-zh", "popstate");
    page.assert("zh-CN", zh);
    page.navigate("#" + deep + "-en", "pageshow");
    page.assert("en", en);
    page.navigate("#research-zh");
    page.assert("zh-CN", zh);
  });
}
