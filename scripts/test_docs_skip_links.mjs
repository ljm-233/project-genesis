/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

const css = fs.readFileSync(new URL("../docs/genesis-docs.css", import.meta.url), "utf8");
const html = fs.readFileSync(new URL("../docs/index.html", import.meta.url), "utf8");
const englishTarget = "body:has(.edition--en:target, .edition--en :target) ";
const relevantRules = [...css.split("\n.masthead {", 1)[0].matchAll(/^([^\n{}]+)\s*\{([^{}]*)\}/gm)]
  .map(([, selector, body]) => ({
    selector: selector.trim(),
    display: body.match(/(?:^|;)\s*display\s*:\s*([\w-]+)/)?.[1],
  }))
  .filter(rule => rule.display);

function display(lang, englishEdition) {
  // Resolve the relevant declarations: equally specific classes use
  // stylesheet order, while the matching body :has selector wins.
  let base, targeted;
  for (const rule of relevantRules) {
    if (rule.selector.split(",").some(s => [".skip", ".skip--" + lang].includes(s.trim()))) base = rule.display;
    if (englishEdition && rule.selector === englishTarget + ".skip--" + lang) targeted = rule.display;
  }
  return targeted ?? base;
}

test("only the Chinese skip link participates in the default document", () => {
  assert.match(html, /<html lang="zh-CN">/);
  assert.notEqual(display("zh", false), "none");
  assert.equal(display("en", false), "none");
  assert.match(html, /class="skip skip--zh" href="#guide-zh"/);
  assert.match(html, /id="guide-zh"/);
});

test("English edition and its section fragments expose only the English skip link", () => {
  assert.equal(display("zh", true), "none");
  assert.notEqual(display("en", true), "none");
  assert.match(html, /class="skip skip--en" href="#guide-en"/);
  assert.match(html, /id="guide-en"/);
  assert.match(html, /href="#docs-en" lang="en"/);
  assert.match(html, /href="#docs-zh" lang="zh-CN"/);
});
