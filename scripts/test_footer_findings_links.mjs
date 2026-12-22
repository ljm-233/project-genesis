/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
const files=['index.html','about/index.html','docs/index.html','demo/index.html','demo/sandbox/index.html','research/index.html','research/v7-2-1/index.html','research/v7-2-2/index.html'];
const root=new URL('../',import.meta.url);
const web=new URL('https://example.invalid/project-genesis/');
const read=path=>readFileSync(new URL(path,root),'utf8');
const footer=/<footer class="pg-footer">[\s\S]*?<\/footer>/g;
for(const path of files) for(const [lang,label] of [['zh','实测结果'],['en','Findings']]) test(`${path} footer ${lang} links to research timeline`,()=>{
 const footers=[...read(path).matchAll(footer)];
 assert.equal(footers.length,1);
 const links=[...footers[0][0].matchAll(/<a\b([^>]*)>([^<]*)<\/a>/g)].filter(m=>m[2]===label);
 assert.equal(links.length,1);
 const href=links[0][1].match(/\bhref="([^"]+)"/)?.[1];
 assert.ok(href);
 const page=new URL(path.replace(/index\.html$/,''),web);
 assert.equal(new URL(href,page).href,new URL(`research/#timeline-${lang}`,web).href);
});
for(const lang of ['zh','en']) test(`research timeline ${lang} target exists uniquely`,()=>{
 assert.equal([...read('research/index.html').matchAll(new RegExp(`\\bid="timeline-${lang}"`,'g'))].length,1);
});
test('V4.2-specific body links are preserved',()=>{
 for(const [path,count] of [['docs/index.html',4],['demo/index.html',2]]) {
  assert.equal((read(path).replace(footer,'').match(/href="[^"]*#finding-(zh|en)"/g)||[]).length,count);
 }
});
