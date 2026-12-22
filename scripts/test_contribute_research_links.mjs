/* SPDX-License-Identifier: AGPL-3.0-only */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
const read = path => fs.readFileSync(new URL('../'+path, import.meta.url),'utf8')
const about=read('about/index.html'), research=read('research/index.html')
for (const [locale,label,title,lang] of [
  ['zh','找当前研究问题','从结果里读出下一轮问题','zh-CN'],
  ['en','Find an open research question','Turn a result into the next research question','en'],
]) test('contribute research question opens its '+locale+' section', ()=>{
  const links=[...about.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)]
  const cta=links.filter(([,attrs,body])=>body.startsWith(label+' '))
  assert.equal(cta.length,1)
  assert.match(cta[0][1],new RegExp('href="\\.\\./research/#notes-'+locale+'"'))
  assert.match(cta[0][1],/\bdata-journey\b/)
  assert.equal([...research.matchAll(new RegExp('id="notes-'+locale+'"','g'))].length,1)
  const section=research.match(new RegExp('<section id="notes-'+locale+'"[^>]*>[\\s\\S]*?<\\/section>'))?.[0]
  assert.ok(section)
  assert.ok(section.includes('aria-labelledby="notes-title-'+locale+'"'))
  assert.ok(section.includes(title))
  const before=research.slice(0,research.indexOf(section))
  const editions=[...before.matchAll(/<section class="research-edition edition-(?:zh|en)"([^>]*)>/g)]
  // The notes heading stays in the same language edition.
  assert.ok(editions.at(-1)?.[1].includes('lang="'+lang+'"'))
  assert.ok(editions.at(-1)?.[1].includes('id="research-'+locale+'"'))
  assert.ok(links.some(([,attrs,body])=>attrs.includes('href="../research/#research-'+locale+'"') && /研究|Findings/.test(body)))
})
