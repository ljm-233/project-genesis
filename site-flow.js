/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
 const api = window.__genesisSiteFlow || (window.__genesisSiteFlow = {});
 // Idempotent init: a second copy of this script only re-syncs existing state.
 if (api.ready) { api.sync?.(); return; }
 const root = document.documentElement;
 const motion = matchMedia('(prefers-reduced-motion: reduce)');
 const route = document.querySelector('.pg-header')?.dataset.route;
 const routes = {home:'main',demo:'demo',research:'research',docs:'docs',about:'about',sandbox:'sandbox'};
 const header = document.querySelector('.pg-header');
 const brand = header?.querySelector('.pg-logo');
 const brandHome = brand?.getAttribute('href');
 function syncHeight() {
   if (!header) return;
   root.style.setProperty('--pg-header-height', Math.ceil(header.getBoundingClientRect().height)+'px');
 }
 // Single motion decision shared with theme.js/theme.css/site-flow.css:
 // theme.js writes data-motion="full"|"reduce" from the visitor's explicit
 // setting (full overrides the OS preference); without that attribute, fall
 // back to the OS media query. CSS scopes its reduce rules the same way.
 const prefersReduce = (system = motion.matches) => {
   const setting = root.dataset.motion || document.body?.dataset.motion;
   return setting === 'reduce' || (setting !== 'full' && system);
 };
 api.prefersReduce = prefersReduce;
 const hashId = () => {
   const raw = location.hash.slice(1);
   if (!raw) return '';
   try { return decodeURIComponent(raw); } catch { return raw; }
 };
 const hashTarget = () => {
   const id = hashId();
   return id ? document.getElementById(id) : null;
 };
 const locale = () => {
   const target = hashTarget();
   if (!target) return 'zh';
   const lang = target.closest('[lang]')?.getAttribute('lang') || '';
   if (lang) return lang.toLowerCase().startsWith('en') ? 'en' : 'zh';
   const id = hashId();
   if (/-en$/.test(id)) return 'en';
   if (/-zh$/.test(id)) return 'zh';
   return 'zh';
 };
 function syncHeader() {
   const lang=locale();
   root.dataset.locale=lang;
   root.lang=lang==='en'?'en':'zh-CN';
   // Set the actual link so opening it in a new tab preserves English too.
   if (brandHome) brand.setAttribute('href', lang === 'en' ? brandHome+'#main-en' : brandHome);
   const title = document.body?.dataset[lang === 'en' ? 'titleEn' : 'titleZh'];
   if (title && title !== document.title) document.title = title;
   syncHeight();
   for (const link of document.querySelectorAll('[data-lang-to]')) {
     const to=link.dataset.langTo;
     const base=hashId().replace(/-(?:zh|en)$/, '-'+to);
     const peer=base?document.getElementById(base):null;
     const routeBase=routes[route]||'main';
     const target=peer?.closest('[lang]')?.lang?.toLowerCase().startsWith(to) ? base : routeBase+'-'+to;
     const u=new URL(location.href);u.hash=target;
     link.href=u.pathname+u.search+u.hash;
   }
 }
 // Carry only validated, non-sensitive teaching state along explicitly marked links.
 const contextLinks = [...document.querySelectorAll('a[data-journey]')].map(link => [link, link.getAttribute('href')]);
 function syncJourney() {
   const here = new URL(location.href);
   const step = here.searchParams.get('step');
   const compare = here.searchParams.get('compare');
   for (const [link, original] of contextLinks) {
     const next = new URL(original, here);
     if (next.origin !== here.origin || !/\/(?:demo(?:\/sandbox)?|research|docs)\/$/.test(next.pathname)) continue;
     if (/^[0-5]$/.test(step ?? '')) next.searchParams.set('step', step);
     if (/^[01]$/.test(compare ?? '')) next.searchParams.set('compare', compare);
     link.href = next.pathname + next.search + next.hash;
   }
 }
 const syncHeaderScrolled = () => { header?.classList.toggle('is-scrolled', (scrollY || root.scrollTop || 0) > 6); };
 if (header) {
   syncHeaderScrolled();
   addEventListener('scroll', syncHeaderScrolled, { passive: true });
   addEventListener('pageshow', syncHeaderScrolled);
 }
 if (header && 'ResizeObserver' in window) {
   new ResizeObserver(syncHeight).observe(header);
   syncHeight();
 } else if (header) {
   addEventListener('resize', syncHeight);
   syncHeight();
 }
 if (header) api.syncHeight = syncHeight;
 let languageMotion;
 const incomingHeading = () => {
   const target = hashTarget();
   if (!target?.closest('main') || !/-(?:zh|en)$/.test(target.id)) return null;
   const heading = target.matches('h1,h2,h3') ? target : target.querySelector('h1,h2,h3');
   return heading?.getClientRects().length ? heading : null;
 };
 function syncRoute() { syncHeader(); syncJourney(); }
 syncRoute();
 addEventListener('hashchange',syncRoute);
 addEventListener('popstate',syncRoute);
 addEventListener('pageshow',syncRoute);
 addEventListener('genesis:scene-url-changed',syncRoute);
 motion.addEventListener('change',syncMotionPreference);
 // Leave normal link navigation, history, and scrolling to the browser.
 for (const link of document.querySelectorAll('[data-lang-to]')) {
   for (const type of ['pointerdown','focus','auxclick','contextmenu']) link.addEventListener(type,syncHeader);
   link.addEventListener('click',event => {
     syncHeader();
     if (event.defaultPrevented || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
     const nextHash=link.hash, fromHash=location.hash, focus=event.detail===0;
     if(nextHash===fromHash)return;
     requestAnimationFrame(() => {
       if(location.hash!==nextHash)return;
       const heading=incomingHeading();
       if(!heading)return;
       if(focus){heading.tabIndex=-1;heading.focus({preventScroll:true});}
       if(prefersReduce()||typeof heading.animate!=='function')return;
       languageMotion?.cancel();
       languageMotion=heading.animate([{opacity:.7,transform:'translateY(4px)'},{opacity:1,transform:'none'}],
         {duration:185,easing:'cubic-bezier(.2,.72,.25,1)'});
     });
   });
 }
 for (const [link] of contextLinks) {
   for (const type of ['pointerdown','focus','click','auxclick','contextmenu']) link.addEventListener(type,syncJourney);
 }
 addEventListener('genesis:lab-progress',syncRoute);

 // Deep links are scrolled natively before deferred scripts measure the sticky
 // header (and before hidden/animated layout settles). Re-align once on load
 // using the measured header height and each target's scroll-margin.
 let initialHashAligned = false;
 function alignInitialHash() {
   if (initialHashAligned || !location.hash) return;
   const target = hashTarget();
   if (!target || !target.getClientRects().length) return;
   syncHeight();
   initialHashAligned = true;
   try { target.scrollIntoView({block:'start', inline:'nearest', behavior:'instant'}); }
   catch { target.scrollIntoView(); }
 }
 if (document.readyState === 'complete') {
   alignInitialHash();
   requestAnimationFrame(alignInitialHash);
 } else {
   addEventListener('load', () => {
     alignInitialHash();
     requestAnimationFrame(alignInitialHash);
   }, {once:true});
 }

 // Section/card reveal is progressive enhancement only: nothing is hidden in
 // CSS until this script has added .pg-motion-ready, and every path below
 // (missing observer, reduced motion, error, fallback scroll) restores visibility.
 const revealSelector = [
   'main .home-hero',
   'main .home-routes > li',
   'main .home-section',
   'main .intro',
   'main .cards > article',
   'main .notice',
   'main .lab-card',
   'main .research-hero',
   'main .research-section',
   'main .demo-hero',
   'main .demo-observe',
   'main .demo-panel',
   'main .demo-notes',
   'main .section',
   'main .proposal',
   'main .book'
 ].join(',');
 let revealState = null;
 const inView = el => {
   const r = el.getBoundingClientRect();
   const vh = innerHeight || root.clientHeight;
   return r.bottom > 0 && r.top < vh * .95;
 };
 function teardownRevealState(state, markRevealed = false) {
   if (!state) return;
   if (revealState === state) revealState = null;
   state.observer?.disconnect();
   removeEventListener('scroll', state.onScroll);
   removeEventListener('resize', state.onScroll);
   clearTimeout(state.fallbackTimer);
   for (const el of state.targets) {
     // Reduced motion restores visibility without permanently retiring pending
     // targets, so switching back to full motion can initialize them again.
     if (markRevealed) el.dataset.pgRevealed = '1';
     el.classList.remove('pg-reveal','pg-reveal-in');
   }
   state.targets.clear();
   root.classList.remove('pg-motion-ready');
 }
 function revealAllNow(markRevealed = false) {
   teardownRevealState(revealState, markRevealed);
 }
 function initReveal() {
   if (prefersReduce() || revealState) return;
   const candidates = [...document.querySelectorAll(revealSelector)].filter(el =>
     el.isConnected && !el.closest('[hidden]') && el.dataset.pgRevealed !== '1'
     && !el.classList.contains('pg-reveal')
   );
   if (!candidates.length) return;
   // Keep only outermost targets so sections do not animate nested cards twice.
   const targets = candidates.filter(el =>
     !candidates.some(other => other !== el && other.contains(el))
   );
   if (!targets.length) return;
   if (!('IntersectionObserver' in window)) {
     for (const el of targets) el.dataset.pgRevealed = '1';
     return;
   }
   const pending = new Set();
   for (const el of targets) {
     const rect = el.getBoundingClientRect();
     if ((!rect.width && !rect.height) || inView(el)) {
       el.dataset.pgRevealed = '1';
       continue;
     }
     pending.add(el);
   }
   if (!pending.size) return;
   const state = { observer: null, targets: pending, onScroll: null, fallbackTimer: 0 };
   const finish = el => {
     if (!state.targets.has(el)) return;
     el.classList.remove('pg-reveal','pg-reveal-in');
     state.targets.delete(el);
     if (!state.targets.size && revealState === state) teardownRevealState(state);
   };
   const reveal = el => {
     if (!state.targets.has(el)) return;
     el.dataset.pgRevealed = '1';
     if (prefersReduce()) { finish(el); return; }
     el.classList.add('pg-reveal-in');
     let finished = false;
     const done = () => {
       if (finished) return;
       finished = true;
       el.removeEventListener('transitionend', onEnd);
       finish(el);
     };
     const onEnd = event => {
       if (event.target === el && (event.propertyName === 'opacity' || event.propertyName === 'transform')) done();
     };
     el.addEventListener('transitionend', onEnd);
     // Transition events do not fire if the element is display:none or styles change.
     setTimeout(done, 650);
   };
   const checkVisible = () => {
     if (revealState !== state) return;
     for (const el of [...state.targets]) {
       if (inView(el)) {
         state.observer?.unobserve(el);
         reveal(el);
       }
     }
   };
   let frame = 0;
   state.onScroll = () => {
     if (frame) return;
     frame = requestAnimationFrame(() => { frame = 0; checkVisible(); });
   };
   state.observer = new IntersectionObserver(entries => {
     for (const entry of entries) {
       if (!entry.isIntersecting) continue;
       state.observer?.unobserve(entry.target);
       requestAnimationFrame(() => reveal(entry.target));
     }
   }, { rootMargin: '0px 0px -7% 0px', threshold: 0.04 });
   revealState = state;
   for (const el of pending) {
     el.classList.add('pg-reveal');
     state.observer.observe(el);
   }
   root.classList.add('pg-motion-ready');
   addEventListener('scroll', state.onScroll, { passive: true });
   addEventListener('resize', state.onScroll, { passive: true });
   // Safety net for browsers where IO callbacks are delayed or skipped.
   state.fallbackTimer = setTimeout(checkVisible, 900);
 }
 function syncMotionPreference() {
   if (prefersReduce()) {
     languageMotion?.cancel();
     revealAllNow();
   } else {
     try { initReveal(); } catch { revealAllNow(true); }
   }
 }
 const motionAttributes = new MutationObserver(syncMotionPreference);
 motionAttributes.observe(root, { attributes: true, attributeFilter: ['data-motion'] });
 if (document.body) motionAttributes.observe(document.body, { attributes: true, attributeFilter: ['data-motion'] });
 addEventListener('error', () => revealAllNow(true));
 addEventListener('unhandledrejection', () => revealAllNow(true));
 try { initReveal(); } catch { revealAllNow(true); }
 api.sync = syncRoute;
 api.refreshReveal = () => { syncMotionPreference(); };
 api.ready = true;
})();
