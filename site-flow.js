/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
 const root = document.documentElement;
 const motion = matchMedia('(prefers-reduced-motion: reduce)');
 const route = document.querySelector('.pg-header')?.dataset.route;
 const routes = {home:'main',demo:'demo',research:'research',docs:'docs',about:'about',sandbox:'sandbox'};
 const locale = () => {
   const target=document.getElementById(location.hash.slice(1));
   if (/-en$/.test(location.hash)) return 'en';
   if (/-zh$/.test(location.hash)) return 'zh';
   return target?.closest('[lang]')?.lang === 'en' ? 'en' : 'zh';
 };
 function syncHeader() {
   const lang=locale();
   root.dataset.locale=lang;
   root.lang=lang==='en'?'en':'zh-CN';
   for (const link of document.querySelectorAll('[data-lang-to]')) {
     const to=link.dataset.langTo;
     const hash=location.hash.slice(1).replace(/-(?:zh|en)$/, '-'+to);
     const peer=document.getElementById(hash);
     const target=peer?.closest('[lang]')?.lang?.startsWith(to) ? hash : routes[route]+'-'+to;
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
 const header = document.querySelector('.pg-header');
 if (header && 'ResizeObserver' in window) {
   const syncHeight = () => root.style.setProperty('--pg-header-height', Math.ceil(header.getBoundingClientRect().height)+'px');
   new ResizeObserver(syncHeight).observe(header);
   syncHeight();
 }
 let languageMotion;
 const incomingHeading = () => {
   const target = document.getElementById(location.hash.slice(1));
   if (!target?.closest('main') || !/-(?:zh|en)$/.test(target.id)) return null;
   const heading = target.matches('h1,h2,h3') ? target : target.querySelector('h1,h2,h3');
   return heading?.getClientRects().length ? heading : null;
 };
 function syncRoute() { syncHeader(); syncJourney(); }
 syncRoute();
 addEventListener('hashchange',syncRoute);
 addEventListener('popstate',syncRoute);
 addEventListener('pageshow',syncRoute);
 addEventListener('genesis:scene-url-changed',syncHeader);
 motion.addEventListener('change',()=>{if(motion.matches)languageMotion?.cancel();});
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
       if(motion.matches||typeof heading.animate!=='function')return;
       languageMotion?.cancel();
       languageMotion=heading.animate([{opacity:.7,transform:'translateY(4px)'},{opacity:1,transform:'none'}],
         {duration:185,easing:'cubic-bezier(.2,.72,.25,1)'});
     });
   });
 }
 for (const [link] of contextLinks) {
   for (const type of ['pointerdown','focus','click','auxclick','contextmenu']) link.addEventListener(type,syncJourney);
 }
 addEventListener('genesis:lab-progress',syncJourney);
 let sharedPreviewStep=0;
 document.querySelectorAll('[data-home-player]').forEach(player=>{
   const controls=player.querySelector('.flow-controls'), button=player.querySelector('button');
   const ball=player.querySelector('.flow-ball'), trail=player.querySelector('.flow-trail'), count=player.querySelector('[data-home-step]'), lab=player.querySelector('[data-lab-link]');
   const en=player.lang==='en';
   const resume=player.closest('.flow-hero')?.querySelector('[data-home-resume]');
   const copy=en?['▶ Play five steps','Ⅱ Pause','▶ Resume','↻ Replay']:['▶ 播放五步','Ⅱ 暂停','▶ 继续','↻ 重播'];
   let raf=0,last=0,time=0,playing=false,shown=-1;
   const interval=370;
   controls.hidden=false;
   function paint(pos) {
     const step=Math.min(5,Math.floor(pos+1e-7));
     ball.style.transform='translateX('+(49*pos)+'px)';
     trail.style.strokeDashoffset=String(100-pos*20);
     if (shown !== step) {
       shown=step;
       sharedPreviewStep=step;
       count.textContent=step+' / 5';
       for (const link of [lab,resume].filter(Boolean)) {
         const u=new URL(link.href);
         u.searchParams.set('step',step);
         link.href=u.pathname+u.search+u.hash;
       }
     }
   }
   function stop(){playing=false;cancelAnimationFrame(raf);raf=0;last=0;button.textContent=time>=5*interval?copy[3]:time>0?copy[2]:copy[0];}
   function advance(now){
     if (!playing) return;
     if(last)time=Math.min(5*interval,time+Math.min(now-last,45));
     last=now;
     paint(time/interval);
     if(time>=5*interval)stop();else raf=requestAnimationFrame(advance);
   }
   button.addEventListener('click',()=>{
     if(motion.matches){stop();time=(Math.floor(time/interval)%5+1)*interval;paint(time/interval);button.textContent=en?'Next step':'下一步';return;}
     if(playing){stop();return;}
     if(time>=5*interval){time=0;paint(0);}
     playing=true;button.textContent=copy[1];raf=requestAnimationFrame(advance);
   });
   function setting(){stop();if(motion.matches)button.textContent=en?'Next step':'下一步';}
   motion.addEventListener('change',setting);
   addEventListener('hashchange',()=>{
     if (!player.lang.startsWith(locale())) {stop();return;}
     if (shown !== sharedPreviewStep) {
       time=sharedPreviewStep*interval;
       paint(sharedPreviewStep);
       setting();
     }
   });
   document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
   setting();paint(0);
 });
})();
