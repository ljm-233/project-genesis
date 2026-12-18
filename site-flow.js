/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
 const root = document.documentElement;
 const motion = matchMedia('(prefers-reduced-motion: reduce)');
 const route = document.querySelector('.pg-header')?.dataset.route;
 const routes = {home:'main',demo:'demo',research:'research',docs:'docs',about:'about'};
 const locale = () => {
   const target=document.getElementById(location.hash.slice(1));
   return /-en$/.test(location.hash) || target?.closest('[lang=en]') ? 'en' : 'zh';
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
 syncHeader();
 addEventListener('hashchange',syncHeader);
 addEventListener('popstate',syncHeader);
 for (const link of document.querySelectorAll('[data-lang-to]')) {
   link.addEventListener('pointerdown',syncHeader);
   link.addEventListener('focus',syncHeader);
   link.addEventListener('click',syncHeader);
 }
 document.querySelectorAll('[data-home-player]').forEach(player=>{
   const controls=player.querySelector('.flow-controls'), button=player.querySelector('button');
   const ball=player.querySelector('.flow-ball'), trail=player.querySelector('.flow-trail'), count=player.querySelector('[data-home-step]'), lab=player.querySelector('[data-lab-link]');
   const en=player.lang==='en';
   const copy=en?['▶ Play five steps','Ⅱ Pause','▶ Resume','↻ Replay']:['▶ 播放五步','Ⅱ 暂停','▶ 继续','↻ 重播'];
   let raf=0,last=0,time=0,playing=false;
   const interval=370;
   controls.hidden=false;
   function paint(pos) {
     const step=Math.min(5,Math.floor(pos+1e-7));
     ball.style.transform='translateX('+(49*pos)+'px)';
     trail.style.strokeDashoffset=String(100-pos*20);
     count.textContent=step+' / 5';
     const u=new URL(lab.href);u.searchParams.set('step',step);lab.href=u.pathname+u.search+u.hash;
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
   addEventListener('hashchange',()=>{if(player.closest('article')?.lang.startsWith(locale())===false)stop();});
   document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
   setting();paint(0);
 });
})();
