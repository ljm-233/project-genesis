/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
  const root = document.documentElement;
  const key = 'genesis.theme';
  const system = matchMedia('(prefers-color-scheme: dark)');
  const sun = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5"/>';
  const moon = '<path d="M20.8 14.8A9 9 0 0 1 9.2 3.2 9 9 0 1 0 20.8 14.8Z"/>';
  const valid = value => value === 'light' || value === 'dark' ? value : null;
  let chosen = null;
  try { chosen = valid(localStorage.getItem(key)); } catch {}
  function sync() {
    const theme = chosen || (system.matches ? 'dark' : 'light');
    root.dataset.theme = theme;
    const english = root.lang.toLowerCase().startsWith('en');
    const darker = theme === 'light';
    const label = english ? (darker ? 'Switch to dark mode' : 'Switch to light mode')
                          : (darker ? '切换到深色模式' : '切换到浅色模式');
    for (const button of document.querySelectorAll('[data-theme-toggle]')) {
      button.hidden = false;
      button.title = label;
      button.setAttribute('aria-label', label);
      button.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" aria-hidden="true">' + (darker ? moon : sun) + '</svg>';
    }
  }
  sync();
  document.addEventListener('DOMContentLoaded', sync, {once:true});
  document.addEventListener('click', event => {
    if (!(event.target instanceof Element) || !event.target.closest('[data-theme-toggle]')) return;
    chosen = root.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(key, chosen); } catch {}
    sync();
  });
  system.addEventListener('change', sync);
  new MutationObserver(sync).observe(root, {attributeFilter:['lang']});
  addEventListener('storage', event => {
    if (event.key === key || event.key === null) { chosen = valid(event.newValue); sync(); }
  });
  addEventListener('pageshow', event => {
    if (!event.persisted) return;
    try { chosen = valid(localStorage.getItem(key)); } catch {}
    sync();
  });
})();
