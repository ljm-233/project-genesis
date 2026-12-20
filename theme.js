/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
  const api = window.__genesisTheme || (window.__genesisTheme = {});
  // Idempotent init: a second copy of this script only re-syncs existing state.
  if (api.ready) { api.sync?.(); return; }
  const root = document.documentElement;
  const THEME_KEY = 'genesis.theme';
  const MOTION_KEY = 'genesis.motion';
  const THEME_VALUES = ['system', 'light', 'dark'];
  const MOTION_VALUES = ['system', 'reduce', 'full'];
  const systemDark = matchMedia('(prefers-color-scheme: dark)');
  const systemMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const sun = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5"/>';
  const moon = '<path d="M20.8 14.8A9 9 0 0 1 9.2 3.2 9 9 0 1 0 20.8 14.8Z"/>';
  const sliders = '<path d="M4 7h10m4 0h2M4 17h2m4 0h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>';
  const cross = '<path d="M6 6l12 12M18 6 6 18"/>';

  const validTheme = value => THEME_VALUES.includes(value) ? value : 'system';
  const validMotion = value => MOTION_VALUES.includes(value) ? value : 'system';

  function read(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  }
  function store(key, value) {
    try { localStorage.setItem(key, value); } catch {}
  }

  let themePref = validTheme(read(THEME_KEY));
  let motionPref = validMotion(read(MOTION_KEY));

  // Keep the browser UI colour (theme-color meta) in step with the effective
  // theme, including an explicit light/dark choice that differs from the OS
  // preference. Colour values and the color-scheme hint are read from the
  // page's existing metadata so no HTML changes are needed.
  let themeColorState = null;
  function collectThemeColorState() {
    if (themeColorState) return themeColorState;
    const themeMetas = Array.from(document.querySelectorAll('meta[name="theme-color"]'));
    if (!themeMetas.length) return null;
    const entries = themeMetas.map(meta => ({
      meta,
      content: meta.getAttribute('content'),
      media: (meta.getAttribute('media') || '').toLowerCase()
    }));
    const lightEntry = entries.find(entry => entry.media.includes('light')) || entries.find(entry => !entry.media);
    const darkEntry = entries.find(entry => entry.media.includes('dark')) || entries.find(entry => !entry.media);
    const schemeMetas = Array.from(document.querySelectorAll('meta[name="color-scheme"]')).map(meta => ({
      meta,
      content: meta.getAttribute('content')
    }));
    themeColorState = {
      entries,
      schemeMetas,
      colors: {
        light: lightEntry?.content || '#f6f7fb',
        dark: darkEntry?.content || '#101521'
      }
    };
    return themeColorState;
  }
  function syncThemeColor(theme) {
    const state = collectThemeColorState();
    if (!state) return;
    if (themePref === 'system') {
      for (const entry of [...state.entries, ...state.schemeMetas]) {
        if (entry.content !== null && entry.meta.getAttribute('content') !== entry.content) {
          entry.meta.setAttribute('content', entry.content);
        }
      }
      return;
    }
    const color = state.colors[theme] || state.colors.light;
    for (const entry of state.entries) {
      if (entry.meta.getAttribute('content') !== color) entry.meta.setAttribute('content', color);
    }
    for (const entry of state.schemeMetas) {
      if (entry.meta.getAttribute('content') !== theme) entry.meta.setAttribute('content', theme);
    }
  }

  const initialLang = (root.getAttribute('lang') || '').toLowerCase();
  const isEnglish = () => {
    const lang = (root.getAttribute('lang') || '').toLowerCase();
    const readerLocale = root.dataset.readerLocale;
    if (readerLocale === 'en' || readerLocale === 'zh') return readerLocale === 'en';
    const locale = root.dataset.locale;
    if (locale === 'en' || locale === 'zh') return locale === 'en';
    // A page-local script (such as the docs hub) may already have set lang.
    if (lang && initialLang && lang !== initialLang) return lang.startsWith('en');
    // Before site-flow (deferred) updates root lang/locale, derive the target
    // language from the decoded hash target so early settings UI matches.
    const hash = location.hash || '';
    if (hash) {
      let id = hash.slice(1);
      try { id = decodeURIComponent(id); } catch {}
      const target = id ? document.getElementById(id) : null;
      const targetLang = target?.closest?.('[lang]')?.getAttribute('lang') || '';
      if (targetLang) return targetLang.toLowerCase().startsWith('en');
    }
    if (lang) return lang.startsWith('en');
    return false;
  };
  const effectiveTheme = () => themePref === 'system' ? (systemDark.matches ? 'dark' : 'light') : themePref;
  const effectiveMotion = () => motionPref === 'system' ? (systemMotion.matches ? 'reduce' : 'full') : motionPref;

  function applyState() {
    const theme = effectiveTheme();
    const motion = effectiveMotion();
    if (root.dataset.theme !== theme) root.dataset.theme = theme;
    if (root.dataset.motion !== motion) root.dataset.motion = motion;
    syncThemeColor(theme);
  }

  const copy = {
    zh: {
      open: '打开显示与动效设置',
      title: '显示与动效',
      close: '关闭设置',
      theme: '主题',
      motion: '动效',
      themeOptions: { system: '跟随系统', light: '浅色', dark: '深色' },
      motionOptions: { system: '跟随系统', reduce: '减少动效', full: '完整动效' },
      note: '设置仅保存在当前浏览器。',
      toggleToDark: '切换到深色模式',
      toggleToLight: '切换到浅色模式'
    },
    en: {
      open: 'Open display and motion settings',
      title: 'Display and motion',
      close: 'Close settings',
      theme: 'Theme',
      motion: 'Motion',
      themeOptions: { system: 'Follow system', light: 'Light', dark: 'Dark' },
      motionOptions: { system: 'Follow system', reduce: 'Reduce motion', full: 'Full motion' },
      note: 'Saved in this browser only.',
      toggleToDark: 'Switch to dark mode',
      toggleToLight: 'Switch to light mode'
    }
  };

  const triggers = [];
  let panel = null;
  let ui = null;
  let activeTrigger = null;
  let initialized = false;

  function ensurePanel() {
    if (panel) return;
    panel = document.createElement('div');
    panel.id = 'pg-settings-panel';
    panel.className = 'pg-settings-panel';
    panel.hidden = true;
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'false');
    panel.setAttribute('aria-labelledby', 'pg-settings-title');
    panel.setAttribute('aria-describedby', 'pg-settings-note');
    panel.innerHTML =
      '<div class="pg-settings-head">' +
        '<h2 class="pg-settings-title" id="pg-settings-title"></h2>' +
        '<button class="pg-settings-close" type="button" data-settings-close>' +
          '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">' + cross + '</svg>' +
        '</button>' +
      '</div>' +
      '<fieldset class="pg-settings-group">' +
        '<legend data-settings-theme-legend></legend>' +
        '<div class="pg-settings-options">' +
          THEME_VALUES.map(value =>
            '<label class="pg-settings-option"><input type="radio" name="pg-theme" value="' + value + '"><span data-theme-label="' + value + '"></span></label>'
          ).join('') +
        '</div>' +
      '</fieldset>' +
      '<fieldset class="pg-settings-group">' +
        '<legend data-settings-motion-legend></legend>' +
        '<div class="pg-settings-options">' +
          MOTION_VALUES.map(value =>
            '<label class="pg-settings-option"><input type="radio" name="pg-motion" value="' + value + '"><span data-motion-label="' + value + '"></span></label>'
          ).join('') +
        '</div>' +
      '</fieldset>' +
      '<p class="pg-settings-note" id="pg-settings-note"></p>';
    document.body.appendChild(panel);

    const collect = attr => {
      const map = {};
      for (const node of panel.querySelectorAll('[' + attr + ']')) map[node.getAttribute(attr)] = node;
      return map;
    };
    ui = {
      title: panel.querySelector('#pg-settings-title'),
      close: panel.querySelector('[data-settings-close]'),
      note: panel.querySelector('#pg-settings-note'),
      themeLegend: panel.querySelector('[data-settings-theme-legend]'),
      motionLegend: panel.querySelector('[data-settings-motion-legend]'),
      themeLabels: collect('data-theme-label'),
      motionLabels: collect('data-motion-label'),
      themeInputs: Array.from(panel.querySelectorAll('input[name="pg-theme"]')),
      motionInputs: Array.from(panel.querySelectorAll('input[name="pg-motion"]'))
    };

    panel.addEventListener('change', event => {
      const input = event.target;
      if (!(input instanceof HTMLInputElement) || input.type !== 'radio') return;
      if (input.name === 'pg-theme') {
        themePref = validTheme(input.value);
        store(THEME_KEY, themePref);
        sync();
      } else if (input.name === 'pg-motion') {
        motionPref = validMotion(input.value);
        store(MOTION_KEY, motionPref);
        sync();
      }
    });
    panel.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target : null;
      if (!target) return;
      if (target.closest('[data-settings-close]')) {
        event.preventDefault();
        closePanel(true);
      }
    });
  }

  function positionPanel(trigger) {
    if (!panel || !trigger) return;
    const rect = trigger.getBoundingClientRect();
    const box = panel.getBoundingClientRect();
    const gap = 8;
    const margin = 8;
    let top = rect.bottom + gap;
    if (top + box.height > innerHeight - margin) top = Math.max(margin, rect.top - box.height - gap);
    let left = rect.right - box.width;
    left = Math.min(Math.max(margin, left), Math.max(margin, innerWidth - box.width - margin));
    panel.style.top = Math.round(top) + 'px';
    panel.style.left = Math.round(left) + 'px';
  }

  function openPanel(trigger) {
    if (!panel || !trigger) return;
    if (activeTrigger && activeTrigger !== trigger) activeTrigger.setAttribute('aria-expanded', 'false');
    activeTrigger = trigger;
    panel.hidden = false;
    trigger.setAttribute('aria-expanded', 'true');
    positionPanel(trigger);
    sync();
    const checked = panel.querySelector('input[name="pg-theme"]:checked') || panel.querySelector('input');
    if (checked) checked.focus();
  }

  function closePanel(restoreFocus) {
    if (!panel || panel.hidden) return;
    panel.hidden = true;
    const trigger = activeTrigger;
    activeTrigger = null;
    if (trigger) {
      trigger.setAttribute('aria-expanded', 'false');
      if (restoreFocus) trigger.focus();
    }
  }

  function togglePanel(trigger) {
    if (panel && !panel.hidden && activeTrigger === trigger) closePanel(true);
    else openPanel(trigger);
  }

  function panelFocusables() {
    if (!panel) return [];
    const selector = 'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';
    const items = Array.from(panel.querySelectorAll(selector)).filter(el => !el.hidden && el.getClientRects().length);
    const radioGroups = new Map();
    for (const el of items) {
      if (el instanceof HTMLInputElement && el.type === 'radio' && el.name) {
        const group = radioGroups.get(el.name) || [];
        group.push(el);
        radioGroups.set(el.name, group);
      }
    }
    return items.filter(el => {
      if (!(el instanceof HTMLInputElement) || el.type !== 'radio' || !el.name) return true;
      const group = radioGroups.get(el.name) || [];
      return el.checked || (!group.some(radio => radio.checked) && group[0] === el);
    });
  }

  function sync() {
    applyState();
    const theme = effectiveTheme();
    const english = isEnglish();
    const t = english ? copy.en : copy.zh;
    const darker = theme === 'light';
    const toggleLabel = darker ? t.toggleToDark : t.toggleToLight;

    for (const button of document.querySelectorAll('[data-theme-toggle]')) {
      button.hidden = false;
      button.title = toggleLabel;
      button.setAttribute('aria-label', toggleLabel);
      button.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" aria-hidden="true">' + (darker ? moon : sun) + '</svg>';
    }

    for (const trigger of triggers) {
      trigger.title = t.open;
      trigger.setAttribute('aria-label', t.open);
    }

    if (!panel || !ui) return;
    ui.title.textContent = t.title;
    ui.close.setAttribute('aria-label', t.close);
    ui.close.title = t.close;
    ui.note.textContent = t.note;
    ui.themeLegend.textContent = t.theme;
    ui.motionLegend.textContent = t.motion;
    for (const value of THEME_VALUES) ui.themeLabels[value].textContent = t.themeOptions[value];
    for (const value of MOTION_VALUES) ui.motionLabels[value].textContent = t.motionOptions[value];
    for (const input of ui.themeInputs) input.checked = input.value === themePref;
    for (const input of ui.motionInputs) input.checked = input.value === motionPref;
    if (!panel.hidden && activeTrigger) positionPanel(activeTrigger);
  }

  function init() {
    if (initialized) return;
    initialized = true;
    const toolSets = Array.from(document.querySelectorAll('.pg-tools'));
    if (toolSets.length) {
      ensurePanel();
      for (const tools of toolSets) {
        if (tools.querySelector('[data-settings-toggle]')) continue;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'pg-settings-toggle';
        button.setAttribute('data-settings-toggle', '');
        button.setAttribute('aria-haspopup', 'dialog');
        button.setAttribute('aria-expanded', 'false');
        button.setAttribute('aria-controls', 'pg-settings-panel');
        button.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + sliders + '</svg>';
        const themeToggle = tools.querySelector('[data-theme-toggle]');
        if (themeToggle) tools.insertBefore(button, themeToggle.nextSibling);
        else tools.insertBefore(button, tools.firstChild);
        triggers.push(button);
      }
    }

    document.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target : null;
      if (!target) return;
      const settingsButton = target.closest('[data-settings-toggle]');
      if (settingsButton) {
        togglePanel(settingsButton);
        return;
      }
      if (panel && !panel.hidden && !panel.contains(target)) {
        closePanel(panel.contains(document.activeElement));
      }
      const themeButton = target.closest('[data-theme-toggle]');
      if (themeButton) {
        themePref = effectiveTheme() === 'dark' ? 'light' : 'dark';
        store(THEME_KEY, themePref);
        sync();
      }
    });

    document.addEventListener('keydown', event => {
      if (event.key === 'Tab' && panel && !panel.hidden) {
        const items = panelFocusables();
        if (items.length) {
          const first = items[0];
          const last = items[items.length - 1];
          const active = document.activeElement;
          const outside = !panel.contains(active);
          if (event.shiftKey) {
            if (outside || active === first) {
              event.preventDefault();
              last.focus();
            }
          } else if (outside || active === last) {
            event.preventDefault();
            first.focus();
          }
        }
      }
      if (event.key === 'Escape' && panel && !panel.hidden) {
        event.preventDefault();
        closePanel(true);
      }
    });

    document.addEventListener('focusin', event => {
      if (!panel || panel.hidden) return;
      const target = event.target;
      if (panel.contains(target) || target === activeTrigger) return;
      closePanel(false);
    });

    addEventListener('resize', () => {
      if (panel && !panel.hidden && activeTrigger) positionPanel(activeTrigger);
    });
    addEventListener('scroll', () => {
      if (panel && !panel.hidden && activeTrigger) positionPanel(activeTrigger);
    }, true);

    sync();
  }

  applyState();
  sync();

  // Initialize as soon as the DOM is parsed (before deferred site-flow) so
  // the panel and toggles have the same state before and after DCL.
  function start() {
    if (document.readyState === 'loading') return;
    document.removeEventListener('readystatechange', start);
    document.removeEventListener('DOMContentLoaded', start);
    init();
  }
  if (document.readyState === 'loading') {
    document.addEventListener('readystatechange', start);
    document.addEventListener('DOMContentLoaded', start, {once: true});
  } else {
    start();
  }

  systemDark.addEventListener('change', sync);
  systemMotion.addEventListener('change', sync);
  new MutationObserver(sync).observe(root, {attributeFilter: ['lang', 'data-locale', 'data-reader-locale']});

  addEventListener('storage', event => {
    try {
      if (event.storageArea && event.storageArea !== localStorage) return;
    } catch {}
    let changed = false;
    if (event.key === THEME_KEY || event.key === null) {
      themePref = validTheme(event.key === null ? read(THEME_KEY) : event.newValue);
      changed = true;
    }
    if (event.key === MOTION_KEY || event.key === null) {
      motionPref = validMotion(event.key === null ? read(MOTION_KEY) : event.newValue);
      changed = true;
    }
    if (changed) sync();
  });

  addEventListener('pageshow', event => {
    if (!event.persisted) return;
    themePref = validTheme(read(THEME_KEY));
    motionPref = validMotion(read(MOTION_KEY));
    sync();
  });

  api.sync = sync;
  api.ready = true;
})();
