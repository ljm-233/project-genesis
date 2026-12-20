/* SPDX-License-Identifier: AGPL-3.0-only */
/* V7.2.2 findings page: progressive-enhancement ARIA tabs.
   Without JavaScript all panels remain visible; with JavaScript the tablist
   appears, inactive panels are hidden, and arrow/Home/End keys move selection. */
(() => {
  const root = document.documentElement;
  if (root.dataset.v722Tabs === 'ready') return;
  root.dataset.v722Tabs = 'ready';

  for (const tabs of document.querySelectorAll('[data-tabs]')) {
    const tablist = tabs.querySelector(':scope > .v722-tablist');
    const buttons = tablist ? [...tablist.querySelectorAll(':scope > [role="tab"]')] : [];
    const panels = [...tabs.querySelectorAll(':scope > [role="tabpanel"]')];
    if (!buttons.length || !panels.length) continue;
    const status = tabs.querySelector('[data-tab-status]');

    const activate = (button, { focus = false, announce = false } = {}) => {
      const panelId = button.getAttribute('aria-controls');
      for (const item of buttons) {
        const selected = item === button;
        item.setAttribute('aria-selected', selected ? 'true' : 'false');
        item.tabIndex = selected ? 0 : -1;
      }
      for (const panel of panels) {
        const active = panel.id === panelId;
        panel.classList.toggle('is-active', active);
        if (active) panel.removeAttribute('hidden');
        else panel.setAttribute('hidden', '');
      }
      if (announce && status) status.textContent = button.dataset.status || '';
      if (focus) button.focus();
    };

    tabs.classList.add('is-ready');
    const initial = buttons.find(button => button.getAttribute('aria-selected') === 'true') || buttons[0];
    activate(initial);

    buttons.forEach((button, index) => {
      button.addEventListener('click', () => activate(button, { announce: true }));
      button.addEventListener('keydown', event => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
        event.preventDefault();
        let next = button;
        if (event.key === 'Home') next = buttons[0];
        else if (event.key === 'End') next = buttons[buttons.length - 1];
        else if (event.key === 'ArrowLeft') next = buttons[(index - 1 + buttons.length) % buttons.length];
        else next = buttons[(index + 1) % buttons.length];
        activate(next, { focus: true, announce: true });
      });
    });
  }
})();
