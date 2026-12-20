/* SPDX-License-Identifier: AGPL-3.0-only */
/* V7.2.1 interactive results: bilingual, offline, dependency-free. */
(() => {
  'use strict';

  const data = window.GENESIS_V721_DATA;
  const roots = Array.from(document.querySelectorAll('[data-results-root]'));
  if (!Array.isArray(data) || data.length === 0 || roots.length === 0) return;

  const STEPS = [1, 2, 3, 4, 5, 6, 7, 8];
  const NOISE_KEYS = ['clean', 'noisy', 'noise_72101', 'noise_72102', 'noise_72103', 'constant_003'];

  const copy = {
    zh: {
      label: {
        A: '原生', U: '仅截断更新输入', P: '仅截断残差起点', C: '两处截断',
        N: '只删除负值', G: '只去掉高于 1 的部分', Q: '靠近编码关系', J: '远离编码关系'
      },
      direction: { recurrent: '循环更新', residual: '残差起点', undetermined: '未定' },
      metric: ['双对率', '慢球命中率', '快球命中率', '总覆盖率', '慢球覆盖率', '快球覆盖率'],
      speed: { 1: '慢球', 2: '快球' },
      svgLabel: '各组自主推演的八步指标',
      headline: (h, metric, den) => `H${h} · ${metric}\u3000每组分母 ${den}`,
      tableHead: ['实验组', '计数', '比率', '相对 A'],
      tableCaption: (h, metric, group) => `H${h} · ${metric} · ${group}`,
      voteHead: ['种子', 'A', 'U', 'P', 'C', '交互量', '方向'],
      voteCaption: '预注册判定表 · 固定清晰 H6',
      noiseHead: ['种子', '清晰', '715', '72101', '72102', '72103', '常量 +0.03'],
      noiseTotal: '合计',
      noiseCaption: (speed, horizon) => `复验噪声表 · 原生 A · ${speed} · ${horizon}`,
      strong: '强交互',
      higher: '高于同种子清晰组',
      lower: '低于同种子清晰组'
    },
    en: {
      label: {
        A: 'Native', U: 'Clip update input only', P: 'Clip residual start only', C: 'Clip both',
        N: 'Drop negative values only', G: 'Drop values above 1 only',
        Q: 'Near encoding relation', J: 'Far from encoding relation'
      },
      direction: { recurrent: 'Recurrent update', residual: 'Residual start', undetermined: 'Undetermined' },
      metric: ['Pair-hit rate', 'Slow-ball hit rate', 'Fast-ball hit rate', 'Total coverage', 'Slow-ball coverage', 'Fast-ball coverage'],
      speed: { 1: 'Slow balls', 2: 'Fast balls' },
      svgLabel: 'Eight-step metric for each arm under autonomous rollout',
      headline: (h, metric, den) => `H${h} · ${metric} · denominator ${den} per arm`,
      tableHead: ['Group', 'Count', 'Rate', 'vs A'],
      tableCaption: (h, metric, group) => `H${h} · ${metric} · ${group}`,
      voteHead: ['Seed', 'A', 'U', 'P', 'C', 'Interaction', 'Direction'],
      voteCaption: 'Preregistered verdict table · fixed clean H6',
      noiseHead: ['Seed', 'Clean', '715', '72101', '72102', '72103', 'Constant +0.03'],
      noiseTotal: 'Total',
      noiseCaption: (speed, horizon) => `Noise replication table · native A · ${speed} · ${horizon}`,
      strong: 'strong interaction',
      higher: 'higher than clean for the same seed',
      lower: 'lower than clean for the same seed'
    }
  };

  // Shared state keeps selections and language editions in step.
  const state = {
    scene: 'clean',
    seed: '0',
    metric: 0,
    group: 'AUPC',
    horizon: 6,
    ns: '1',
    nt: '8'
  };

  const esc = value => String(value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
  const sign = n => n > 0 ? `+${n}` : String(n);
  const rowsForSeed = seed => seed === 0 ? data : [data[seed - 1]];
  const sumCount = (rows, scene, arm, step, metric) =>
    rows.reduce((total, record) => total + record[scene][arm][step - 1][metric], 0);

  function normalizeState() {
    if (!['clean', 'noisy'].includes(state.scene)) state.scene = 'clean';
    if (state.scene === 'noisy' && state.group === 'ANGC') state.group = 'AUPC';
    if (!['AUPC', 'ANGC', 'AQJ'].includes(state.group)) state.group = 'AUPC';
    if (![0, 1, 2, 3, 4, 5].includes(state.metric)) state.metric = 0;
    if (!STEPS.includes(state.horizon)) state.horizon = 6;
    if (!['0', '1', '2', '3', '4', '5'].includes(String(state.seed))) state.seed = '0';
    if (!['1', '2'].includes(String(state.ns))) state.ns = '1';
    if (!['6', '8'].includes(String(state.nt))) state.nt = '8';
  }

  function copyFor(root) {
    return (root.lang || '').toLowerCase().startsWith('en') ? copy.en : copy.zh;
  }

  function setupRoot(root) {
    const ui = {
      root,
      copy: copyFor(root),
      scene: root.querySelector('[data-control="scene"]'),
      seed: root.querySelector('[data-control="seed"]'),
      metric: root.querySelector('[data-control="metric"]'),
      group: root.querySelector('[data-control="group"]'),
      ns: root.querySelector('[data-control="ns"]'),
      nt: root.querySelector('[data-control="nt"]'),
      headline: root.querySelector('[data-role="headline"]'),
      plot: root.querySelector('[data-role="plot"]'),
      horizons: root.querySelector('[data-role="horizons"]'),
      table: root.querySelector('[data-role="table"]'),
      vote: root.querySelector('[data-role="vote"]'),
      ntable: root.querySelector('[data-role="ntable"]')
    };

    // Build horizon buttons once so focus survives repeated renders.
    if (ui.horizons) {
      ui.horizons.innerHTML = STEPS.map(step =>
        `<button type="button" data-h="${step}" aria-pressed="false">H${step}</button>`
      ).join('');
    }

    root.addEventListener('change', event => {
      const target = event.target instanceof Element ? event.target : null;
      const select = target?.closest('select[data-control]');
      if (!select || !root.contains(select)) return;
      const control = select.dataset.control;
      if (control === 'scene') state.scene = select.value;
      else if (control === 'seed') state.seed = select.value;
      else if (control === 'metric') state.metric = Number(select.value);
      else if (control === 'group') state.group = select.value;
      else if (control === 'ns') state.ns = select.value;
      else if (control === 'nt') state.nt = select.value;
      render();
    });

    root.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target : null;
      const button = target?.closest('button[data-h]');
      if (!button || !root.contains(button)) return;
      state.horizon = Number(button.dataset.h);
      render();
    });

    return ui;
  }

  const views = roots.map(setupRoot);

  function setSelect(select, value) {
    if (select && select.value !== String(value)) select.value = String(value);
  }

  function syncControls(ui) {
    setSelect(ui.scene, state.scene);
    setSelect(ui.seed, state.seed);
    setSelect(ui.metric, state.metric);
    setSelect(ui.group, state.group);
    setSelect(ui.ns, state.ns);
    setSelect(ui.nt, state.nt);

    if (ui.group) {
      const angc = Array.from(ui.group.options).find(option => option.value === 'ANGC');
      if (angc) angc.disabled = state.scene === 'noisy';
    }
    if (ui.horizons) {
      ui.horizons.querySelectorAll('button[data-h]').forEach(button => {
        button.setAttribute('aria-pressed', String(Number(button.dataset.h) === state.horizon));
      });
    }
  }

  function renderChart(ui) {
    if (!ui.plot) return;
    const rows = rowsForSeed(Number(state.seed));
    const metric = state.metric;
    const den = rows.length * (metric === 3 ? 600 : 300);
    const arms = Array.from(state.group);
    const count = (arm, step) => sumCount(rows, state.scene, arm, step, metric);
    const x = step => 55 + 90 * (step - 1);
    const y = (arm, step) => 232 - 210 * count(arm, step) / den;

    let svg = `<svg viewBox="0 0 730 262" role="img" aria-label="${esc(ui.copy.svgLabel)}">`;
    for (const k of [0, 25, 50, 75, 100]) {
      const y0 = 232 - k * 2.1;
      svg += `<line class="results-grid-line" x1="55" y1="${y0}" x2="685" y2="${y0}"></line>`;
      svg += `<text class="results-axis-text" x="45" y="${y0 + 5}" text-anchor="end">${k}%</text>`;
    }
    svg += `<line class="results-horizon-line" x1="${x(state.horizon)}" y1="10" x2="${x(state.horizon)}" y2="237"></line>`;
    for (const step of STEPS) {
      svg += `<text class="results-axis-text" x="${x(step)}" y="256" text-anchor="middle">H${step}</text>`;
    }
    arms.forEach((arm, index) => {
      const seriesClass = `results-series-${Math.min(index + 1, 4)}`;
      const points = STEPS.map(step => `${x(step)},${y(arm, step)}`).join(' ');
      svg += `<polyline class="results-line ${seriesClass}" points="${points}"></polyline>`;
      for (const step of STEPS) {
        const radius = step === state.horizon ? 6 : 3.6;
        svg += `<circle class="results-dot ${seriesClass}" cx="${x(step)}" cy="${y(arm, step)}" r="${radius}">` +
          `<title>${esc(arm)} H${step} ${count(arm, step)} / ${den}</title></circle>`;
      }
    });
    svg += '</svg>';
    ui.plot.innerHTML = svg;

    if (ui.headline) {
      ui.headline.textContent = ui.copy.headline(
        state.horizon,
        ui.copy.metric[state.metric],
        den
      );
    }
  }

  function renderCurrentTable(ui) {
    if (!ui.table) return;
    const rows = rowsForSeed(Number(state.seed));
    const metric = state.metric;
    const den = rows.length * (metric === 3 ? 600 : 300);
    const arms = Array.from(state.group);
    const count = arm => sumCount(rows, state.scene, arm, state.horizon, metric);
    const base = count('A');
    const groupLabel = ui.group?.selectedOptions[0]?.textContent || state.group;

    const head = ui.copy.tableHead
      .map(label => `<th scope="col">${esc(label)}</th>`)
      .join('');
    const body = arms.map((arm, index) => {
      const value = count(arm);
      const rate = (value * 100 / den).toFixed(2) + '%';
      const delta = sign(value - base);
      const seriesClass = `results-series-${Math.min(index + 1, 4)}`;
      return `<tr>` +
        `<th scope="row"><span class="results-arm-cell">` +
          `<span class="results-swatch ${seriesClass}" aria-hidden="true"></span>` +
          `<span>${esc(arm)} ${esc(ui.copy.label[arm] || '')}</span>` +
        `</span></th>` +
        `<td>${value}</td><td>${rate}</td><td>${delta}</td>` +
      `</tr>`;
    }).join('');

    const caption = ui.copy.tableCaption(state.horizon, ui.copy.metric[metric], groupLabel);
    ui.table.innerHTML = `<table class="results-table">` +
      `<caption class="results-sr">${esc(caption)}</caption>` +
      `<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function verdictDirection(a, u, p, c, words) {
    if (a - c >= 15 && a >= u && p >= c && p - u >= 15) return words.recurrent;
    if (a - c >= 15 && a >= p && u >= c && u - p >= 15) return words.residual;
    return words.undetermined;
  }

  function renderVote(ui) {
    if (!ui.vote) return;
    const words = ui.copy;
    const head = words.voteHead
      .map(label => `<th scope="col">${esc(label)}</th>`)
      .join('');
    const body = data.map((record, index) => {
      const [a, u, p, c] = Array.from('AUPC', arm => record.clean[arm][5][0]);
      const interaction = c - u - p + a;
      const strong = Math.abs(interaction) >= 15;
      const display = sign(interaction) + (strong
        ? `<span class="results-strong-dot" aria-hidden="true"> ●</span>` +
          `<span class="results-sr"> (${esc(words.strong)})</span>`
        : '');
      return `<tr>` +
        `<th scope="row">${index + 1}</th>` +
        `<td>${a}</td><td>${u}</td><td>${p}</td><td>${c}</td>` +
        `<td>${display}</td>` +
        `<td>${esc(verdictDirection(a, u, p, c, words.direction))}</td>` +
      `</tr>`;
    }).join('');
    ui.vote.innerHTML = `<table class="results-table">` +
      `<caption class="results-sr">${esc(words.voteCaption)}</caption>` +
      `<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function renderNoise(ui) {
    if (!ui.ntable) return;
    const words = ui.copy;
    const metric = Number(state.ns);
    const step = Number(state.nt);
    const stepIndex = step - 1;
    const speedLabel = words.speed[metric] || '';
    const head = words.noiseHead
      .map(label => `<th scope="col">${esc(label)}</th>`)
      .join('');

    const body = [1, 2, 3, 4, 5, 0].map(seed => {
      const rows = rowsForSeed(seed);
      const values = NOISE_KEYS.map(key =>
        rows.reduce((total, record) => total + record[key].A[stepIndex][metric], 0));
      const clean = values[0];
      const cells = values.map(value => {
        const higher = value > clean;
        const lower = value < clean;
        const className = higher ? 'results-higher' : lower ? 'results-lower' : 'results-neutral';
        const sr = higher ? ` (${esc(words.higher)})` : lower ? ` (${esc(words.lower)})` : '';
        return `<td><span class="${className}">${value}${sr ? `<span class="results-sr">${sr}</span>` : ''}</span></td>`;
      }).join('');
      const label = seed || words.noiseTotal;
      return `<tr><th scope="row">${esc(label)}</th>${cells}</tr>`;
    }).join('');

    const caption = words.noiseCaption(speedLabel, `H${step}`);
    ui.ntable.innerHTML = `<table class="results-table">` +
      `<caption class="results-sr">${esc(caption)}</caption>` +
      `<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function render() {
    normalizeState();
    views.forEach(ui => {
      syncControls(ui);
      renderChart(ui);
      renderCurrentTable(ui);
      renderVote(ui);
      renderNoise(ui);
    });
  }

  render();
})();
