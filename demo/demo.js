/* SPDX-License-Identifier: AGPL-3.0-only */
"use strict";

(() => {
  const svgNS = "http://www.w3.org/2000/svg";
  const translations = {
    zh: {
      step: n => n === 0 ? "第 0 步（当前帧）" : "第 " + n + " 步",
      reference: "匀速参考",
      drift: "示意漂移",
      separation: "与参考相差",
      current: "当前帧 · t = 0 s",
    },
    en: {
      step: n => n === 0 ? "Step 0 (current frame)" : "Step " + n,
      reference: "Constant-velocity reference",
      drift: "Illustrative drift",
      separation: "Distance from reference",
      current: "Current frame · t = 0 s",
    },
  };

  // Analytic example only, not a model or an experiment artifact.
  const observed = [{ x: 1.2, y: 1.65 }, { x: 2, y: 2 }];
  const origin = observed[1];
  const velocity = { x: 0.8, y: 0.35 };
  const multipliers = [1, 0.8, 0.6, 0.4, 0.2];
  const reference = Array.from({ length: 6 }, (_, i) => ({
    x: origin.x + velocity.x * i, y: origin.y + velocity.y * i,
  }));
  let driftTime = 0;
  const drift = [origin, ...multipliers.map(scale => {
    driftTime += scale;
    return { x: origin.x + velocity.x * driftTime, y: origin.y + velocity.y * driftTime };
  })];
  const units = 42;
  const px = x => 48 + x * units;
  const py = y => 277 - y * units;
  const coordinates = points => points.map(p => px(p.x) + "," + py(p.y)).join(" ");
  const fixed = n => n.toFixed(2);
  const position = p => "(" + fixed(p.x) + ", " + fixed(p.y) + ") m";

  function element(tag, attributes = {}, value) {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, val] of Object.entries(attributes)) node.setAttribute(key, val);
    if (value !== undefined) node.textContent = value;
    return node;
  }

  function drawGrid(group) {
    for (let x = 0; x <= 8; x++) {
      group.append(element("line", {x1:px(x), y1:py(0), x2:px(x), y2:py(6), class:x === 0 ? "axis" : "gridline"}));
      group.append(element("text", {x:px(x), y:292, "text-anchor":"middle", class:"tick-label"}, x));
    }
    for (let y = 0; y <= 6; y++) {
      group.append(element("line", {x1:px(0), y1:py(y), x2:px(8), y2:py(y), class:y === 0 ? "axis" : "gridline"}));
      group.append(element("text", {x:38, y:py(y)+4, "text-anchor":"end", class:"tick-label"}, y));
    }
    group.append(element("text", {x:384, y:311, "text-anchor":"end", class:"axis-label"}, "x (m)"));
    group.append(element("text", {x:12, y:15, class:"axis-label"}, "y (m)"));
  }

  function mark(point, className, radius) {
    return element("circle", {cx:px(point.x), cy:py(point.y), r:radius, class:className});
  }

  function stroke(points, className) {
    return element("polyline", {points:coordinates(points), class:className});
  }

  function activate(section) {
    const lang = section.lang === "en" ? "en" : "zh";
    const words = translations[lang];
    const range = section.querySelector("[data-range]");
    const toggle = section.querySelector("[data-compare]");
    const back = section.querySelector('[data-step="-1"]');
    const forward = section.querySelector('[data-step="1"]');
    const panel = section.querySelector("[data-panel]");
    const grid = section.querySelector(".demo-grid");
    const paths = section.querySelector(".demo-paths");
    const time = section.querySelector("[data-time]");
    const readout = section.querySelector("[data-readout]");
    const legend = section.querySelector("[data-drift-legend]");
    drawGrid(grid);

    function render() {
      const i = range.valueAsNumber;
      const comparison = toggle.checked;
      range.setAttribute("aria-valuetext", words.step(i));
      back.disabled = i === 0;
      forward.disabled = i === 5;
      if (i === 0 && document.activeElement === back) forward.focus();
      if (i === 5 && document.activeElement === forward) back.focus();
      time.textContent = "t = " + (i > 0 ? "+" : "") + i + " s";
      legend.hidden = !comparison;

      paths.replaceChildren(stroke(observed, "past"));
      if (i > 0) {
        paths.append(stroke(reference.slice(0, i + 1), "baseline"));
        if (comparison) paths.append(stroke(drift.slice(0, i + 1), "drift"));
        paths.append(mark(reference[i], "base-marker", 6));
        if (comparison && i > 1) paths.append(mark(drift[i], "drift-marker", 5));
      }
      paths.append(...observed.map(p => mark(p, "p", 4.5)));

      const summary = document.createElement("strong");
      const baseRow = document.createElement("span");
      summary.textContent = i === 0 ? words.current : words.step(i) + " · " + time.textContent;
      baseRow.textContent = words.reference + ": " + position(reference[i]);
      readout.replaceChildren(summary, baseRow);
      if (comparison) {
        const delta = Math.hypot(reference[i].x - drift[i].x, reference[i].y - drift[i].y);
        const driftRow = document.createElement("span");
        driftRow.textContent = words.drift + ": " + position(drift[i]) + " · " + words.separation + ": " + fixed(delta) + " m";
        readout.append(driftRow);
      }
    }

    range.addEventListener("input", render);
    toggle.addEventListener("change", render);
    [back, forward].forEach(button => button.addEventListener("click", () => {
      const value = range.valueAsNumber + Number(button.dataset.step);
      range.value = String(Math.min(5, Math.max(0, value)));
      render();
    }));
    render();
    panel.hidden = false;
  }

  document.querySelectorAll("[data-demo]").forEach(activate);
})();
