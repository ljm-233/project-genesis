/* SPDX-License-Identifier: AGPL-3.0-only */
"use strict";

(() => {
  const svgNS = "http://www.w3.org/2000/svg";
  const translations = {
    zh: {
      step: n => n === 0 ? "第 0 步（当前帧）" : "第 " + n + " 步",
      progress: n => n === 0 ? "第 0 / 5 步 · 当前帧" : "第 " + n + " / 5 步",
      states: {ready: "就绪", playing: "播放中", paused: "已暂停", complete: "演示完成"},
      reference: "匀速参考",
      drift: "示意漂移",
      separation: "与参考相差",
      current: "当前帧 · t = 0 s",
      play: "播放", pause: "暂停", replay: "重播",
    },
    en: {
      step: n => n === 0 ? "Step 0 (current frame)" : "Step " + n,
      progress: n => n === 0 ? "Step 0 of 5 · current frame" : "Step " + n + " of 5",
      states: {ready: "Ready", playing: "Playing", paused: "Paused", complete: "Complete"},
      reference: "Constant-velocity reference",
      drift: "Illustrative drift",
      separation: "Distance from reference",
      current: "Current frame · t = 0 s",
      play: "Play", pause: "Pause", replay: "Replay",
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
  const setText = (node, text) => {if (node.textContent !== text) node.textContent = text;};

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

  const PLAYBACK_MS_PER_STEP = 720;
  const root = document.documentElement;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  // Follow the site motion policy: an explicit data-motion setting wins over the OS preference.
  const prefersReduce = () => {
    const setting = root.dataset.motion || document.body?.dataset.motion || "";
    if (setting === "full") return false;
    if (setting === "reduce") return true;
    return reduce.matches;
  };
  const sections = [...document.querySelectorAll("[data-demo]")];
  let locale, step, comparison, progress;
  let paused = false;
  let frame = null;
  let started = 0;
  let startingProgress = 0;
  const controls = sections.map(activate);
  const current = () => controls.find(panel => panel.lang === locale);
  const clamp = n => Math.min(5, Math.max(0, n));

  function readURL() {
    const params = new URLSearchParams(location.search);
    locale = /-en$/.test(location.hash) ? "en" : "zh";
    step = /^[0-5]$/.test(params.get("step") || "") ? Number(params.get("step")) : 0;
    progress = step;
    paused = false;
    comparison = params.get("compare") !== "0";
    document.documentElement.lang = locale === "en" ? "en" : "zh-CN";
    document.documentElement.dataset.locale = locale;
  }

  function saveURL() {
    const next = new URL(location.href);
    next.searchParams.set("step", String(step));
    next.searchParams.set("compare", comparison ? "1" : "0");
    if (!next.hash) next.hash = "demo-" + locale;
    if (next.href !== location.href) {
      history.replaceState(history.state, "", next);
      window.dispatchEvent(new Event("genesis:lab-progress"));
    }
  }

  function paint() {
    // Keep the inactive language panel synchronized so a later switch never
    // exposes a stale step, comparison, or transport state.
    for (const panel of controls) {
      panel.render(step, comparison, frame !== null);
      panel.draw(progress, comparison);
    }
  }

  function seek(value) {
    stop(false);
    step = clamp(Math.round(value));
    progress = step;
    paused = false;
    saveURL();
    paint();
  }

  function stop(renderAfter = true) {
    if (frame === null) return;
    cancelAnimationFrame(frame);
    frame = null;
    paused = true;
    progress = step;
    if (renderAfter) paint();
  }

  function tick(now) {
    progress = clamp(startingProgress + (now - started) / PLAYBACK_MS_PER_STEP);
    const reached = Math.floor(progress);
    if (reached !== step) {
      step = reached;
      saveURL();
      for (const panel of controls) panel.render(step, comparison, progress < 5);
    }
    current().draw(progress, comparison);
    frame = progress === 5 ? null : requestAnimationFrame(tick);
    if (frame === null) paint();
  }

  function play(replay) {
    if (replay || step === 5) seek(0);
    else if (frame !== null) { stop(); return; }
    paused = false;
    startingProgress = progress;
    started = performance.now();
    frame = requestAnimationFrame(tick);
    paint();
  }

  function activate(section) {
    const lang = section.lang === "en" ? "en" : "zh";
    const words = translations[lang];
    const range = section.querySelector("[data-range]");
    const toggle = section.querySelector("[data-compare]");
    const back = section.querySelector('[data-step="-1"]');
    const forward = section.querySelector('[data-step="1"]');
    const playButton = section.querySelector("[data-play]");
    const replay = section.querySelector("[data-replay]");
    const checkpoints = [...section.querySelectorAll("[data-checkpoint]")];
    const grid = section.querySelector(".demo-grid");
    const paths = section.querySelector(".demo-paths");
    const time = section.querySelector("[data-time]");
    const readout = section.querySelector("[data-readout]");
    const progressText = section.querySelector("[data-progress-text]");
    const stateLabel = section.querySelector("[data-state-label]");
    const completion = section.querySelector("[data-complete]");
    const legend = section.querySelector("[data-drift-legend]");
    const past = stroke(observed, "past");
    const completedPath = stroke([origin], "baseline");
    const driftPath = stroke([origin], "drift");
    const ball = mark(origin, "base-marker", 6);
    const driftBall = mark(origin, "drift-marker", 4.25);
    const summary = document.createElement("strong");
    const baseRow = document.createElement("span");
    const driftRow = document.createElement("span");
    drawGrid(grid);
    paths.append(stroke(reference, "motion-guide"), past,
      ...observed.map(p => mark(p, "p", 4.5)),
      ...reference.slice(1).map(p => mark(p, "checkpoint", 2.7)),
      completedPath, driftPath, ball, driftBall);
    readout.append(summary, baseRow, driftRow);

    function trace(sequence, route, marker, t) {
      const index = Math.floor(t);
      const from = sequence[index], to = sequence[Math.min(5, index + 1)];
      const fraction = t - index;
      const cursor = {x: from.x + (to.x - from.x) * fraction, y: from.y + (to.y - from.y) * fraction};
      route.setAttribute("points", coordinates([...sequence.slice(0, index + 1), cursor]));
      marker.setAttribute("cx", px(cursor.x));
      marker.setAttribute("cy", py(cursor.y));
    }

    let lastDraw = null;
    function draw(t, compare) {
      const elapsed = prefersReduce() ? Math.floor(t) : t;
      if (lastDraw?.elapsed === elapsed && lastDraw.compare === compare) return;
      lastDraw = {elapsed, compare};
      trace(reference, completedPath, ball, elapsed);
      // The two tracks overlap before step one; the second marker is redundant there.
      const showDrift = compare && elapsed > 1;
      driftBall.style.display = driftPath.style.display = showDrift ? "" : "none";
      if (showDrift) trace(drift, driftPath, driftBall, elapsed);
    }

    function render(i, compare, playing) {
      const stateKey = playing ? "playing" : i === 5 ? "complete" : i === 0 && !paused ? "ready" : "paused";
      range.value = String(i);
      completion.hidden = i !== 5;
      range.setAttribute("aria-valuetext", words.step(i));
      for (const checkpoint of checkpoints) {
        if (Number(checkpoint.dataset.checkpoint) === i) checkpoint.setAttribute("aria-current", "step");
        else checkpoint.removeAttribute("aria-current");
      }
      toggle.checked = compare;
      back.setAttribute("aria-disabled", String(i === 0));
      forward.setAttribute("aria-disabled", String(i === 5));
      setText(playButton, playing ? words.pause : i === 5 ? words.replay : words.play);
      setText(progressText, words.progress(i));
      setText(stateLabel, words.states[stateKey]);
      stateLabel.dataset.state = stateKey;
      const timeText = "t = " + (i > 0 ? "+" : "") + i + " s";
      setText(time, timeText);
      legend.hidden = !compare;
      const stepText = i === 0 ? words.current : words.step(i) + " · " + timeText;
      setText(summary, stepText + " · " + words.states[stateKey]);
      setText(baseRow, words.reference + ": " + position(reference[i]));
      driftRow.hidden = !compare;
      if (compare) {
        const delta = Math.hypot(reference[i].x - drift[i].x, reference[i].y - drift[i].y);
        setText(driftRow, words.drift + ": " + position(drift[i]) + " · " + words.separation + ": " + fixed(delta) + " m");
      }
    }

    range.addEventListener("input", () => {const desired = range.valueAsNumber; seek(desired);});
    toggle.addEventListener("change", () => {comparison = toggle.checked; saveURL(); paint();});
    [back, forward].forEach(button => button.addEventListener("click", () => {
      if (button.getAttribute("aria-disabled") !== "true") seek(step + Number(button.dataset.step));
    }));
    checkpoints.forEach((button, index) => {
      button.addEventListener("click", () => seek(Number(button.dataset.checkpoint)));
      button.addEventListener("keydown", event => {
        const next = event.key === "ArrowLeft" || event.key === "ArrowUp" ? index - 1
          : event.key === "ArrowRight" || event.key === "ArrowDown" ? index + 1
          : event.key === "Home" ? 0
          : event.key === "End" ? checkpoints.length - 1
          : null;
        if (next === null) return;
        event.preventDefault();
        checkpoints[Math.min(checkpoints.length - 1, Math.max(0, next))].focus();
      });
    });
    playButton.addEventListener("click", () => play(false));
    replay.addEventListener("click", () => play(true));
    section.querySelector("[data-panel]").hidden = false;
    return {lang, render, draw};
  }

  function restore() {
    stop(false);
    readURL();
    paint();
  }
  window.addEventListener("hashchange", restore);
  window.addEventListener("popstate", restore);
  reduce.addEventListener("change", paint);
  const motionObserver = new MutationObserver(paint);
  motionObserver.observe(root, {attributes: true, attributeFilter: ["data-motion"]});
  if (document.body) motionObserver.observe(document.body, {attributes: true, attributeFilter: ["data-motion"]});
  document.addEventListener("visibilitychange", () => {if (document.hidden) stop();});
  readURL();
  paint();
})();
