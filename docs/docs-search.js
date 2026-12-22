/* SPDX-License-Identifier: AGPL-3.0-only */
(() => {
  "use strict";

  const DIALOG_ID = "docs-search-dialog";
  const INDEX_URL = "./search-index.json";
  const MAX_RESULTS = 8;
  const DEBOUNCE_MS = 140;

  const STRINGS = {
    zh: {
      dialogLabel: "搜索站内文档",
      placeholder: "搜索标题、章节或关键词",
      close: "关闭搜索",
      clear: "清空搜索",
      loadingIndex: "正在加载搜索索引…",
      noResults: "没有找到匹配的文档。试试更短或不同的关键词。",
      error: "搜索索引加载失败，请重试。",
      retry: "重试",
      resultsLabel: "搜索结果",
      resultCount: total => `找到 ${total} 条结果`,
      truncated: (shown, total) => `显示前 ${shown} 条，共 ${total} 条结果`,
      kinds: {
        section: "章节",
        entry: "文档条目",
        document: "文档",
        chapter: "教材章节",
      },
      sources: {
        hub: "文档中心",
        reader: "阅读器",
        textbook: "教材",
      },
      untitled: "未命名条目",
    },
    en: {
      dialogLabel: "Search site documentation",
      placeholder: "Search titles, sections, or keywords",
      close: "Close search",
      clear: "Clear search",
      loadingIndex: "Loading search index…",
      noResults: "No matching documents. Try a shorter or different keyword.",
      error: "Could not load the search index. Please try again.",
      retry: "Retry",
      resultsLabel: "Search results",
      resultCount: total => `${total} ${total === 1 ? "result" : "results"} found`,
      truncated: (shown, total) =>
        `Showing the first ${shown} of ${total} results`,
      kinds: {
        section: "Section",
        entry: "Doc entry",
        document: "Document",
        chapter: "Textbook chapter",
      },
      sources: {
        hub: "Docs hub",
        reader: "Reader",
        textbook: "Textbook",
      },
      untitled: "Untitled entry",
    },
  };

  function normalizeText(value) {
    return String(value ?? "")
      .toLocaleLowerCase()
      .replace(/\s+/g, " ")
      .trim();
  }

  function splitTerms(query) {
    return normalizeText(query).split(" ").filter(Boolean);
  }

  function escapeRegExp(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function truncateText(text, limit) {
    const clean = String(text ?? "").replace(/\s+/g, " ").trim();
    if (clean.length <= limit) return clean;
    return clean.slice(0, Math.max(0, limit - 1)).trimEnd() + "…";
  }

  function decodeHash() {
    const raw = location.hash.slice(1);
    try {
      return decodeURIComponent(raw);
    } catch {
      return raw;
    }
  }

  function detectLocale() {
    const root = document.documentElement;
    const readerLocale = root.dataset.readerLocale;
    if (readerLocale === "en" || readerLocale === "zh") return readerLocale;
    const hash = decodeHash();
    const target = hash ? document.getElementById(hash) : null;
    const edition = target?.closest?.(".edition");
    if (edition) {
      return edition.classList.contains("edition--en") ||
        (edition.lang || "").toLowerCase().startsWith("en")
        ? "en"
        : "zh";
    }
    if (/^docs-en$/.test(hash) || /-en(?:$|--)/.test(hash)) return "en";
    if (root.dataset.locale === "en" || root.dataset.locale === "zh") {
      return root.dataset.locale;
    }
    if ((root.lang || "").toLowerCase().startsWith("en")) return "en";
    return "zh";
  }

  function countOccurrences(haystack, needle) {
    if (!needle) return 0;
    let count = 0;
    let position = 0;
    while ((position = haystack.indexOf(needle, position)) !== -1) {
      count += 1;
      position += needle.length;
    }
    return count;
  }

  function scoreEntry(entry, terms, rawQuery) {
    const title = normalizeText(entry.title);
    const description = normalizeText(entry.description);
    const body = normalizeText(entry.body);
    const kind = normalizeText(entry.kind);
    const haystack = `${title}\n${description}\n${body}\n${kind}`;
    for (const term of terms) {
      if (!haystack.includes(term)) return 0;
    }
    const phrase = normalizeText(rawQuery);
    let score = 0;
    if (title === phrase) score += 160;
    else if (title.startsWith(phrase)) score += 80;
    if (phrase && title.includes(phrase)) score += 40;
    let titleHits = 0;
    for (const term of terms) {
      const occurrences = countOccurrences(title, term);
      if (occurrences > 0) {
        titleHits += 1;
        score += 26 + Math.min(occurrences - 1, 3) * 4;
        if (title.startsWith(term)) score += 12;
        const bounded = new RegExp(
          `(?:^|[\\s·:：/(（-])${escapeRegExp(term)}(?:$|[\\s·:：/)）-])`
        );
        if (bounded.test(title)) score += 10;
      }
      if (description.includes(term)) score += 6;
      if (body.includes(term)) score += 2;
      if (kind.includes(term)) score += 1;
    }
    if (titleHits === terms.length) score += 35;
    if (title.length > 0 && title.length <= 40) score += 2;
    return score;
  }

  function makeSnippet(entry, terms, limit = 180) {
    const description = String(entry.description || "").replace(/\s+/g, " ").trim();
    const body = String(entry.body || "").replace(/\s+/g, " ").trim();
    const lowerDescription = description.toLocaleLowerCase();
    if (description && terms.some(term => lowerDescription.includes(term))) {
      return truncateText(description, limit);
    }
    const lowerBody = body.toLocaleLowerCase();
    let first = -1;
    for (const term of terms) {
      const position = lowerBody.indexOf(term);
      if (position >= 0 && (first < 0 || position < first)) first = position;
    }
    if (first < 0) return truncateText(description || body, limit);
    const start = Math.max(0, first - 40);
    const end = Math.min(body.length, first + limit - 40);
    let snippet = body.slice(start, end);
    if (start > 0) snippet = "…" + snippet;
    if (end < body.length) snippet += "…";
    return snippet;
  }

  function appendHighlighted(element, text, terms) {
    const activeTerms = [...new Set(terms.filter(Boolean))].sort(
      (left, right) => right.length - left.length
    );
    if (!activeTerms.length || !text) {
      element.textContent = text;
      return;
    }
    const pattern = new RegExp(
      `(${activeTerms.map(escapeRegExp).join("|")})`,
      "gi"
    );
    const parts = String(text).split(pattern);
    for (const part of parts) {
      if (!part) continue;
      if (activeTerms.some(term => part.toLocaleLowerCase() === term)) {
        const mark = document.createElement("mark");
        mark.className = "docs-search-mark";
        mark.textContent = part;
        element.append(mark);
      } else {
        element.append(document.createTextNode(part));
      }
    }
  }

  function init() {
    const dialog = document.getElementById(DIALOG_ID);
    if (!dialog || typeof dialog.showModal !== "function") return;
    const triggers = [...document.querySelectorAll("[data-docs-search-open]")];
    if (!triggers.length) return;

    const input = dialog.querySelector("[data-docs-search-input]");
    const results = dialog.querySelector("#docs-search-results");
    const status = dialog.querySelector("#docs-search-status");
    const retry = dialog.querySelector("[data-docs-search-retry]");
    const clear = dialog.querySelector("[data-docs-search-clear]");
    const closeButton = dialog.querySelector("[data-docs-search-close]");
    const form = dialog.querySelector(".docs-search-form");
    if (!input || !results || !status) return;

    let indexEntries = null;
    let indexPromise = null;
    let fetchController = null;
    let debounceTimer = 0;
    let loadGeneration = 0;
    let lastTrigger = null;

    function currentLocale() {
      const locale = detectLocale();
      return locale === "en" ? "en" : "zh";
    }

    function strings() {
      return STRINGS[currentLocale()];
    }

    function applyLocale() {
      const locale = currentLocale();
      const root = document.documentElement;
      if (root.dataset.docsLocale !== locale) root.dataset.docsLocale = locale;
      const copy = STRINGS[locale];
      input.placeholder = copy.placeholder;
      closeButton?.setAttribute("aria-label", copy.close);
      clear?.setAttribute("aria-label", copy.clear);
      retry?.setAttribute("aria-label", copy.retry);
      results.setAttribute("aria-label", copy.resultsLabel);
      for (const trigger of triggers) {
        trigger.setAttribute("aria-label", copy.dialogLabel);
      }
    }

    function setState(state, message = "") {
      dialog.dataset.state = state;
      dialog.setAttribute("aria-busy", state === "loading" ? "true" : "false");
      status.textContent = message;
      status.dataset.state = state;
      results.hidden = state !== "results";
      if (retry) retry.hidden = state !== "error";
    }

    function resetUi() {
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
      }
      input.value = "";
      results.replaceChildren();
      if (clear) clear.hidden = true;
      setState("idle", "");
    }

    function abortLoad() {
      loadGeneration += 1;
      if (fetchController) {
        try {
          fetchController.abort();
        } catch {
          /* ignore */
        }
        fetchController = null;
      }
      indexPromise = null;
    }

    async function fetchIndex() {
      if (indexEntries) return indexEntries;
      if (indexPromise) return indexPromise;
      const generation = ++loadGeneration;
      const controller = new AbortController();
      fetchController = controller;
      const copy = strings();
      setState("loading", copy.loadingIndex);
      const promise = (async () => {
        const response = await fetch(INDEX_URL, {
          signal: controller.signal,
          credentials: "same-origin",
          cache: "no-cache",
          headers: { Accept: "application/json" },
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        const list = Array.isArray(payload)
          ? payload
          : Array.isArray(payload?.entries)
            ? payload.entries
            : null;
        if (!list) throw new Error("Invalid search index");
        const valid = list.filter(
          entry =>
            entry &&
            typeof entry === "object" &&
            typeof entry.id === "string" &&
            typeof entry.title === "string" &&
            typeof entry.url === "string" &&
            typeof entry.locale === "string" &&
            typeof entry.kind === "string"
        );
        if (!valid.length) throw new Error("Empty search index");
        return valid;
      })();
      indexPromise = promise;
      try {
        const list = await promise;
        if (generation === loadGeneration) indexEntries = list;
        return list;
      } catch (error) {
        if (generation === loadGeneration) indexPromise = null;
        throw error;
      } finally {
        if (fetchController === controller) fetchController = null;
        if (indexPromise === promise) indexPromise = null;
      }
    }

    function resultLinks() {
      return [...dialog.querySelectorAll(".docs-search-result")];
    }

    function readerSectionContext() {
      if (!document.querySelector("main#reader")) return null;
      const hash = decodeHash();
      if (!hash) return "contents";
      const target = document.getElementById(hash);
      return target?.closest?.("article.document") ? hash : "contents";
    }

    function resultHref(entry) {
      const section = readerSectionContext();
      if (section === null) return entry.url;
      let url;
      try {
        url = new URL(entry.url, location.href);
      } catch {
        return entry.url;
      }
      if (!/\/GENESIS_TEXTBOOK\.html$/.test(url.pathname)) return entry.url;
      url.searchParams.set("readerLang", currentLocale());
      url.searchParams.set("readerSection", section);
      return url.pathname + url.search + url.hash;
    }

    function createResultItem(entry, href, terms, copy) {
      const item = document.createElement("li");
      item.className = "docs-search-result-item";
      const link = document.createElement("a");
      link.className = "docs-search-result";
      link.href = href;
      link.dataset.entryId = entry.id;
      link.dataset.locale = entry.locale;
      const top = document.createElement("span");
      top.className = "docs-search-result-top";
      const title = document.createElement("span");
      title.className = "docs-search-result-title";
      appendHighlighted(title, entry.title || copy.untitled, terms);
      const meta = document.createElement("span");
      meta.className = "docs-search-result-meta";
      const kindLabel = copy.kinds[entry.kind] || entry.kind;
      const sourceLabel = copy.sources[entry.source] || entry.source || "";
      meta.textContent = [kindLabel, sourceLabel].filter(Boolean).join(" · ");
      top.append(title, meta);
      link.append(top);
      const descriptionText = makeSnippet(entry, terms);
      if (descriptionText) {
        const description = document.createElement("span");
        description.className = "docs-search-result-description";
        appendHighlighted(description, descriptionText, terms);
        link.append(description);
      }
      item.append(link);
      return item;
    }

    function renderQuery() {
      if (!dialog.open) return;
      const copy = strings();
      const query = input.value;
      const terms = splitTerms(query);
      if (!terms.length) {
        results.replaceChildren();
        setState("idle", "");
        return;
      }
      if (!indexEntries) {
        if (indexPromise) {
          setState("loading", copy.loadingIndex);
          return;
        }
        loadAndMaybeSearch();
        return;
      }
      const locale = currentLocale();
      const scored = [];
      for (const entry of indexEntries) {
        if (entry.locale !== locale) continue;
        const score = scoreEntry(entry, terms, query);
        if (score > 0) scored.push({ entry, score });
      }
      scored.sort((left, right) => {
        if (right.score !== left.score) return right.score - left.score;
        const titleOrder = left.entry.title.localeCompare(
          right.entry.title,
          locale
        );
        if (titleOrder !== 0) return titleOrder;
        return left.entry.id.localeCompare(right.entry.id);
      });
      // Some index entries describe the same page or section from different
      // sources. Keep the best-ranked entry per destination before the limit.
      const destinations = new Set();
      const unique = [];
      for (const { entry } of scored) {
        const href = resultHref(entry);
        let destination = href;
        try {
          destination = new URL(href, document.baseURI).href;
        } catch {
          // Preserve the existing link behavior if an index URL is malformed.
        }
        if (destinations.has(destination)) continue;
        destinations.add(destination);
        unique.push({ entry, href });
      }
      const total = unique.length;
      const shown = unique.slice(0, MAX_RESULTS);
      const fragment = document.createDocumentFragment();
      for (const { entry, href } of shown) {
        fragment.append(createResultItem(entry, href, terms, copy));
      }
      results.replaceChildren(fragment);
      if (!total) {
        setState("empty", copy.noResults);
        return;
      }
      const message =
        total > shown.length
          ? copy.truncated(shown.length, total)
          : copy.resultCount(total);
      setState("results", message);
    }

    function showError() {
      if (!dialog.open) return;
      results.replaceChildren();
      setState("error", strings().error);
    }

    function loadAndMaybeSearch() {
      if (indexEntries) {
        renderQuery();
        return;
      }
      const copy = strings();
      setState("loading", copy.loadingIndex);
      fetchIndex()
        .then(() => {
          if (!dialog.open) return;
          renderQuery();
        })
        .catch(error => {
          if (error?.name === "AbortError") return;
          if (!dialog.open) return;
          showError();
        });
    }

    function moveResultFocus(direction) {
      const links = resultLinks();
      if (!links.length) return;
      const current = links.indexOf(document.activeElement);
      let next;
      if (current === -1) next = direction > 0 ? 0 : links.length - 1;
      else next = (current + direction + links.length) % links.length;
      links[next].focus({ preventScroll: true });
      links[next].scrollIntoView({ block: "nearest" });
    }

    function closeDialog({ restoreFocus = true, deferredFocus = false } = {}) {
      if (!dialog.open) return;
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
      }
      abortLoad();
      resetUi();
      dialog.close();
      if (restoreFocus) {
        const trigger =
          lastTrigger && document.contains(lastTrigger) ? lastTrigger : triggers[0];
        if (trigger) {
          trigger.focus({ preventScroll: true });
          if (deferredFocus) {
            // Fragment navigation can move focus after the hashchange handler;
            // keep the documented return-to-trigger behaviour for route closes.
            requestAnimationFrame(() => {
              if (
                !dialog.open &&
                document.contains(trigger) &&
                document.activeElement !== trigger
              ) {
                trigger.focus({ preventScroll: true });
              }
            });
          }
        }
      }
      lastTrigger = null;
    }

    function openDialog(trigger) {
      if (dialog.open) return;
      lastTrigger = trigger || document.activeElement || triggers[0];
      applyLocale();
      resetUi();
      dialog.showModal();
      input.focus({ preventScroll: true });
      if (document.activeElement !== input) {
        requestAnimationFrame(() => {
          if (dialog.open) input.focus({ preventScroll: true });
        });
      }
      if (indexEntries) renderQuery();
      else loadAndMaybeSearch();
    }

    for (const trigger of triggers) {
      trigger.addEventListener("click", event => {
        event.preventDefault();
        openDialog(trigger);
      });
    }

    input.addEventListener("input", () => {
      const copy = strings();
      if (clear) clear.hidden = !input.value.trim();
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
      }
      // A previous query's results must not remain clickable or focusable
      // while the new query is waiting for the debounce timer.
      if (results.contains(document.activeElement)) {
        input.focus({ preventScroll: true });
      }
      results.replaceChildren();
      const query = input.value.trim();
      if (!query) {
        if (indexPromise) setState("loading", copy.loadingIndex);
        else setState("idle", "");
        return;
      }
      if (indexEntries) {
        setState("idle");
        dialog.setAttribute("aria-busy", "true");
        debounceTimer = window.setTimeout(() => {
          debounceTimer = 0;
          renderQuery();
        }, DEBOUNCE_MS);
      } else if (indexPromise) {
        setState("loading", copy.loadingIndex);
      } else if (dialog.dataset.state === "error") {
        showError();
      } else {
        loadAndMaybeSearch();
      }
    });

    clear?.addEventListener("click", () => {
      input.value = "";
      if (clear) clear.hidden = true;
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
      }
      results.replaceChildren();
      if (indexEntries) setState("idle", "");
      else if (indexPromise) setState("loading", strings().loadingIndex);
      else setState("idle", "");
      input.focus({ preventScroll: true });
    });

    retry?.addEventListener("click", () => {
      abortLoad();
      indexEntries = null;
      input.focus({ preventScroll: true });
      loadAndMaybeSearch();
    });

    closeButton?.addEventListener("click", () => closeDialog());

    results.addEventListener("click", event => {
      const link = event.target.closest?.("a.docs-search-result");
      if (!link) return;
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      ) {
        return;
      }
      closeDialog({ restoreFocus: false });
    });

    form?.addEventListener("submit", event => {
      event.preventDefault();
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
      }
      if (!indexEntries) {
        loadAndMaybeSearch();
        return;
      }
      renderQuery();
      const first = results.querySelector(".docs-search-result");
      if (first) first.click();
    });

    dialog.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        closeDialog();
        return;
      }
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      const target = event.target;
      const onInput = target === input;
      const onLink =
        target instanceof Element && Boolean(target.closest(".docs-search-result"));
      if (!onInput && !onLink) return;
      // Like form submission, keyboard selection flushes the latest query.
      if (onInput && debounceTimer && indexEntries) {
        clearTimeout(debounceTimer);
        debounceTimer = 0;
        renderQuery();
      }
      if (!resultLinks().length) return;
      event.preventDefault();
      moveResultFocus(event.key === "ArrowDown" ? 1 : -1);
    });

    dialog.addEventListener("cancel", event => {
      event.preventDefault();
      closeDialog();
    });

    dialog.addEventListener("click", event => {
      if (event.target !== dialog) return;
      event.preventDefault();
      closeDialog();
    });

    function handleRouteChange() {
      if (dialog.open) closeDialog({ deferredFocus: true });
      applyLocale();
    }

    window.addEventListener("hashchange", handleRouteChange);
    window.addEventListener("popstate", handleRouteChange);
    window.addEventListener("pageshow", handleRouteChange);
    window.addEventListener("genesis:scene-url-changed", handleRouteChange);

    const localeObserver = new MutationObserver(() => applyLocale());
    localeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["lang", "data-locale", "data-reader-locale"],
    });

    applyLocale();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
