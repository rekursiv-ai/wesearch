// Browser workflows beyond the common actions: document inspection and
// locators, input, navigation and waits, evaluation, viewport and cursor,
// turn and handoff lifecycle, user-approved requests (focus, takeover,
// uploads, downloads, asset export, profile data, layout, notifications),
// direct DevTools access, and WebMCP.
//
// Every operation runs for one session on tabs it owns. Anything that needs the
// user's consent becomes a request the user answers in the extension's
// controls; the session sees only its outcome: pending, denied, or completed.

import {
  approved,
  attach,
  detach,
  emit,
  entryOf,
  forget,
  originOf,
  post,
  prepareInput,
  randomHex,
  record,
  Refusal,
  readyState,
  release,
  save,
  send,
  sleep,
  state,
  syncRules,
  within,
} from "./background.js";

const VIEWPORT = { minWidth: 100, maxWidth: 7680, minHeight: 100, maxHeight: 4320 };
const MAX_REQUESTS = 200;
const MAX_CDP_EVENTS = 500;
const NOTIFY_PER_MINUTE = 3;
const BLOCKED_DOMAINS = new Set([
  "Target",
  "Fetch",
  "Browser",
  "Storage",
  "SystemInfo",
  "Tethering",
  "ServiceWorker",
  "BackgroundService",
  "Security",
  "Extensions",
  "PWA",
  "FedCm",
  "Autofill",
  "WebAuthn",
  "Cast",
  "DeviceAccess",
  "IndexedDB",
  "CacheStorage",
  "DOMStorage",
  "FileSystem",
  "Bluetooth",
  "WebMCP",
]);
const BLOCKED_METHODS = new Set([
  "Network.getAllCookies",
  "Network.getCookies",
  "Network.setCookie",
  "Network.setCookies",
  "Network.deleteCookies",
  "Network.clearBrowserCookies",
  "Network.clearBrowserCache",
  "Network.setRequestInterception",
  "Network.loadNetworkResource",
  "Network.setCookieControls",
  "Network.disable",
  "Network.setBypassServiceWorker",
  "Network.replayXHR",
  "Page.setDownloadBehavior",
  "Page.close",
  "Page.crash",
  "Page.setInterceptFileChooserDialog",
  "DOM.setFileInputFiles",
  "Input.dispatchDragEvent",
  "Runtime.terminateExecution",
]);
const CATEGORIES = [
  "tabs",
  "history",
  "bookmarks",
  "recent",
  "top_sites",
  "notifications",
];

// The page-side half of document work. It runs in an isolated world, so page
// scripts can neither see the handles it keeps nor redefine what it calls.
const PAGE = String.raw`(() => {
  if (globalThis.__ws) return true;
  const els = [];
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit.split(' ')[0];
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || 'text').toLowerCase();
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'select') return el.multiple ? 'listbox' : 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'option') return 'option';
    if (tag === 'img') return el.getAttribute('alt') === '' ? 'presentation' : 'img';
    if (/^h[1-6]$/.test(tag)) return 'heading';
    if (tag === 'input') {
      if (['button', 'submit', 'reset', 'image'].includes(type)) return 'button';
      if (type === 'checkbox' || type === 'radio') return type;
      if (type === 'range') return 'slider';
      if (type === 'number') return 'spinbutton';
      if (type === 'search') return 'searchbox';
      if (type === 'hidden' || type === 'file') return type === 'file' ? 'button' : '';
      return 'textbox';
    }
    return { nav: 'navigation', main: 'main', form: 'form', table: 'table', ul: 'list',
      ol: 'list', li: 'listitem', dialog: 'dialog', header: 'banner', footer: 'contentinfo',
      aside: 'complementary', p: 'paragraph', label: 'label' }[tag] || '';
  };
  const text = (el) => (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
  const nameOf = (el) => {
    const by = el.getAttribute('aria-labelledby');
    if (by) {
      const joined = by.split(/\s+/).map((id) => el.ownerDocument.getElementById(id))
        .filter(Boolean).map(text).join(' ').trim();
      if (joined) return joined;
    }
    const aria = el.getAttribute('aria-label');
    if (aria) return aria.trim();
    if (el.labels && el.labels.length) return [...el.labels].map(text).join(' ').trim();
    if (el.tagName === 'IMG') return (el.getAttribute('alt') || '').trim();
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName)) {
      return (el.getAttribute('title') || el.getAttribute('placeholder') || '').trim();
    }
    return text(el).slice(0, 200) || (el.getAttribute('title') || '').trim();
  };
  const visible = (el) => {
    const box = el.getBoundingClientRect();
    const style = el.ownerDocument.defaultView.getComputedStyle(el);
    return box.width > 0 && box.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  };
  const offset = (doc) => {
    let x = 0, y = 0;
    for (let w = doc.defaultView; w && w.frameElement; w = w.parent) {
      const box = w.frameElement.getBoundingClientRect();
      x += box.left + w.frameElement.clientLeft;
      y += box.top + w.frameElement.clientTop;
    }
    return { x, y };
  };
  const frames = () => {
    const found = [{ doc: document, path: 'main' }];
    for (let i = 0; i < found.length; i++) {
      const { doc, path } = found[i];
      [...doc.querySelectorAll('iframe,frame')].forEach((frame, n) => {
        let inner = null;
        try { inner = frame.contentDocument; } catch (error) { inner = null; }
        if (inner) found.push({ doc: inner, path: path + '/' + n });
      });
    }
    return found;
  };
  const crossFrames = () => frames().flatMap(({ doc, path }) =>
    [...doc.querySelectorAll('iframe,frame')].map((frame, n) => {
      let inner = null;
      try { inner = frame.contentDocument; } catch (error) { inner = null; }
      return inner ? null : { frame: path + '/' + n, src: frame.src ? new URL(frame.src, doc.baseURI).origin : '', accessible: false };
    }).filter(Boolean));
  const frameOf = (el) => {
    for (const { doc, path } of frames()) if (el.ownerDocument === doc) return path;
    return 'main';
  };
  const handle = (el) => {
    let index = els.indexOf(el);
    if (index < 0) { els.push(el); index = els.length - 1; }
    return globalThis.__ws.doc + ':' + index;
  };
  const describe = (el) => {
    const box = el.getBoundingClientRect();
    const at = offset(el.ownerDocument);
    const password = el.tagName === 'INPUT' && (el.getAttribute('type') || '').toLowerCase() === 'password';
    const states = {};
    if ('disabled' in el) states.disabled = Boolean(el.disabled);
    if ('checked' in el && ['checkbox', 'radio'].includes((el.type || '').toLowerCase())) states.checked = el.checked;
    if (el.getAttribute('aria-expanded') !== null) states.expanded = el.getAttribute('aria-expanded') === 'true';
    if (el.getAttribute('aria-selected') !== null) states.selected = el.getAttribute('aria-selected') === 'true';
    if ('required' in el) states.required = Boolean(el.required);
    if ('readOnly' in el && ['INPUT', 'TEXTAREA'].includes(el.tagName)) states.readonly = Boolean(el.readOnly);
    states.focused = el.ownerDocument.activeElement === el;
    const value = password ? undefined
      : el.tagName === 'SELECT' ? [...el.selectedOptions].map((o) => o.value)
      : ['INPUT', 'TEXTAREA'].includes(el.tagName) && !['checkbox', 'radio', 'file'].includes((el.type || '').toLowerCase()) ? String(el.value).slice(0, 200)
      : undefined;
    return {
      handle: handle(el), role: roleOf(el), name: nameOf(el).slice(0, 200), tag: el.tagName.toLowerCase(),
      text: password ? '' : text(el).slice(0, 200), states, frame: frameOf(el),
      ...(value === undefined ? {} : { value }), ...(password ? { has_value: el.value.length > 0 } : {}),
      rect: { x: box.left + at.x, y: box.top + at.y, width: box.width, height: box.height },
    };
  };
  const interesting = (el) => {
    const role = roleOf(el);
    return ['link', 'button', 'textbox', 'searchbox', 'checkbox', 'radio', 'combobox', 'listbox',
      'slider', 'spinbutton', 'option', 'heading', 'img', 'tab', 'menuitem', 'switch', 'dialog',
      'navigation', 'main', 'form'].includes(role) || el.isContentEditable;
  };
  const scope = (spec) => {
    if (!spec.frame || spec.frame === 'main') return document;
    const match = frames().find((f) => f.path === spec.frame);
    if (!match) throw new Error('frame:That frame is not reachable in this document.');
    return match.doc;
  };
  const resolve = (value) => {
    const [doc, index] = String(value).split(':');
    if (doc !== globalThis.__ws.doc) throw new Error('stale:That handle is from an earlier document; locate it again.');
    const el = els[Number(index)];
    if (!el || !el.isConnected) throw new Error('detached:That element is no longer in the document.');
    return el;
  };
  const matchText = (value, wanted, exact) => exact ? value === wanted : value.toLowerCase().includes(String(wanted).toLowerCase());
  const locate = (spec) => {
    if (spec.handle) return [resolve(spec.handle)];
    let root = scope(spec);
    if (spec.within) {
      const outer = locate(spec.within);
      if (outer.length !== 1) throw new Error('ambiguous:The within locator must match one element.');
      root = outer[0];
    }
    let found = spec.css ? (() => {
      try { return [...root.querySelectorAll(spec.css)]; }
      catch (error) { throw new Error('invalid:That CSS selector is not valid.'); }
    })() : [...root.querySelectorAll('*')];
    const exact = spec.exact === true;
    if (spec.role) found = found.filter((el) => roleOf(el) === spec.role);
    if (spec.name !== undefined) found = found.filter((el) => matchText(nameOf(el), spec.name, exact));
    if (spec.text !== undefined) {
      found = found.filter((el) => matchText(text(el), spec.text, exact));
      found = found.filter((el) => ![...el.children].some((c) => matchText(text(c), spec.text, exact)));
    }
    if (spec.label !== undefined) found = found.filter((el) => el.labels && [...el.labels].some((l) => matchText(text(l), spec.label, exact)));
    if (spec.placeholder !== undefined) found = found.filter((el) => matchText(el.getAttribute('placeholder') || '', spec.placeholder, exact));
    if (spec.test_id !== undefined) found = found.filter((el) => el.getAttribute('data-testid') === spec.test_id);
    if (spec.has_text !== undefined) found = found.filter((el) => text(el).toLowerCase().includes(String(spec.has_text).toLowerCase()));
    if (spec.visible === true) found = found.filter(visible);
    if (spec.index !== undefined) found = found[spec.index] ? [found[spec.index]] : [];
    return found;
  };
  const one = (spec) => {
    const found = locate(spec);
    if (found.length !== 1) {
      const seen = found.slice(0, 5).map(describe);
      throw new Error((found.length ? 'ambiguous:' : 'absent:') + JSON.stringify({ count: found.length, matches: seen }));
    }
    return found[0];
  };
  const point = (el) => {
    const d = describe(el);
    return { x: d.rect.x + d.rect.width / 2, y: d.rect.y + d.rect.height / 2, rect: d.rect };
  };
  const actionable = (el) => {
    if (!el.isConnected) return 'detached';
    el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    if (!visible(el)) return 'hidden';
    if (el.disabled) return 'disabled';
    const { x, y } = point(el);
    const at = offset(el.ownerDocument);
    const top = el.ownerDocument.elementFromPoint(x - at.x, y - at.y);
    if (top !== el && !el.contains(top)) return 'covered';
    return '';
  };
  const cursorHost = () => document.documentElement.querySelector(':scope > wesearch-cursor');
  globalThis.__ws = {
    doc: '', els,
    snapshot: (limit, maxText) => {
      const nodes = [];
      for (const { doc } of frames()) {
        for (const el of doc.querySelectorAll('*')) {
          if (nodes.length >= limit) break;
          if (interesting(el) && visible(el)) nodes.push(describe(el));
        }
      }
      const body = document.body ? document.body.innerText : '';
      return { title: document.title, url: location.href, document: globalThis.__ws.doc, nodes,
        truncated: nodes.length >= limit || body.length > maxText, text: body.slice(0, maxText),
        frames: crossFrames() };
    },
    locate: (spec, limit) => {
      const found = locate(spec);
      return { count: found.length, matches: found.slice(0, limit).map(describe) };
    },
    one: (spec) => describe(one(spec)),
    hit: (x, y) => {
      let doc = document, px = x, py = y, el = null;
      for (;;) {
        el = doc.elementFromPoint(px, py);
        if (!el || !['IFRAME', 'FRAME'].includes(el.tagName)) break;
        let inner = null;
        try { inner = el.contentDocument; } catch (error) { inner = null; }
        if (!inner) break;
        const box = el.getBoundingClientRect();
        px -= box.left + el.clientLeft; py -= box.top + el.clientTop; doc = inner;
      }
      return el ? describe(el) : null;
    },
    target: (spec) => {
      const el = one(spec);
      const blocked = actionable(el);
      return { blocked, ...(blocked ? {} : point(el)), handle: handle(el) };
    },
    select: (spec, values) => {
      const el = one(spec);
      if (el.tagName !== 'SELECT') throw new Error('invalid:Only a select element takes options.');
      const wanted = new Set(values.map(String));
      const options = [...el.options];
      const matched = options.filter((o) => wanted.has(o.value) || wanted.has(o.label));
      if (matched.length !== wanted.size) throw new Error('absent:Not every option exists in that select.');
      if (!el.multiple && matched.length !== 1) throw new Error('invalid:A single select takes one option.');
      // A single select re-selects its first option when the chosen one is
      // deselected, so set its value rather than toggling each option.
      if (el.multiple) options.forEach((o) => { o.selected = matched.includes(o); });
      else el.value = matched[0].value;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return [...el.selectedOptions].map((o) => o.value);
    },
    checked: (spec) => Boolean(one(spec).checked),
    focus: (spec) => { const el = one(spec); el.focus(); if (el.select) el.select(); return true; },
    fileControl: (spec) => {
      const el = one(spec);
      if (el.tagName !== 'INPUT' || (el.type || '').toLowerCase() !== 'file') throw new Error('invalid:That element is not a file control.');
      return { multiple: el.multiple, accept: el.accept || '', handle: handle(el) };
    },
    element: (value) => resolve(value),
    passwords: () => document.querySelectorAll('input[type=password]').length,
    cursor: (x, y, label) => {
      let host = cursorHost();
      if (!host) {
        host = document.createElement('wesearch-cursor');
        host.style.cssText = 'all:initial;position:fixed;left:0;top:0;width:0;height:0;pointer-events:none;z-index:2147483647;contain:strict';
        const root = host.attachShadow({ mode: 'closed' });
        root.innerHTML = '<div style="position:fixed;pointer-events:none;width:14px;height:14px;border-radius:50%;background:#1d4ed8;box-shadow:0 0 0 2px #fff;transform:translate(-7px,-7px);transition:left .15s,top .15s"></div><div style="position:fixed;pointer-events:none;font:11px system-ui;color:#fff;background:#1d4ed8;padding:1px 4px;border-radius:3px;transform:translate(10px,8px)"></div>';
        host.__parts = root.children;
        document.documentElement.appendChild(host);
      }
      const [dot, tag] = host.__parts;
      for (const part of [dot, tag]) { part.style.left = x + 'px'; part.style.top = y + 'px'; }
      tag.textContent = label;
      // Where the cursor points, readable by the person's own tools.
      host.dataset.x = String(Math.round(x));
      host.dataset.y = String(Math.round(y));
      return true;
    },
    uncursor: () => { const host = cursorHost(); if (host) host.remove(); return true; },
  };
  return true;
})()`;

// ------------------------------------------------------------------ requests

export async function workflow(session, op, params) {
  const handlers = {
    request: () => requestStatus(session, params),
    snapshot: () => snapshotOf(session, params),
    locate: () => locateIn(session, params),
    hit_test: () => hitTest(session, params),
    evaluate: () => evaluateIn(session, params),
    hover: () => pointer(session, params, "hover"),
    double_click: () => pointer(session, params, "double_click"),
    click_at: () => pointer(session, params, "click_at"),
    move: () => pointer(session, params, "move"),
    type: () => typeInto(session, params),
    select: () => selectIn(session, params),
    check: () => checkIn(session, params, true),
    uncheck: () => checkIn(session, params, false),
    shortcut: () => shortcut(session, params),
    back: () => history(session, params, -1),
    forward: () => history(session, params, 1),
    reload: () => reload(session, params),
    wait: () => waitFor(session, params),
    viewport: () => viewport(session, params),
    viewport_reset: () => viewportReset(session, params),
    cursor: () => cursorPreference(params),
    keep: () => keep(session, params),
    release: () => releaseShared(session, params),
    handoff: () => handoff(session, params),
    end_turn: () => endTurn(session, params),
    resume_turn: () => resumeTurn(session),
    focus: () => ask(session, "focus", params),
    takeover: () => ask(session, "takeover", params),
    resume: () => resumeTakeover(session, params),
    upload: () => askUpload(session, params),
    download: () => askDownload(session, params),
    assets: () => listAssets(session, params),
    export_assets: () => askExport(session, params),
    tabs_query: () => profileRead(session, "tabs", params),
    history: () => profileRead(session, "history", params),
    bookmarks: () => profileRead(session, "bookmarks", params),
    recent: () => profileRead(session, "recent", params),
    top_sites: () => profileRead(session, "top_sites", params),
    bookmark_change: () => askBookmarkChange(session, params),
    notify: () => notify(session, params),
    layout: () => askLayout(session, params),
    cdp_targets: () => cdpTargets(session, params),
    cdp: () => cdpSend(session, params),
    cdp_subscribe: () => cdpSubscribe(session, params),
    cdp_events: () => cdpEvents(session, params),
    webmcp_tools: () => webmcpTools(session, params),
    webmcp_call: () => webmcpCall(session, params),
  };
  const handler = handlers[op];
  if (!handler)
    throw new Refusal("unsupported", `The extension backend does not support ${op}.`);
  return await handler();
}

function newRequest(session, kind, summary, details) {
  const request = {
    id: state.nextRequestId++,
    kind,
    session: session.id,
    label: session.label,
    summary,
    details,
    status: "pending",
    result: {},
    time: Date.now(),
  };
  state.requests.push(request);
  if (state.requests.length > MAX_REQUESTS) state.requests.shift();
  record(session.id, `asked: ${kind}`, details.origin || "", true);
  return request;
}

function pendingOutcome(request) {
  return { outcome: request.status, request: request.id };
}

function requestStatus(session, params) {
  const request = state.requests.find(
    (r) => r.id === Number(params.request) && r.session === session.id,
  );
  if (!request) throw new Refusal("invalid", "No such request in this session.");
  return {
    outcome: request.status,
    request: request.id,
    kind: request.kind,
    ...request.result,
  };
}

async function ask(session, kind, params) {
  const entry = entryOf(session, params.tab);
  const tab = await chrome.tabs.get(entry.tabId);
  const summary =
    kind === "focus"
      ? `show "${tab.title}"`
      : `hand you "${tab.title}" to ${String(params.reason || "finish a step")}`.slice(
          0,
          200,
        );
  return pendingOutcome(
    newRequest(session, kind, summary, {
      handle: entry.handle,
      tabId: entry.tabId,
      origin: originOf(tab.url || ""),
    }),
  );
}

// The user's answer, from the extension's own page only.
export async function decide(id, allow) {
  const request = state.requests.find((r) => r.id === id && r.status === "pending");
  if (!request) throw new Error("That request is no longer pending.");
  if (!allow) {
    request.status = "denied";
    record(
      request.session,
      `denied: ${request.kind}`,
      request.details.origin || "",
      true,
      request.label,
    );
    return;
  }
  try {
    const done = await carry(request);
    if (done) request.status = "completed";
    record(
      request.session,
      `approved: ${request.kind}`,
      request.details.origin || "",
      true,
      request.label,
    );
  } catch (error) {
    request.status = error.code === "stale" ? "denied" : "failed";
    request.result = { error: String(error.message || error) };
    record(
      request.session,
      `failed: ${request.kind}`,
      request.details.origin || "",
      false,
      request.label,
    );
  }
}

async function carry(request) {
  const session = state.sessions.get(request.session);
  if (!session) throw new Refusal("revoked", "The session has ended.");
  switch (request.kind) {
    case "focus": {
      const entry = entryOf(session, request.details.handle);
      const tab = await chrome.tabs.update(entry.tabId, { active: true });
      await chrome.windows.update(tab.windowId, { focused: true });
      return true;
    }
    case "takeover": {
      const entry = entryOf(session, request.details.handle);
      entry.paused = "user";
      entry.pausedOrigin = request.details.origin;
      await hideCursor(entry);
      await detach(entry);
      const tab = await chrome.tabs.update(entry.tabId, { active: true });
      await chrome.windows.update(tab.windowId, { focused: true });
      request.status = "user";
      emit(session.id, { kind: "paused", tab: entry.handle });
      return false;
    }
    case "grant":
      state.settings.grants[request.details.category] = true;
      await save();
      return true;
    case "bookmark_change":
      request.result = await applyBookmarkChange(request.details);
      return true;
    case "layout":
      request.result = await applyLayout(session, request.details);
      return true;
    case "download":
      request.status = "running";
      request.result = { kind: "download" };
      runDownload(session, request).catch((error) => {
        request.status = "failed";
        request.result = { error: String(error.message || error) };
      });
      return false;
    case "export":
      request.result = await exportAssets(session, request.details);
      return true;
    case "upload":
      request.status = "choosing";
      return false;
    case "tool":
      return true;
    default:
      throw new Refusal("invalid", "Unknown request.");
  }
}

export function requestsView() {
  return state.requests
    .filter((r) => ["pending", "user", "choosing"].includes(r.status))
    .map(({ id, kind, label, summary, status, details }) => ({
      id,
      kind,
      label,
      summary,
      status,
      multiple: Boolean(details.multiple),
      accept: details.accept || "",
      limits: details.limits || null,
    }));
}

export function cancelSessionRequests(sessionId) {
  for (const request of state.requests) {
    if (
      request.session === sessionId &&
      ["pending", "user", "choosing", "running"].includes(request.status)
    ) {
      request.status = "canceled";
    }
  }
}

// ------------------------------------------------------------ document work

async function world(entry) {
  if (entry.world && entry.world.loader === entry.loader) return entry.world.id;
  const { executionContextId } = await send(entry, "Page.createIsolatedWorld", {
    frameId: entry.mainFrame,
    worldName: "wesearch",
    grantUniveralAccess: false,
  });
  await run(entry, executionContextId, PAGE);
  await run(
    entry,
    executionContextId,
    `globalThis.__ws.doc = ${JSON.stringify(entry.loader)}; true`,
  );
  entry.world = { id: executionContextId, loader: entry.loader };
  return executionContextId;
}

async function run(entry, contextId, expression) {
  const reply = await send(entry, "Runtime.evaluate", {
    expression,
    contextId,
    returnByValue: true,
    awaitPromise: true,
  });
  if (reply.exceptionDetails) {
    const message =
      reply.exceptionDetails.exception?.description?.split("\n")[0] ||
      reply.exceptionDetails.text;
    const text = message.replace(/^Error: /, "");
    const [code, ...rest] = text.split(":");
    if (
      ["stale", "detached", "ambiguous", "absent", "invalid", "frame"].includes(code)
    ) {
      throw new Refusal(
        code === "absent" || code === "ambiguous" ? "locator" : code,
        `${code}: ${rest.join(":")}`,
      );
    }
    throw new Refusal("script", text);
  }
  return reply.result.value;
}

async function page(session, params, expression) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  return await within(
    deadline,
    (async () => {
      await readyState(entry, ["interactive", "complete"]);
      checkDocument(entry, params);
      const contextId = await world(entry);
      return await run(entry, contextId, expression);
    })(),
    entry,
  );
}

function checkDocument(entry, params) {
  if (params.document && params.document !== entry.loader) {
    throw new Refusal(
      "stale",
      "stale: That document handle is from an earlier document.",
    );
  }
}

function spec(params) {
  const locator = params.locator || {};
  if (typeof locator !== "object")
    throw new Refusal("invalid", "A locator is an object.");
  return locator;
}

async function snapshotOf(session, params) {
  const limit = Math.min(Number(params.limit || 200), 1000);
  const maxText = Math.min(Number(params.max_chars || 20000), 200000);
  await hideCursor(entryOf(session, params.tab));
  return await page(session, params, `__ws.snapshot(${limit}, ${maxText})`);
}

async function locateIn(session, params) {
  const limit = Math.min(Number(params.limit || 20), 200);
  return await page(
    session,
    params,
    `__ws.locate(${JSON.stringify(spec(params))}, ${limit})`,
  );
}

async function hitTest(session, params) {
  const x = Number(params.x);
  const y = Number(params.y);
  if (!Number.isFinite(x) || !Number.isFinite(y))
    throw new Refusal("invalid", "x and y are viewport coordinates.");
  return { element: await page(session, params, `__ws.hit(${x}, ${y})`) };
}

async function evaluateIn(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const maxBytes = Math.min(Number(params.max_bytes || 65536), 1 << 20);
  const source = String(params.function || "");
  if (!source) throw new Refusal("invalid", "Pass a function to evaluate.");
  const args = JSON.stringify(params.args || []);
  const body = `(async () => { const value = await (${source})(...${args}); const text = JSON.stringify(value === undefined ? null : value); if (text === undefined) throw new Error('unserializable'); if (text.length > ${maxBytes}) throw new Error('oversized'); return text; })()`;
  return await within(
    deadline,
    (async () => {
      checkDocument(entry, params);
      let target = { tabId: entry.tabId };
      let contextId;
      if (params.handle) {
        const contextOfWorld = await world(entry);
        const located = await send(entry, "Runtime.evaluate", {
          expression: `__ws.element(${JSON.stringify(params.handle)})`,
          contextId: contextOfWorld,
        });
        if (located.exceptionDetails)
          throw new Refusal("stale", "stale: That handle is from an earlier document.");
        const reply = await send(entry, "Runtime.callFunctionOn", {
          objectId: located.result.objectId,
          functionDeclaration: `async function (...args) { const value = await (${source})(this, ...args); const text = JSON.stringify(value === undefined ? null : value); if (text === undefined) throw new Error('unserializable'); if (text.length > ${maxBytes}) throw new Error('oversized'); return text; }`,
          arguments: (params.args || []).map((value) => ({ value })),
          returnByValue: true,
          awaitPromise: true,
        });
        return { value: JSON.parse(unwrap(reply)) };
      }
      if (params.frame) {
        const child = [...entry.children.values()].find(
          (c) => c.handle === params.frame,
        );
        if (!child || child.type !== "iframe" || !approved(child.url)) {
          throw new Refusal(
            "scope",
            "That frame is not an approved document of this tab.",
          );
        }
        target = { tabId: entry.tabId, sessionId: child.sessionId };
      }
      const reply = await chrome.debugger.sendCommand(target, "Runtime.evaluate", {
        expression: body,
        returnByValue: true,
        awaitPromise: true,
        ...(contextId ? { contextId } : {}),
      });
      return { value: JSON.parse(unwrap(reply)) };
    })(),
    entry,
  );
}

function unwrap(reply) {
  if (reply.exceptionDetails) {
    const text = (
      reply.exceptionDetails.exception?.description ||
      reply.exceptionDetails.text ||
      ""
    ).split("\n")[0];
    if (text.includes("unserializable"))
      throw new Refusal("invalid", "The result is not JSON-serializable.");
    if (text.includes("oversized"))
      throw new Refusal("invalid", "The result exceeds max_bytes.");
    throw new Refusal("script", text);
  }
  return reply.result.value;
}

// --------------------------------------------------------------- interaction

async function actionTarget(session, params, entry) {
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  for (;;) {
    const found = await page(
      session,
      { ...params, deadline_ms: Math.max(1, deadline - Date.now()) },
      `__ws.target(${JSON.stringify(spec(params))})`,
    );
    if (!found.blocked) {
      entry.lastTarget = found.handle;
      return found;
    }
    if (found.blocked === "detached")
      throw new Refusal("detached", "The target left the document; locate it again.");
    if (Date.now() > deadline) {
      throw new Refusal(
        "timeout",
        `The target stayed ${found.blocked} until the deadline.`,
      );
    }
    await sleep(50);
    // The next pass resolves the same element by its handle, never a new match.
    params = { ...params, locator: { handle: found.handle } };
  }
}

async function pointer(session, params, kind) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  let x;
  let y;
  if (kind === "click_at" || kind === "move") {
    x = Number(params.x);
    y = Number(params.y);
    if (!Number.isFinite(x) || !Number.isFinite(y))
      throw new Refusal("invalid", "x and y are viewport coordinates.");
  } else {
    ({ x, y } = await actionTarget(session, params, entry));
  }
  await showCursor(entry, x, y);
  const events = [{ type: "mouseMoved", x, y }];
  if (kind === "click_at") {
    events.push({
      type: "mousePressed",
      x,
      y,
      button: "left",
      buttons: 1,
      clickCount: 1,
    });
    events.push({
      type: "mouseReleased",
      x,
      y,
      button: "left",
      buttons: 0,
      clickCount: 1,
    });
  } else if (kind === "double_click") {
    for (const count of [1, 2]) {
      events.push({
        type: "mousePressed",
        x,
        y,
        button: "left",
        buttons: 1,
        clickCount: count,
      });
      events.push({
        type: "mouseReleased",
        x,
        y,
        button: "left",
        buttons: 0,
        clickCount: count,
      });
    }
  }
  await within(
    Date.now() + Number(params.deadline_ms || 30000),
    prepareInput(entry),
    entry,
  );
  for (const event of events) await send(entry, "Input.dispatchMouseEvent", event);
  return { x, y };
}

async function typeInto(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  if (params.locator)
    await page(session, params, `__ws.focus(${JSON.stringify(spec(params))})`);
  await within(
    Date.now() + Number(params.deadline_ms || 30000),
    prepareInput(entry),
    entry,
  );
  for (const char of String(params.text || "")) {
    await send(entry, "Input.dispatchKeyEvent", {
      type: "keyDown",
      key: char,
      text: char,
      unmodifiedText: char,
    });
    await send(entry, "Input.dispatchKeyEvent", { type: "keyUp", key: char });
  }
  return {};
}

async function selectIn(session, params) {
  const values = Array.isArray(params.values) ? params.values : [params.values];
  return {
    values: await page(
      session,
      params,
      `__ws.select(${JSON.stringify(spec(params))}, ${JSON.stringify(values)})`,
    ),
  };
}

async function checkIn(session, params, wanted) {
  const current = await page(
    session,
    params,
    `__ws.checked(${JSON.stringify(spec(params))})`,
  );
  if (current !== wanted) {
    const entry = entryOf(session, params.tab);
    const target = await actionTarget(session, params, entry);
    await pointer(session, { ...params, x: target.x, y: target.y }, "click_at");
    const after = await page(
      session,
      { ...params, locator: { handle: target.handle } },
      `__ws.checked({handle: ${JSON.stringify(target.handle)}})`,
    );
    if (after !== wanted)
      throw new Refusal("failed", "The control did not change state.");
  }
  return { checked: wanted };
}

const MODIFIERS = { Alt: 1, Control: 2, Meta: 4, Shift: 8 };

async function shortcut(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const parts = String(params.keys || "").split("+");
  const key = parts.pop();
  let modifiers = 0;
  for (const part of parts) {
    if (!(part in MODIFIERS)) throw new Refusal("invalid", `Unknown modifier ${part}.`);
    modifiers |= MODIFIERS[part];
  }
  if (!key) throw new Refusal("invalid", "Name a key.");
  const code = key.length === 1 ? `Key${key.toUpperCase()}` : key;
  const keyCode = key.length === 1 ? key.toUpperCase().charCodeAt(0) : 0;
  await within(
    Date.now() + Number(params.deadline_ms || 30000),
    prepareInput(entry),
    entry,
  );
  await send(entry, "Input.dispatchKeyEvent", {
    type: "rawKeyDown",
    key,
    code,
    modifiers,
    windowsVirtualKeyCode: keyCode,
  });
  await send(entry, "Input.dispatchKeyEvent", {
    type: "keyUp",
    key,
    code,
    modifiers,
    windowsVirtualKeyCode: keyCode,
  });
  return {};
}

// ------------------------------------------------------- navigation and waits

async function settled(entry, deadline, before) {
  await within(
    deadline,
    (async () => {
      while (entry.loader === before) await sleep(20);
      await readyState(entry, ["interactive", "complete"]);
    })(),
    entry,
  );
  const tab = await chrome.tabs.get(entry.tabId);
  return { url: tab.url || "", title: tab.title || "", document: entry.loader };
}

async function history(session, params, step) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const { currentIndex, entries } = await send(entry, "Page.getNavigationHistory");
  const target = entries[currentIndex + step];
  if (!target)
    throw new Refusal(
      "invalid",
      step < 0 ? "There is no earlier page." : "There is no later page.",
    );
  if (!approved(target.url))
    throw new Refusal("denied", "That page is not on an approved site.");
  const before = entry.loader;
  await send(entry, "Page.navigateToHistoryEntry", { entryId: target.id });
  return await settled(entry, deadline, before);
}

async function reload(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const before = entry.loader;
  await send(entry, "Page.reload", { ignoreCache: false });
  return await settled(entry, deadline, before);
}

async function waitFor(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const until = String(params.until || "load");
  const before = entry.loader;
  const check = async () => {
    switch (until) {
      case "commit":
        return entry.loader !== before;
      case "domcontentloaded":
      case "load": {
        const { result } = await send(entry, "Runtime.evaluate", {
          expression: "document.readyState",
          returnByValue: true,
        });
        return until === "load"
          ? result.value === "complete"
          : result.value !== "loading";
      }
      case "networkidle":
        return entry.inflight.size === 0 && Date.now() - entry.lastNetwork >= 500;
      case "url": {
        const tab = await chrome.tabs.get(entry.tabId);
        return String(tab.url || "").includes(String(params.url || ""));
      }
      case "present":
      case "visible":
      case "hidden": {
        const located = await page(
          session,
          params,
          `__ws.locate(${JSON.stringify({ ...spec(params), visible: until !== "present" })}, 1)`,
        );
        return until === "hidden" ? located.count === 0 : located.count > 0;
      }
      default:
        throw new Refusal("invalid", "Unknown wait condition.");
    }
  };
  while (!(await check())) {
    if (Date.now() > deadline)
      throw new Refusal(
        "timeout",
        `The page did not reach ${until} before the deadline.`,
      );
    await sleep(50);
  }
  const tab = await chrome.tabs.get(entry.tabId);
  return { url: tab.url || "", document: entry.loader };
}

// ------------------------------------------------------- viewport and cursor

async function viewport(session, params) {
  const entry = entryOf(session, params.tab);
  const width = Number(params.width);
  const height = Number(params.height);
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width < VIEWPORT.minWidth ||
    width > VIEWPORT.maxWidth ||
    height < VIEWPORT.minHeight ||
    height > VIEWPORT.maxHeight
  ) {
    throw new Refusal(
      "invalid",
      `A viewport is ${VIEWPORT.minWidth}-${VIEWPORT.maxWidth} by ${VIEWPORT.minHeight}-${VIEWPORT.maxHeight} CSS pixels.`,
    );
  }
  await attach(entry);
  // A scale of 1, so a screenshot is as many pixels as the viewport is CSS pixels.
  await send(entry, "Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: false,
  });
  entry.viewport = { width, height };
  return await effectiveViewport(entry);
}

async function viewportReset(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  await send(entry, "Emulation.clearDeviceMetricsOverride");
  entry.viewport = null;
  return await effectiveViewport(entry);
}

async function effectiveViewport(entry) {
  const { result } = await send(entry, "Runtime.evaluate", {
    expression: "({width: innerWidth, height: innerHeight})",
    returnByValue: true,
  });
  return { viewport: result.value };
}

async function cursorPreference(params) {
  state.settings.cursor = params.enabled !== false;
  await save();
  return { cursor: state.settings.cursor };
}

export async function showCursor(entry, x, y) {
  if (state.settings.cursor === false) return;
  try {
    const contextId = await world(entry);
    // Not awaited: a hidden tab draws nothing, and the action must not wait on it.
    send(entry, "Runtime.evaluate", {
      expression: `__ws.cursor(${x}, ${y}, "wesearch")`,
      contextId,
    }).catch(() => {});
  } catch {
    // The overlay is feedback only; the action proceeds without it.
  }
}

export async function hideCursor(entry) {
  if (!entry || !entry.attached || !entry.world || entry.world.loader !== entry.loader)
    return;
  await send(entry, "Runtime.evaluate", {
    expression: "__ws.uncursor()",
    contextId: entry.world.id,
  }).catch(() => {});
}

// ----------------------------------------------------------- turn lifecycle

function keep(session, params) {
  const entry = entryOf(session, params.tab);
  entry.keep = params.keep !== false;
  return { keep: entry.keep };
}

async function releaseShared(session, params) {
  const entry = entryOf(session, params.tab, { suspended: true });
  if (entry.kind !== "shared")
    throw new Refusal(
      "invalid",
      "Only a shared tab is released; hand off a tab this session created.",
    );
  const tab = await chrome.tabs.get(entry.tabId);
  await hideCursor(entry);
  await release(session.id, entry.handle);
  record(session.id, "released", originOf(tab.url || ""), true);
  return { title: tab.title || "", url: tab.url || "" };
}

async function handoff(session, params) {
  const entry = entryOf(session, params.tab);
  if (entry.kind !== "temporary")
    throw new Refusal("invalid", "Only a tab this session created is handed off.");
  const tab = await chrome.tabs.get(entry.tabId);
  await hideCursor(entry);
  await detach(entry);
  await chrome.tabs.ungroup(entry.tabId).catch(() => {});
  state.handedOff.add(entry.tabId);
  forget(session.id, entry.handle);
  await syncRules();
  record(session.id, "handed off", originOf(tab.url || ""), true);
  return {
    title: tab.title || "",
    url: approved(tab.url || "") ? tab.url : originOf(tab.url || ""),
  };
}

async function endTurn(session, params) {
  const kept = new Set((params.keep || []).map(String));
  cancelSessionRequests(session.id);
  const closed = [];
  for (const [handle, entry] of [...session.tabs]) {
    for (const reject of entry.waits) reject(new Refusal("revoked", "The turn ended."));
    entry.waits.clear();
    await hideCursor(entry);
    if (entry.kind === "shared") {
      await release(session.id, handle);
    } else if (entry.keep || kept.has(handle)) {
      await detach(entry);
      entry.suspended = true;
    } else {
      await detach(entry);
      forget(session.id, handle);
      await chrome.tabs.remove(entry.tabId).catch(() => {});
      closed.push(handle);
    }
  }
  await syncRules();
  record(session.id, "turn ended", "", true);
  return { closed, kept: [...session.tabs.keys()] };
}

async function resumeTurn(session) {
  const resumed = [];
  for (const [handle, entry] of [...session.tabs]) {
    if (!entry.suspended) continue;
    const tab = await chrome.tabs.get(entry.tabId).catch(() => null);
    if (
      !tab ||
      !approved(tab.url || "") ||
      state.handedOff.has(entry.tabId) ||
      state.canceled.has(entry.tabId)
    ) {
      forget(session.id, handle);
      continue;
    }
    entry.suspended = false;
    resumed.push(handle);
  }
  await syncRules();
  return { resumed };
}

async function resumeTakeover(session, params) {
  const entry = entryOf(session, params.tab, { paused: true });
  const request = [...state.requests]
    .reverse()
    .find((r) => r.kind === "takeover" && r.details.handle === entry.handle);
  if (!request || request.status === "pending" || request.status === "user") {
    return {
      outcome: request ? request.status : "pending",
      request: request ? request.id : 0,
    };
  }
  if (request.status !== "resumable")
    throw new Refusal("revoked", "The user kept that tab.");
  const tab = await chrome.tabs.get(entry.tabId).catch(() => null);
  if (!tab) throw new Refusal("revoked", "The tab is gone.");
  if (!approved(tab.url || "")) {
    request.status = "denied";
    await release(session.id, entry.handle);
    throw new Refusal(
      "denied",
      "The tab left the approved sites while the user had it.",
    );
  }
  entry.paused = false;
  request.status = "completed";
  await attach(entry);
  const contextId = await world(entry);
  const passwords = await run(entry, contextId, "__ws.passwords()");
  return {
    outcome: "completed",
    url: tab.url || "",
    title: tab.title || "",
    origin_changed: originOf(tab.url || "") !== entry.pausedOrigin,
    password_fields: passwords,
  };
}

export async function userDone(id, keepIt) {
  const request = state.requests.find((r) => r.id === id && r.status === "user");
  if (!request) throw new Error("That tab is not with the user.");
  if (keepIt) {
    request.status = "canceled";
    const session = state.sessions.get(request.session);
    if (session) await release(session.id, request.details.handle);
    return;
  }
  request.status = "resumable";
}

// -------------------------------------------------------------- share and preview

export async function picker(query) {
  const tabs = await chrome.tabs.query({ windowType: "normal" });
  const text = String(query || "").toLowerCase();
  return tabs
    .filter(
      (t) => !t.incognito && !state.owners.has(t.id) && /^https?:/.test(t.url || ""),
    )
    .filter(
      (t) =>
        !text ||
        (t.title || "").toLowerCase().includes(text) ||
        (t.url || "").toLowerCase().includes(text),
    )
    .slice(0, 50)
    .map((t) => ({
      id: t.id,
      title: t.title || "",
      origin: originOf(t.url || ""),
      favicon: t.favIconUrl || "",
      approved: approved(t.url || ""),
    }));
}

// Chrome captures only a window's visible tab, so a tab in the background has
// no preview: it is marked unavailable, never stood in for by another tab.
export async function preview(tabId) {
  state.previews.clear();
  const tab = await chrome.tabs.get(tabId);
  if (tab.incognito || !tab.active) return { tab: tabId, available: false };
  try {
    const image = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
    const after = await chrome.tabs.get(tabId);
    if (!after.active || after.url !== tab.url) return { tab: tabId, available: false };
    state.previews.set(tabId, { url: tab.url, image });
    return { tab: tabId, available: true, image };
  } catch {
    return { tab: tabId, available: false };
  }
}

export function previewView() {
  const [shown] = [...state.previews.keys()];
  return shown === undefined ? null : { tab: shown };
}

export async function share(tabId, sessionId) {
  const session = state.sessions.get(sessionId);
  if (!session) throw new Error("That session is no longer connected.");
  const tab = await chrome.tabs.get(tabId);
  if (tab.incognito) throw new Error("A private tab cannot be shared.");
  if (!/^https?:/.test(tab.url || ""))
    throw new Error("An internal page cannot be shared.");
  if (state.owners.has(tabId))
    throw new Error("Another session already controls that tab.");
  if (!approved(tab.url)) throw new Error("Approve the tab's site before sharing it.");
  const handle = randomHex(6);
  session.tabs.set(handle, newEntry(tabId, handle, "shared"));
  state.owners.set(tabId, { session: session.id, handle });
  state.canceled.delete(tabId);
  state.handedOff.delete(tabId);
  await syncRules();
  emit(session.id, { kind: "shared", tab: handle });
  record(session.id, "shared", originOf(tab.url), true);
  return handle;
}

export function newEntry(tabId, handle, kind) {
  return {
    tabId,
    handle,
    kind,
    keep: true,
    attached: false,
    listeners: new Set(),
    waits: new Set(),
    mainFrame: null,
    policy: null,
    loader: "",
    inflight: new Set(),
    lastNetwork: 0,
    children: new Map(),
    epoch: 0,
    world: null,
    prepared: "",
    viewport: null,
    suspended: false,
    paused: false,
    subscriptions: [],
    events: [],
    tools: new Map(),
    origin: "",
    cdpHandles: new Map(),
  };
}

// ------------------------------------------------------------- file transfer

async function askUpload(session, params) {
  const entry = entryOf(session, params.tab);
  const control = await page(
    session,
    params,
    `__ws.fileControl(${JSON.stringify(spec(params))})`,
  );
  const tab = await chrome.tabs.get(entry.tabId);
  const limits = {
    max_bytes: Number(params.max_bytes || 10 << 20),
    max_files: Number(params.max_files || 5),
  };
  return pendingOutcome(
    newRequest(session, "upload", `choose files for ${originOf(tab.url || "")}`, {
      handle: entry.handle,
      tabId: entry.tabId,
      origin: originOf(tab.url || ""),
      loader: entry.loader,
      control: control.handle,
      multiple: control.multiple,
      accept: control.accept,
      limits,
    }),
  );
}

// The files the user chose in the extension's controls, for one upload request.
export async function uploadFiles(id, files) {
  const request = state.requests.find(
    (r) => r.id === id && r.kind === "upload" && r.status === "choosing",
  );
  if (!request) throw new Error("That upload is no longer waiting for files.");
  const session = state.sessions.get(request.session);
  const entry = session && session.tabs.get(request.details.handle);
  if (!entry || entry.tabId !== request.details.tabId)
    throw new Error("The tab left the session.");
  if (!files.length) {
    request.status = "canceled";
    return;
  }
  const { max_bytes: maxBytes, max_files: maxFiles } = request.details.limits;
  const total = files.reduce((sum, f) => sum + f.size, 0);
  if (
    files.length > maxFiles ||
    total > maxBytes ||
    (!request.details.multiple && files.length > 1)
  ) {
    request.status = "denied";
    request.result = {
      error: `The selection exceeds the limits: ${maxFiles} file(s), ${maxBytes} bytes.`,
    };
    return;
  }
  await attach(entry);
  const tab = await chrome.tabs.get(entry.tabId);
  if (
    entry.loader !== request.details.loader ||
    originOf(tab.url || "") !== request.details.origin
  ) {
    request.status = "canceled";
    request.result = { error: "The page changed; ask again." };
    return;
  }
  const contextId = await world(entry);
  const located = await send(entry, "Runtime.evaluate", {
    expression: `__ws.element(${JSON.stringify(request.details.control)})`,
    contextId,
  });
  if (located.exceptionDetails) {
    request.status = "canceled";
    request.result = { error: "The file control changed; ask again." };
    return;
  }
  const paths = await store(request.id, files);
  await send(entry, "DOM.setFileInputFiles", {
    files: paths,
    objectId: located.result.objectId,
  });
  request.status = "completed";
  request.result = { files: files.map((f) => ({ name: f.name, size: f.size })) };
  record(session.id, "uploaded", request.details.origin, true);
}

function store(id, files) {
  return new Promise((resolve, reject) => {
    state.stores.set(id, { resolve, reject });
    post({
      type: "store",
      request: id,
      details: { files: files.map(({ name, data }) => ({ name, data })) },
    });
    setTimeout(() => {
      if (state.stores.delete(id))
        reject(new Error("The host did not store the files."));
    }, 30000);
  });
}

// Chrome keeps Page.setDownloadBehavior from extensions ("browser-level"), so
// a download runs through chrome.downloads into a folder of the session's own.
// A named http(s) URL or link on an approved site downloads directly. Any other
// control (a page that builds the file, as a blob or data URL) is clicked, and
// its download is claimed only when Chrome reports it beginning in this tab's
// document (Page.downloadWillBegin) with the same URL chrome.downloads sees.
async function askDownload(session, params) {
  const entry = entryOf(session, params.tab);
  let url = String(params.url || "");
  if (!url && params.locator) {
    url = await page(
      session,
      params,
      `(() => { const el = __ws.element(__ws.target(${JSON.stringify(spec(params))}).handle); return el.href || ''; })()`,
    );
  }
  const generated = Boolean(params.locator) && !/^https?:/.test(url);
  if (!generated && !/^https?:/.test(url))
    throw new Refusal(
      "invalid",
      "Name an http(s) URL or the control that starts the download.",
    );
  if (!generated && !approved(url))
    throw new Refusal("denied", "That download is not on an approved site.");
  const tab = await chrome.tabs.get(entry.tabId);
  const origin = generated ? originOf(tab.url || "") : originOf(url);
  const name = String(params.expected_name || "").slice(0, 120);
  return pendingOutcome(
    newRequest(
      session,
      "download",
      `download ${name || "a file"} from ${origin}${generated ? " (made by the page)" : ""}`,
      {
        handle: entry.handle,
        tabId: entry.tabId,
        origin,
        url: generated ? "" : url,
        locator: generated ? params.locator : null,
        loader: entry.loader,
        deadline_ms: Number(params.deadline_ms || 60000),
        max_bytes: Number(params.max_bytes || 100 << 20),
        name: name.replace(/[^A-Za-z0-9._ -]/g, "_") || "download",
      },
    ),
  );
}

async function runDownload(session, request) {
  const deadline = Date.now() + request.details.deadline_ms;
  const id = request.details.locator
    ? await pageDownload(session, request, deadline)
    : await chrome.downloads.download({
        url: request.details.url,
        filename: `wesearch/${session.id}/${request.details.name}`,
        conflictAction: "uniquify",
        saveAs: false,
      });
  request.result = {
    download: id,
    origin: request.details.origin,
    max_bytes: request.details.max_bytes,
  };
  for (;;) {
    const [item] = await chrome.downloads.search({ id });
    if (!item) throw new Refusal("failed", "Chrome lost the download.");
    if (item.state !== "in_progress") {
      request.status = item.state === "complete" ? "completed" : "failed";
      request.result = {
        ...request.result,
        state: item.state === "complete" ? "completed" : item.state,
        filename: item.filename,
        received_bytes: item.bytesReceived,
        total_bytes: item.totalBytes >= 0 ? item.totalBytes : item.bytesReceived,
        suggested_filename: item.filename.split(/[\\/]/).pop(),
      };
      return;
    }
    if (
      item.bytesReceived > request.details.max_bytes ||
      Date.now() > deadline ||
      request.status === "canceled"
    ) {
      await chrome.downloads.cancel(id).catch(() => {});
      request.status = "failed";
      request.result = {
        ...request.result,
        state:
          item.bytesReceived > request.details.max_bytes ? "oversized" : "canceled",
      };
      return;
    }
    await sleep(100);
  }
}

async function pageDownload(session, request, deadline) {
  const entry = entryOf(session, request.details.handle);
  await attach(entry);
  if (entry.loader !== request.details.loader) {
    throw new Refusal(
      "stale",
      "The page changed while the download waited for approval.",
    );
  }
  let began = null;
  const listener = (method, event, source) => {
    if (
      !source.sessionId &&
      method === "Page.downloadWillBegin" &&
      event.frameId === entry.mainFrame
    ) {
      began ||= event;
    }
  };
  let claimed = null;
  // Every download in the profile passes here while the click runs; only the
  // one this tab's document began is renamed into the session's folder.
  const name = (item, suggest) => {
    (async () => {
      const until = Date.now() + 2000;
      while (!began && Date.now() < until) await sleep(20);
      if (began && !claimed && item.url === began.url) {
        claimed = item.id;
        const leaf = (began.suggestedFilename || request.details.name).replace(
          /[^A-Za-z0-9._ -]/g,
          "_",
        );
        suggest({
          filename: `wesearch/${session.id}/${leaf || "download"}`,
          conflictAction: "uniquify",
        });
      } else {
        suggest();
      }
    })();
    return true;
  };
  entry.listeners.add(listener);
  chrome.downloads.onDeterminingFilename.addListener(name);
  try {
    const target = await actionTarget(
      session,
      { tab: entry.handle, locator: request.details.locator },
      entry,
    );
    await pointer(session, { tab: entry.handle, x: target.x, y: target.y }, "click_at");
    while (claimed === null) {
      if (Date.now() > deadline) {
        throw new Refusal(
          "unsupported",
          "No download began in this tab's document that Chrome could attribute.",
        );
      }
      await sleep(50);
    }
    return claimed;
  } finally {
    entry.listeners.delete(listener);
    chrome.downloads.onDeterminingFilename.removeListener(name);
  }
}

async function listAssets(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const { frameTree } = await send(entry, "Page.getResourceTree");
  const assets = [];
  entry.assets = new Map();
  const walk = (node) => {
    if (!approved(node.frame.url)) return;
    for (const resource of node.resources || []) {
      if (resource.failed || resource.canceled || !approved(resource.url)) continue;
      const id = `${entry.loader}:${assets.length}`;
      entry.assets.set(id, {
        frameId: node.frame.id,
        url: resource.url,
        type: resource.type,
        mime: resource.mimeType,
      });
      const parsed = new URL(resource.url);
      assets.push({
        id,
        type: resource.type,
        media_type: resource.mimeType,
        size: resource.contentSize ?? null,
        source: parsed.origin + parsed.pathname,
      });
    }
    for (const child of node.childFrames || []) walk(child);
  };
  walk(frameTree);
  return { assets };
}

async function askExport(session, params) {
  const entry = entryOf(session, params.tab);
  const ids = (params.ids || []).map(String);
  if (!ids.length) throw new Refusal("invalid", "Choose assets to export.");
  const tab = await chrome.tabs.get(entry.tabId);
  return pendingOutcome(
    newRequest(
      session,
      "export",
      `export ${ids.length} asset(s) from ${originOf(tab.url || "")}`,
      {
        handle: entry.handle,
        tabId: entry.tabId,
        origin: originOf(tab.url || ""),
        ids,
        limits: {
          max_bytes: Number(params.max_bytes || 50 << 20),
          max_files: Number(params.max_files || 50),
        },
      },
    ),
  );
}

async function exportAssets(session, details) {
  const entry = entryOf(session, details.handle);
  await attach(entry);
  const items = [];
  let total = 0;
  for (const id of details.ids.slice(0, details.limits.max_files)) {
    const asset = entry.assets && entry.assets.get(id);
    if (!asset || !id.startsWith(`${entry.loader}:`)) {
      items.push({ id, status: "expired" });
      continue;
    }
    try {
      const { content, base64Encoded } = await send(entry, "Page.getResourceContent", {
        frameId: asset.frameId,
        url: asset.url,
      });
      const data = base64Encoded
        ? content
        : btoa(unescape(encodeURIComponent(content)));
      const size =
        Math.floor((data.length * 3) / 4) -
        (data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0);
      if (total + size > details.limits.max_bytes) {
        items.push({ id, status: "oversized", size });
        continue;
      }
      total += size;
      const parsed = new URL(asset.url);
      items.push({
        id,
        status: "ok",
        media_type: asset.mime,
        size,
        data,
        source: parsed.origin + parsed.pathname,
      });
    } catch {
      items.push({ id, status: "unavailable" });
    }
  }
  for (const id of details.ids.slice(details.limits.max_files))
    items.push({ id, status: "oversized" });
  return { items };
}

// ----------------------------------------------------------- profile data

async function profileRead(session, category, params) {
  if (!state.settings.grants[category]) {
    const pending = state.requests.find(
      (r) =>
        r.session === session.id &&
        r.kind === "grant" &&
        r.details.category === category &&
        r.status === "pending",
    );
    if (pending) return pendingOutcome(pending);
    return pendingOutcome(
      newRequest(
        session,
        "grant",
        `read your ${category.replace("_", " ")} in ${state.settings.label}`,
        { category },
      ),
    );
  }
  const limit = Math.max(1, Math.min(Number(params.limit || 25), 200));
  const text = String(params.text || "").toLowerCase();
  switch (category) {
    case "tabs": {
      const windows = (
        await chrome.windows.getAll({ populate: true, windowTypes: ["normal"] })
      ).filter((w) => !w.incognito);
      const groups = await chrome.tabGroups.query({});
      const named = new Map(groups.map((g) => [g.id, g.title || ""]));
      const tabs = [];
      for (const w of windows) {
        if (
          params.window !== undefined &&
          refOf(session, "window", w.id, w) !== params.window
        )
          continue;
        for (const t of w.tabs) {
          if (params.group !== undefined && named.get(t.groupId) !== params.group)
            continue;
          if (
            text &&
            !(t.title || "").toLowerCase().includes(text) &&
            !(t.url || "").toLowerCase().includes(text)
          )
            continue;
          tabs.push({
            ref: refOf(session, "tab", t.id, t),
            window: refOf(session, "window", w.id, w),
            title: t.title || "",
            url: t.url || "",
            active: t.active,
            pinned: t.pinned,
            group: t.groupId >= 0 ? named.get(t.groupId) : null,
            window_focused: w.focused,
          });
        }
      }
      return {
        outcome: "completed",
        tabs: tabs.slice(0, limit),
        truncated: tabs.length > limit,
      };
    }
    case "history": {
      const results = await chrome.history.search({
        text,
        maxResults: limit,
        startTime: Number(params.start_time || 0),
        endTime: Number(params.end_time || Date.now()),
      });
      return {
        outcome: "completed",
        items: results
          .sort((a, b) => b.lastVisitTime - a.lastVisitTime)
          .map((h) => ({
            title: h.title || "",
            url: h.url || "",
            last_visit: h.lastVisitTime,
          })),
      };
    }
    case "bookmarks": {
      const node = (b) => ({
        id: b.id,
        title: b.title,
        ...(b.url ? { url: b.url } : { folder: true }),
        parent: b.parentId,
        ...(b.children ? { children: b.children.slice(0, limit).map(node) } : {}),
      });
      if (params.search)
        return {
          outcome: "completed",
          items: (await chrome.bookmarks.search(String(params.search)))
            .slice(0, limit)
            .map(node),
        };
      const tree = params.id
        ? await chrome.bookmarks.getSubTree(String(params.id))
        : await chrome.bookmarks.getTree();
      return { outcome: "completed", items: tree.map(node) };
    }
    case "recent": {
      const items = await chrome.sessions.getRecentlyClosed({
        maxResults: Math.min(limit, 25),
      });
      return {
        outcome: "completed",
        items: items.map((s) =>
          s.tab
            ? {
                kind: "tab",
                title: s.tab.title || "",
                url: s.tab.url || "",
                closed: s.lastModified,
              }
            : {
                kind: "window",
                tabs: (s.window.tabs || []).length,
                closed: s.lastModified,
              },
        ),
      };
    }
    case "top_sites": {
      const sites = await chrome.topSites.get();
      return {
        outcome: "completed",
        items: sites.slice(0, limit).map((s) => ({ title: s.title, url: s.url })),
      };
    }
    default:
      throw new Refusal("invalid", "Unknown category.");
  }
}

function refOf(session, kind, id, snapshot) {
  session.refs ||= new Map();
  for (const [ref, value] of session.refs)
    if (value.kind === kind && value.id === id) {
      value.snapshot = snapshotOfTarget(kind, snapshot);
      return ref;
    }
  const ref = `${kind}:${randomHex(4)}`;
  session.refs.set(ref, { kind, id, snapshot: snapshotOfTarget(kind, snapshot) });
  return ref;
}

function snapshotOfTarget(kind, value) {
  return kind === "tab"
    ? {
        url: value.url,
        windowId: value.windowId,
        index: value.index,
        groupId: value.groupId,
        pinned: value.pinned,
      }
    : { state: value.state, focused: value.focused };
}

async function askBookmarkChange(session, params) {
  if (!state.settings.grants.bookmarks)
    return await profileRead(session, "bookmarks", params);
  const change = params.change || {};
  const action = String(change.action || "");
  if (!["create", "update", "move", "remove"].includes(action))
    throw new Refusal("invalid", "A change creates, updates, moves, or removes.");
  if (change.url !== undefined && !/^https?:\/\//.test(String(change.url)))
    throw new Refusal("invalid", "A bookmark URL is http or https.");
  if (change.id && ["0", "1", "2", "3"].includes(String(change.id)))
    throw new Refusal("invalid", "That bookmark folder is protected.");
  let before = null;
  if (change.id) {
    const [node] = await chrome.bookmarks.get(String(change.id)).catch(() => [null]);
    if (!node) throw new Refusal("invalid", "No such bookmark.");
    before = {
      title: node.title,
      url: node.url || null,
      parentId: node.parentId,
      index: node.index,
    };
    if (action === "remove" && !node.url) {
      const children = await chrome.bookmarks.getChildren(node.id);
      if (children.length)
        throw new Refusal("invalid", "A folder that is not empty is never removed.");
    }
  }
  const summary = `${action} bookmark ${change.title || change.id || ""}`.trim();
  return pendingOutcome(
    newRequest(session, "bookmark_change", summary, { change, before }),
  );
}

async function applyBookmarkChange({ change, before }) {
  if (change.id) {
    const [node] = await chrome.bookmarks.get(String(change.id)).catch(() => [null]);
    if (
      !node ||
      node.title !== before.title ||
      (node.url || null) !== before.url ||
      node.parentId !== before.parentId ||
      node.index !== before.index
    ) {
      throw new Refusal("stale", "The bookmark changed while the request waited.");
    }
  }
  switch (change.action) {
    case "create": {
      const made = await chrome.bookmarks.create({
        parentId: change.parent ? String(change.parent) : undefined,
        title: String(change.title || ""),
        ...(change.url ? { url: String(change.url) } : {}),
      });
      return { id: made.id };
    }
    case "update":
      await chrome.bookmarks.update(String(change.id), {
        ...(change.title !== undefined ? { title: String(change.title) } : {}),
        ...(change.url !== undefined ? { url: String(change.url) } : {}),
      });
      return { id: String(change.id) };
    case "move":
      await chrome.bookmarks.move(String(change.id), {
        parentId: String(change.parent),
        ...(change.index !== undefined ? { index: Number(change.index) } : {}),
      });
      return { id: String(change.id) };
    default:
      await chrome.bookmarks.remove(String(change.id));
      return { id: String(change.id) };
  }
}

async function notify(session, params) {
  if (!state.settings.grants.notifications)
    return await profileRead(session, "notifications", params);
  const title = String(params.title || "").slice(0, 64);
  const message = String(params.message || "").slice(0, 256);
  if (!title || !message)
    throw new Refusal("invalid", "A notification has a title and a message.");
  if ((await chrome.notifications.getPermissionLevel()) !== "granted")
    return { outcome: "denied", reason: "Chrome blocks notifications." };
  const now = Date.now();
  session.notified ||= [];
  session.notified = session.notified.filter((n) => now - n.time < 300000);
  if (session.notified.some((n) => n.title === title && n.message === message))
    return { outcome: "denied", reason: "duplicate" };
  if (session.notified.filter((n) => now - n.time < 60000).length >= NOTIFY_PER_MINUTE)
    return { outcome: "denied", reason: "rate limited" };
  session.notified.push({ title, message, time: now });
  const id = await chrome.notifications.create({
    type: "basic",
    iconUrl: "icon.png",
    title: `${session.label}: ${title}`,
    message,
  });
  record(session.id, "notified", "", true);
  return { outcome: "completed", notification: id };
}

async function askLayout(session, params) {
  const changes = Array.isArray(params.changes) ? params.changes : [];
  if (!changes.length) throw new Refusal("invalid", "List the layout changes.");
  const targets = [];
  for (const change of changes) {
    for (const ref of [change.tab, change.window].filter(Boolean)) {
      const target = session.refs && session.refs.get(String(ref));
      if (!target)
        throw new Refusal("invalid", `Unknown target ${ref}; query tabs first.`);
      targets.push(ref);
    }
  }
  const summary = changes
    .map((c) => `${c.kind} ${c.tab || c.window || c.group || ""}`.trim())
    .join("; ")
    .slice(0, 300);
  return pendingOutcome(newRequest(session, "layout", summary, { changes, targets }));
}

async function applyLayout(session, { changes, targets }) {
  for (const ref of targets) {
    const target = session.refs.get(ref);
    const now =
      target.kind === "tab"
        ? await chrome.tabs.get(target.id).catch(() => null)
        : await chrome.windows.get(target.id).catch(() => null);
    if (
      !now ||
      now.incognito ||
      JSON.stringify(snapshotOfTarget(target.kind, now)) !==
        JSON.stringify(target.snapshot)
    ) {
      throw new Refusal("stale", "A target changed while the request waited.");
    }
  }
  const done = [];
  for (const change of changes) {
    const tab = change.tab ? session.refs.get(String(change.tab)).id : null;
    const window = change.window ? session.refs.get(String(change.window)).id : null;
    const owner = tab !== null ? state.owners.get(tab) : null;
    const before =
      tab !== null ? snapshotOfTarget("tab", await chrome.tabs.get(tab)) : null;
    switch (change.kind) {
      case "move_tab":
        await chrome.tabs.move(tab, {
          index: Number(change.index ?? -1),
          ...(window !== null ? { windowId: window } : {}),
        });
        break;
      case "pin":
      case "unpin":
        await chrome.tabs.update(tab, { pinned: change.kind === "pin" });
        break;
      case "close_tab":
        if (owner)
          throw new Refusal(
            "invalid",
            "A tab a session controls is not closed this way.",
          );
        await chrome.tabs.remove(tab);
        break;
      case "group": {
        const groupId = await chrome.tabs.group({ tabIds: [tab] });
        if (change.title !== undefined || change.color !== undefined) {
          await chrome.tabGroups.update(groupId, {
            ...(change.title !== undefined ? { title: String(change.title) } : {}),
            ...(change.color ? { color: String(change.color) } : {}),
          });
        }
        break;
      }
      case "ungroup":
        await chrome.tabs.ungroup(tab);
        break;
      case "update_group": {
        const tabInfo = await chrome.tabs.get(tab);
        const group = await chrome.tabGroups.get(tabInfo.groupId);
        if (group.shared)
          throw new Refusal("invalid", "A shared Chrome group is not changed.");
        await chrome.tabGroups.update(group.id, {
          ...(change.title !== undefined ? { title: String(change.title) } : {}),
          ...(change.color ? { color: String(change.color) } : {}),
          ...(change.collapsed !== undefined
            ? { collapsed: Boolean(change.collapsed) }
            : {}),
        });
        break;
      }
      case "new_window": {
        const made = await chrome.windows.create({
          ...(tab !== null ? { tabId: tab } : {}),
          focused: false,
          incognito: false,
        });
        done.push({
          kind: change.kind,
          window: refOf(session, "window", made.id, made),
        });
        continue;
      }
      case "focus_window":
        await chrome.windows.update(window, { focused: true });
        break;
      case "window_bounds":
        await chrome.windows.update(window, {
          left: change.left,
          top: change.top,
          width: change.width,
          height: change.height,
          state: "normal",
        });
        break;
      case "window_state":
        if (!["minimized", "maximized", "normal", "fullscreen"].includes(change.state))
          throw new Refusal("invalid", "Unknown window state.");
        await chrome.windows.update(window, { state: change.state });
        break;
      default:
        throw new Refusal("invalid", `Unknown layout change ${change.kind}.`);
    }
    const after = tab !== null ? await chrome.tabs.get(tab).catch(() => null) : null;
    if (after)
      session.refs.get(String(change.tab)).snapshot = snapshotOfTarget("tab", after);
    record(session.id, `layout: ${change.kind}`, "", true);
    state.audit.push({
      time: new Date().toISOString(),
      session: session.label,
      profile: state.settings.label,
      change: change.kind,
      before,
      after: after ? snapshotOfTarget("tab", after) : null,
      ok: true,
    });
    if (state.audit.length > 200) state.audit.shift();
    done.push({ kind: change.kind });
  }
  return { changes: done };
}

// ---------------------------------------------------------- direct DevTools

function cdpTargets(session, params) {
  const entry = entryOf(session, params.tab);
  if (!entry.attached)
    throw new Refusal("scope", "Act on the tab first; its debugger is not attached.");
  entry.cdpHandles ||= new Map();
  const handles = [{ target: cdpHandle(entry, "tab", null), type: "page", url: "" }];
  for (const child of entry.children.values()) {
    handles.push({
      target: cdpHandle(entry, "child", child.sessionId),
      type: child.type,
      url: child.url,
    });
  }
  return { targets: handles };
}

function cdpHandle(entry, kind, sessionId) {
  for (const [handle, value] of entry.cdpHandles) {
    if (
      value.kind === kind &&
      value.sessionId === sessionId &&
      value.epoch === entry.epoch
    )
      return handle;
  }
  const handle = `cdp:${randomHex(8)}`;
  entry.cdpHandles.set(handle, { kind, sessionId, epoch: entry.epoch });
  return handle;
}

function resolveCdp(session, value) {
  if (value === "root")
    throw new Refusal(
      "scope",
      "The browser root of a shared profile is never exposed.",
    );
  for (const entry of session.tabs.values()) {
    const found = entry.cdpHandles && entry.cdpHandles.get(String(value));
    if (found) {
      if (
        found.epoch !== entry.epoch ||
        !entry.attached ||
        entry.paused ||
        entry.suspended
      ) {
        throw new Refusal("revoked", "That target handle is no longer valid.");
      }
      if (
        found.kind === "child" &&
        ![...entry.children.values()].some((c) => c.sessionId === found.sessionId)
      ) {
        throw new Refusal("revoked", "That child target is gone.");
      }
      return {
        entry,
        target:
          found.kind === "tab"
            ? { tabId: entry.tabId }
            : { tabId: entry.tabId, sessionId: found.sessionId },
      };
    }
  }
  throw new Refusal("not_owned", "That target handle is not one this session holds.");
}

async function cdpSend(session, params) {
  const method = String(params.method || "");
  const domain = method.split(".")[0];
  if (!/^[A-Z][A-Za-z]+\.[a-z][A-Za-z]+$/.test(method))
    throw new Refusal("invalid", "A method is Domain.command.");
  const { entry, target } = resolveCdp(session, params.target);
  if (BLOCKED_DOMAINS.has(domain) || BLOCKED_METHODS.has(method)) {
    throw new Refusal(
      "scope",
      `${method} would reach past this tab's ownership, site, or file policy.`,
    );
  }
  const commandParams = params.params || {};
  if (method === "Page.navigate" && !approved(String(commandParams.url || ""))) {
    throw new Refusal("denied", "That page is not on an approved site.");
  }
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  try {
    return {
      result: await within(
        deadline,
        chrome.debugger.sendCommand(target, method, commandParams),
        entry,
      ),
    };
  } catch (error) {
    if (error instanceof Refusal) throw error;
    throw new Refusal("protocol", String(error.message || error));
  }
}

function cdpSubscribe(session, params) {
  const { entry, target } = resolveCdp(session, params.target);
  const prefixes = (params.events || []).map(String);
  entry.subscriptions = entry.subscriptions.filter(
    (s) => s.sessionId !== (target.sessionId || null),
  );
  entry.subscriptions.push({
    sessionId: target.sessionId || null,
    prefixes,
    handle: String(params.target),
  });
  return { subscribed: prefixes };
}

export function cdpEvent(entry, method, params, source) {
  for (const subscription of entry.subscriptions) {
    if ((source.sessionId || null) !== subscription.sessionId) continue;
    if (!subscription.prefixes.some((p) => method.startsWith(p))) continue;
    entry.events.push({ target: subscription.handle, method, params });
    if (entry.events.length > MAX_CDP_EVENTS) entry.events.shift();
  }
}

function cdpEvents(session, params) {
  const { entry } = resolveCdp(session, params.target);
  const events = entry.events.filter((e) => e.target === String(params.target));
  entry.events = entry.events.filter((e) => e.target !== String(params.target));
  return { events };
}

// ------------------------------------------------------------------- WebMCP

// Tools come from the document's own `document.modelContext` (getTools and
// executeTool), read in the session's isolated world. Each discovery records
// the registration's exact metadata and the document's tool-change count; a
// call re-reads both, so a navigation, unregister, or replacement since
// discovery -- even by an identical tool -- makes the handle stale.
const WEBMCP = String.raw`(() => {
  const mc = document.modelContext;
  if (!mc) return null;
  if (!globalThis.__wsTools) {
    globalThis.__wsTools = { changes: 0 };
    mc.addEventListener('toolchange', () => { globalThis.__wsTools.changes += 1; });
  }
  return mc;
})()`;

async function webmcpTools(session, params) {
  const entry = entryOf(session, params.tab);
  const listed = await page(
    session,
    params,
    `(async () => { const mc = ${WEBMCP}; if (!mc) return null;
      const tools = await mc.getTools();
      return { changes: __wsTools.changes, tools: tools.filter((t) => t.origin === location.origin).map((t) => ({
        name: t.name, description: t.description || '', input_schema: t.inputSchema || {},
        annotations: t.annotations || {}, origin: t.origin,
        fingerprint: JSON.stringify([t.name, t.description, t.inputSchema, t.annotations]) })) }; })()`,
  );
  if (listed === null) {
    throw new Refusal(
      "unsupported",
      "This browser does not expose WebMCP to this page.",
    );
  }
  entry.tools = new Map();
  const tools = listed.tools.map((tool) => {
    const handle = `tool:${randomHex(6)}`;
    entry.tools.set(handle, { ...tool, loader: entry.loader, changes: listed.changes });
    return {
      handle,
      name: tool.name,
      description: tool.description,
      input_schema: tool.input_schema,
      origin: tool.origin,
      consequential: Boolean(tool.annotations.consequentialHint),
      untrusted: true,
    };
  });
  return { document: entry.loader, tools };
}

async function webmcpCall(session, params) {
  const entry = entryOf(session, params.tab);
  const handle = String(params.tool || "");
  const tool = entry.tools.get(handle);
  if (!tool || tool.loader !== entry.loader) {
    throw new Refusal(
      "stale",
      "stale: That tool is not registered in this document; discover tools again.",
    );
  }
  const input = params.input || {};
  validate(tool.input_schema, input);
  const call = JSON.stringify([handle, input]);
  if (tool.annotations.consequentialHint) {
    const approvedRequest = state.requests.find(
      (r) =>
        r.id === Number(params.approved_request || 0) &&
        r.session === session.id &&
        r.kind === "tool" &&
        r.details.call === call,
    );
    if (!approvedRequest) {
      return pendingOutcome(
        newRequest(session, "tool", `run ${tool.name} on ${tool.origin}`, {
          handle: entry.handle,
          origin: tool.origin,
          call,
        }),
      );
    }
    if (approvedRequest.status !== "completed") {
      throw new Refusal("denied", `That tool call is ${approvedRequest.status}.`);
    }
    approvedRequest.status = "used";
  }
  const outcome = await page(
    session,
    params,
    `(async () => { const mc = ${WEBMCP};
      const tools = mc ? await mc.getTools() : [];
      const found = tools.find((t) => t.origin === location.origin && t.name === ${JSON.stringify(tool.name)});
      if (!found || __wsTools.changes !== ${tool.changes}
        || JSON.stringify([found.name, found.description, found.inputSchema, found.annotations]) !== ${JSON.stringify(tool.fingerprint)}) {
        throw new Error('stale:That tool was removed or replaced since discovery; discover tools again.');
      }
      try {
        const result = await mc.executeTool(found, ${JSON.stringify(input)});
        const text = JSON.stringify(result === undefined ? null : result);
        if (text === undefined || text.length > 65536) return { error: 'The tool result is not a bounded JSON value.' };
        return { output: JSON.parse(text) };
      } catch (error) { return { error: String(error && error.message || error).slice(0, 2000) }; } })()`,
  );
  return { ...outcome, untrusted: true };
}

function validate(schema, input) {
  if (schema.type === "object" || schema.properties) {
    if (typeof input !== "object" || input === null || Array.isArray(input))
      throw new Refusal("invalid", "The tool takes an object.");
    for (const name of schema.required || [])
      if (!(name in input)) throw new Refusal("invalid", `The tool needs ${name}.`);
    for (const [name, value] of Object.entries(input)) {
      const property = (schema.properties || {})[name];
      if (!property) {
        if (schema.additionalProperties === false)
          throw new Refusal("invalid", `The tool takes no ${name}.`);
        continue;
      }
      const kinds = {
        string: "string",
        number: "number",
        integer: "number",
        boolean: "boolean",
        object: "object",
        array: "object",
      };
      if (property.type && typeof value !== kinds[property.type])
        throw new Refusal("invalid", `${name} must be a ${property.type}.`);
      if (property.enum && !property.enum.includes(value))
        throw new Refusal("invalid", `${name} is not an allowed value.`);
    }
  }
}

export function grantsView() {
  return CATEGORIES.map((category) => ({
    category,
    granted: Boolean(state.settings.grants[category]),
  }));
}

export async function revokeGrant(category) {
  state.settings.grants[category] = false;
  await save();
  record("", `revoked: ${category}`, "", true);
}
