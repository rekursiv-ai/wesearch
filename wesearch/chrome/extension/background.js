// The wesearch browser bridge's service worker.
//
// Sessions reach this worker only through the native host the user connected
// from this profile. Each session controls only tabs it created; every agent
// tab's requests pass the user's site approvals (declarativeNetRequest, which
// applies to the tab whether or not a debugger is attached) and, while the
// debugger is attached, a per-request address check the session answers.

import {
  cancelSessionRequests,
  cdpEvent,
  decide,
  grantsView,
  hideCursor,
  newEntry,
  picker,
  preview,
  previewView,
  requestsView,
  revokeGrant,
  share,
  showCursor,
  uploadFiles,
  userDone,
  workflow,
} from "./workflows.js";

const HOST = "ai.rekursiv.wesearch";
const ALL_TYPES = [
  "main_frame",
  "sub_frame",
  "stylesheet",
  "script",
  "image",
  "font",
  "object",
  "xmlhttprequest",
  "ping",
  "csp_report",
  "media",
  "websocket",
  "webtransport",
  "webbundle",
  "other",
];
const MAX_ACTIVITY = 200;
const BLOCK_RULE = 1;
const POPUP_RULE = 2;
const FIRST_ALLOW_RULE = 10;
const KEYS = {
  Enter: { code: "Enter", keyCode: 13, text: "\r" },
  Tab: { code: "Tab", keyCode: 9 },
  Escape: { code: "Escape", keyCode: 27 },
  Backspace: { code: "Backspace", keyCode: 8 },
  Delete: { code: "Delete", keyCode: 46 },
  ArrowLeft: { code: "ArrowLeft", keyCode: 37 },
  ArrowRight: { code: "ArrowRight", keyCode: 39 },
  ArrowUp: { code: "ArrowUp", keyCode: 38 },
  ArrowDown: { code: "ArrowDown", keyCode: 40 },
};

class Refusal extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

const state = {
  port: null,
  status: "disconnected",
  settings: {
    profile: "",
    label: "",
    paired: false,
    allowAll: false,
    approved: [],
    denied: [],
    grants: {},
    cursor: true,
  },
  activity: [],
  sessions: new Map(),
  owners: new Map(), // Chrome tab id -> { session, handle }
  known: new Set(), // Tabs the popup guard leaves alone.
  popups: new Set(), // Tabs agent pages opened, closed on sight.
  decisions: new Map(), // request id -> resolve
  approvals: [], // { id, origin, session, label, time }
  guardedTabs: new Set(), // Tabs with request interception installed.
  autoAllowedTabs: new Set(),
  nextRequest: 1,
  nextApproval: 1,
  canceled: new Set(), // Tabs whose debugger the user canceled.
  handedOff: new Set(), // Tabs a session handed back; only a new share reaches them.
  requests: [], // Consent requests: focus, takeover, uploads, downloads, grants, ...
  nextRequestId: 1,
  previews: new Map(), // tab id -> { url, image }, for the user's picker only
  stores: new Map(), // upload request id -> the host's pending reply
  audit: [], // Layout changes, with before and after
};

const ready = (async () => {
  const stored = await chrome.storage.local.get(["settings", "activity"]);
  Object.assign(state.settings, stored.settings || {});
  state.settings.grants ||= {};
  state.activity = stored.activity || [];
  if (!state.settings.profile) {
    state.settings.profile = randomHex(8);
    state.settings.label = state.settings.label || "Chrome profile";
    await save();
  }
  for (const tab of await chrome.tabs.query({})) state.known.add(tab.id);
  // A restarted worker owns no session: a debugger its predecessor left
  // attached would hold the tab's requests with nobody to judge them.
  // Chrome names no attacher, and detaches only its own: try every attached tab.
  for (const target of await chrome.debugger.getTargets()) {
    if (target.attached && target.tabId) {
      await chrome.debugger.detach({ tabId: target.tabId }).catch(() => {});
    }
  }
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: (await chrome.declarativeNetRequest.getSessionRules()).map(
      (r) => r.id,
    ),
  });
  if (state.settings.paired) connect();
})();

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  // Only this extension's own pages: no content script or site can reach here.
  if (
    sender.id !== chrome.runtime.id ||
    !String(sender.url || "").startsWith(chrome.runtime.getURL(""))
  ) {
    return false;
  }
  ready
    .then(() => control(message))
    .then(reply, (error) => reply({ error: String(error.message || error) }));
  return true;
});

chrome.tabs.onCreated.addListener((tab) => {
  if (state.owners.has(tab.id)) return;
  if (tab.openerTabId === undefined) {
    state.known.add(tab.id);
    syncRules().catch(() => {});
    return;
  }
  // A popup an agent tab opened stays unknown, so the guard blocks it; the
  // navigation-target event below closes it.
  setTimeout(() => {
    if (!state.owners.has(tab.id) && !state.popups.has(tab.id)) {
      state.known.add(tab.id);
      syncRules().catch(() => {});
    }
  }, 300);
});

chrome.webNavigation.onCreatedNavigationTarget.addListener((details) => {
  const source = state.owners.get(details.sourceTabId);
  if (!source) return;
  state.popups.add(details.tabId);
  chrome.tabs.remove(details.tabId).catch(() => {});
  emit(source.session, {
    kind: "popup_blocked",
    tab: source.handle,
    origin: originOf(details.url),
  });
  record(source.session, "popup blocked", originOf(details.url), false);
});

chrome.tabs.onUpdated.addListener((tabId, change) => {
  if (change.url !== undefined) state.previews.delete(tabId);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  state.known.delete(tabId);
  state.popups.delete(tabId);
  state.previews.delete(tabId);
  const owned = state.owners.get(tabId);
  if (owned) {
    forget(owned.session, owned.handle);
    emit(owned.session, { kind: "tab_closed", tab: owned.handle });
  }
});

chrome.debugger.onDetach.addListener((source, reason) => {
  const owned = state.owners.get(source.tabId);
  if (!owned) return;
  const entry = state.sessions.get(owned.session)?.tabs.get(owned.handle);
  if (entry) entry.attached = false;
  if (state.guardedTabs.delete(source.tabId)) syncRules().catch(() => {});
  if (reason === "canceled_by_user") {
    // The user took control back: revoke, and never reattach without a new grant.
    state.canceled.add(source.tabId);
    rejectWaits(
      entry,
      new Refusal("revoked", "The user canceled control of this tab in Chrome."),
    );
    release(owned.session, owned.handle).catch(() => {});
    emit(owned.session, { kind: "revoked", tab: owned.handle, reason });
  }
});

chrome.debugger.onEvent.addListener((source, method, params) => {
  const owned = state.owners.get(source.tabId);
  if (!owned) return;
  const entry = state.sessions.get(owned.session)?.tabs.get(owned.handle);
  if (!entry) return;
  if (method === "Fetch.requestPaused") {
    judge(owned.session, owned.handle, entry, source, params);
    return;
  }
  if (method === "Target.attachedToTarget") {
    adopt(entry, source, params).catch(() => {});
  } else if (method === "Target.detachedFromTarget") {
    entry.children.delete(params.sessionId);
  } else if (
    method === "Page.frameNavigated" &&
    !params.frame.parentId &&
    !source.sessionId
  ) {
    entry.loader = params.frame.loaderId;
    entry.origin = originOf(params.frame.url);
    entry.tools.clear();
    entry.assets = null;
  } else if (method === "Network.requestWillBeSent" && !source.sessionId) {
    entry.inflight.add(params.requestId);
    entry.lastNetwork = Date.now();
  } else if (
    (method === "Network.loadingFinished" || method === "Network.loadingFailed") &&
    !source.sessionId
  ) {
    entry.inflight.delete(params.requestId);
    entry.lastNetwork = Date.now();
  }
  cdpEvent(entry, method, params, source);
  for (const listener of [...entry.listeners]) listener(method, params, source);
});

// ---------------------------------------------------------------- connection

function connect() {
  if (state.port) return;
  state.status = "connecting";
  const port = chrome.runtime.connectNative(HOST);
  state.port = port;
  port.onMessage.addListener((frame) => onFrame(frame).catch(() => {}));
  port.onDisconnect.addListener(() => {
    if (state.port !== port) return;
    state.port = null;
    state.status = chrome.runtime.lastError
      ? `unavailable: ${chrome.runtime.lastError.message}`
      : "disconnected";
    revokeAll("disconnect").catch(() => {});
    badge();
  });
  post({ type: "hello", profile: state.settings.profile, label: state.settings.label });
  state.status = "connected";
  badge();
}

function disconnect() {
  const port = state.port;
  state.port = null;
  state.status = "disconnected";
  if (port) port.disconnect();
  return revokeAll("disconnect").then(badge);
}

function post(frame) {
  if (state.port) state.port.postMessage(frame);
}

async function onFrame(frame) {
  if (frame.type === "stored") {
    const waiter = state.stores.get(frame.request);
    if (waiter) {
      state.stores.delete(frame.request);
      if (frame.value && Array.isArray(frame.value.paths))
        waiter.resolve(frame.value.paths);
      else waiter.reject(new Error("The host could not store the files."));
    }
    return;
  }
  if (frame.type === "decision") {
    const resolve = state.decisions.get(frame.request);
    if (resolve) {
      state.decisions.delete(frame.request);
      resolve(frame.allow === true);
    }
    return;
  }
  if (frame.type !== "call") return;
  try {
    const value = await dispatch(frame.session, frame.op, frame.params || {});
    post({ type: "result", call: frame.call, ok: true, value: value || {} });
  } catch (error) {
    post({
      type: "result",
      call: frame.call,
      ok: false,
      error: {
        code: error.code || "failed",
        message: String(error.message || error),
        ...(typeof error.status === "number" ? { status: error.status } : {}),
      },
    });
  }
}

function emit(session, event) {
  if (state.sessions.has(session)) post({ type: "event", session, event });
}

// ------------------------------------------------------------------ sessions

async function dispatch(id, op, params) {
  await ready;
  if (op === "session.open") {
    state.sessions.set(id, {
      id,
      label: String(params.label || "agent").slice(0, 60),
      groupId: null,
      tabs: new Map(),
      opened: Date.now(),
    });
    badge();
    return {};
  }
  const session = state.sessions.get(id);
  if (!session) throw new Refusal("revoked", "This session is no longer connected.");
  switch (op) {
    case "session.end":
      await endSession(session, params.reason === "drop" ? "drop" : "end");
      return {};
    case "tabs":
      return {
        tabs: await Promise.all(
          [...session.tabs.keys()].map((handle) => describe(session, handle)),
        ),
      };
    case "tab.open":
      return await openTab(session, params);
    case "tab.navigate":
      return await navigateTab(session, params);
    case "tab.info":
      return await describe(session, params.tab);
    case "tab.evaluate":
      return await evaluate(session, params);
    case "tab.input":
      return await input(session, params);
    case "tab.drag":
      return await drawn(session, params, drag);
    case "tab.ready":
      return await settle(session, params);
    case "tab.screenshot":
      return await drawn(session, params, screenshot);
    case "tab.close":
      return await closeTab(session, params);
    case "workflow":
      return await workflow(session, String(params.operation || ""), params);
    default:
      throw new Refusal("unsupported", `The extension backend does not support ${op}.`);
  }
}

async function endSession(session, reason) {
  cancelSessionRequests(session.id);
  for (const [handle, entry] of [...session.tabs]) {
    await hideCursor(entry);
    if (reason === "end" && entry.kind === "temporary" && !entry.keep) {
      await detach(entry);
      forget(session.id, handle);
      await chrome.tabs.remove(entry.tabId).catch(() => {});
    } else {
      await release(session.id, handle);
    }
  }
  if (session.groupId !== null) {
    await chrome.tabGroups
      .update(session.groupId, { title: `wesearch: ${session.label} (ended)` })
      .catch(() => {});
  }
  state.sessions.delete(session.id);
  await syncRules();
  record(
    session.id,
    reason === "drop" ? "session dropped" : "session ended",
    "",
    true,
    session.label,
  );
  badge();
}

async function revokeAll(reason) {
  for (const session of [...state.sessions.values()]) {
    await endSession(session, "drop").catch(() => {});
    post({ type: "revoked", session: session.id });
  }
  for (const resolve of state.decisions.values()) resolve(false);
  state.decisions.clear();
  record("", `bridge ${reason}`, "", true);
}

async function revokeSession(id) {
  const session = state.sessions.get(id);
  if (!session) return;
  await endSession(session, "drop");
  post({ type: "revoked", session: id });
}

// ---------------------------------------------------------------------- tabs

function entryOf(session, handle, allow = {}) {
  const entry = session.tabs.get(String(handle || ""));
  if (!entry)
    throw new Refusal(
      "not_owned",
      "That tab is not one this session controls; list tabs again.",
    );
  if (entry.suspended && !allow.suspended) {
    throw new Refusal(
      "suspended",
      "That tab is kept between turns; resume the turn first.",
    );
  }
  if (entry.paused && !allow.paused) {
    throw new Refusal("paused", "The user has control of that tab; resume it first.");
  }
  return entry;
}

async function describe(session, handle) {
  const entry = entryOf(session, handle);
  const tab = await chrome.tabs.get(entry.tabId);
  return { tab: handle, url: tab.url || tab.pendingUrl || "", title: tab.title || "" };
}

// Left to Chrome, a new tab joins the last focused window, which can be a
// private one when the person allowed the extension there; an agent tab never does.
async function normalWindow() {
  const windows = await chrome.windows.getAll({ windowTypes: ["normal"] });
  const normal = windows.filter((w) => !w.incognito);
  const chosen = normal.find((w) => w.focused) || normal[0];
  if (chosen) return chosen.id;
  const made = await chrome.windows.create({ incognito: false, focused: false });
  return made.id;
}

async function openTab(session, params) {
  const url = String(params.url || "");
  approvalOf(session, url);
  const tab = await chrome.tabs.create({
    url: "about:blank",
    active: false,
    windowId: await normalWindow(),
  });
  const handle = randomHex(6);
  const entry = newEntry(tab.id, handle, "temporary");
  entry.keep = params.keep !== false;
  session.tabs.set(handle, entry);
  state.owners.set(tab.id, { session: session.id, handle });
  try {
    await syncRules();
    await group(session, tab.id);
    const result = await load(session, entry, url, params);
    record(session.id, "open", originOf(url), true);
    return { tab: handle, ...result };
  } catch (error) {
    await detach(entry);
    forget(session.id, handle);
    await chrome.tabs.remove(tab.id).catch(() => {});
    await syncRules().catch(() => {});
    record(session.id, "open", originOf(url), false);
    throw error;
  }
}

async function navigateTab(session, params) {
  const entry = entryOf(session, params.tab);
  const url = String(params.url || "");
  approvalOf(session, url);
  const result = await load(session, entry, url, params);
  record(session.id, "navigate", originOf(url), true);
  return { tab: entry.handle, ...result };
}

async function closeTab(session, params) {
  const entry = entryOf(session, params.tab);
  if (entry.kind !== "temporary")
    throw new Refusal("invalid", "Only a tab this session created can be closed.");
  const info = await describe(session, params.tab);
  await detach(entry);
  forget(session.id, entry.handle);
  await chrome.tabs.remove(entry.tabId);
  await syncRules();
  record(session.id, "close", originOf(info.url), true);
  return info;
}

async function group(session, tabId) {
  // Unplaced, a new group joins the last focused window, perhaps a private one.
  const { windowId } = await chrome.tabs.get(tabId);
  const fresh = { tabIds: [tabId], createProperties: { windowId } };
  const groupId = await chrome.tabs
    .group(
      session.groupId === null ? fresh : { tabIds: [tabId], groupId: session.groupId },
    )
    .catch(() => chrome.tabs.group(fresh));
  if (groupId !== session.groupId) {
    session.groupId = groupId;
    await chrome.tabGroups.update(groupId, {
      title: `wesearch: ${session.label}`,
      color: "blue",
    });
  }
}

function forget(sessionId, handle) {
  const session = state.sessions.get(sessionId);
  const entry = session?.tabs.get(handle);
  if (!entry) return;
  rejectWaits(entry, new Refusal("revoked", "The tab left the session."));
  session.tabs.delete(handle);
  state.owners.delete(entry.tabId);
  state.guardedTabs.delete(entry.tabId);
  state.autoAllowedTabs.delete(entry.tabId);
  state.known.add(entry.tabId);
}

async function release(sessionId, handle) {
  const entry = state.sessions.get(sessionId)?.tabs.get(handle);
  if (!entry) return;
  await detach(entry);
  forget(sessionId, handle);
  await syncRules();
}

// ------------------------------------------------------------ site approvals

function approvalOf(session, url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Refusal("invalid", "The URL is not valid.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Refusal("invalid", "Only http and https pages can be opened.");
  }
  const origin = parsed.origin;
  if (state.settings.denied.includes(origin)) {
    throw new Refusal("denied", `Site access to ${origin} was denied in Chrome.`);
  }
  if (state.settings.allowAll || approved(url)) return origin;
  if (!state.approvals.some((a) => a.origin === origin && a.session === session.id)) {
    state.approvals.push({
      id: state.nextApproval++,
      origin,
      session: session.id,
      label: session.label,
      time: Date.now(),
    });
    badge();
  }
  throw new Refusal(
    "pending",
    `Site access to ${origin} awaits approval in the wesearch extension.`,
  );
}

function approved(url) {
  return state.settings.approved.includes(originOf(url));
}

async function approveOrigin(origin) {
  if (!/^https?:\/\/[^/]+$/.test(origin)) throw new Error("Not an origin.");
  if (!state.settings.approved.includes(origin)) state.settings.approved.push(origin);
  state.settings.denied = state.settings.denied.filter((o) => o !== origin);
  await save();
  await syncRules();
  record("", "site approved", origin, true);
}

async function decideApproval(id, allow) {
  const request = state.approvals.find((a) => a.id === id);
  if (!request) return;
  state.approvals = state.approvals.filter((a) => a.origin !== request.origin);
  const list = allow ? state.settings.approved : state.settings.denied;
  if (!list.includes(request.origin)) list.push(request.origin);
  const other = allow ? state.settings.denied : state.settings.approved;
  const index = other.indexOf(request.origin);
  if (index >= 0) other.splice(index, 1);
  await save();
  await syncRules();
  record("", allow ? "site approved" : "site denied", request.origin, true);
  badge();
}

async function revokeSite(origin) {
  for (const list of [state.settings.approved, state.settings.denied]) {
    const index = list.indexOf(origin);
    if (index >= 0) list.splice(index, 1);
  }
  await save();
  await syncRules();
  record("", "site revoked", origin, true);
}

// Every owned tab: block everything, then allow the approved origins. A tab
// not yet known (a popup an agent page opened) is blocked when an approved
// origin starts its request, until it is identified as the user's.
let pendingRules = Promise.resolve();

function syncRules() {
  const next = pendingRules.then(updateRules);
  pendingRules = next.catch(() => {});
  return next;
}

async function updateRules() {
  const owned = [...state.owners.keys()];
  const rules = [];
  if (owned.length) {
    rules.push({
      id: BLOCK_RULE,
      priority: 1,
      action: { type: "block" },
      condition: { tabIds: owned, resourceTypes: ALL_TYPES },
    });
    state.settings.approved.forEach((origin, index) => {
      rules.push({
        id: FIRST_ALLOW_RULE + index,
        priority: 2,
        action: { type: "allow" },
        condition: {
          tabIds: owned,
          regexFilter: originPattern(origin),
          resourceTypes: ALL_TYPES,
        },
      });
    });
    const guarded = state.settings.allowAll
      ? owned.filter((id) => state.guardedTabs.has(id))
      : [];
    if (guarded.length) {
      const first = FIRST_ALLOW_RULE + state.settings.approved.length;
      rules.push({
        id: first,
        priority: 2,
        action: { type: "allow" },
        condition: {
          tabIds: guarded,
          regexFilter: "^https?://",
          resourceTypes: ALL_TYPES.filter(
            (type) => !["websocket", "webtransport"].includes(type),
          ),
        },
      });
      for (const [index, origin] of state.settings.denied.entries()) {
        rules.push({
          id: first + index + 1,
          priority: 3,
          action: { type: "block" },
          condition: {
            tabIds: guarded,
            regexFilter: originPattern(origin),
            resourceTypes: ALL_TYPES,
          },
        });
      }
    }
    const hosts = [...new Set(state.settings.approved.map((o) => new URL(o).hostname))];
    if (guarded.length || hosts.length) {
      rules.push({
        id: POPUP_RULE,
        priority: 3,
        action: { type: "block" },
        condition: {
          excludedTabIds: [-1, ...state.known, ...owned],
          ...(guarded.length ? {} : { initiatorDomains: hosts }),
          resourceTypes: ALL_TYPES,
        },
      });
    }
  }
  const existing = (await chrome.declarativeNetRequest.getSessionRules()).map(
    (r) => r.id,
  );
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: existing,
    addRules: rules,
  });
}

function originPattern(origin) {
  const parsed = new URL(origin);
  const scheme = parsed.protocol === "https:" ? "(https|wss)" : "(http|ws)";
  const port = parsed.port ? `:${parsed.port}` : "";
  return `^${scheme}://${escapeRegex(parsed.hostname)}${escapeRegex(port)}/`;
}

// ------------------------------------------------------------------ debugger

async function attach(entry) {
  if (entry.attached) return;
  if (state.canceled.has(entry.tabId)) {
    throw new Refusal(
      "revoked",
      "The user canceled control of this tab; share it again to continue.",
    );
  }
  const target = { tabId: entry.tabId };
  await chrome.debugger.attach(target, "1.3");
  entry.attached = true;
  entry.epoch += 1;
  entry.children.clear();
  entry.world = null;
  try {
    await chrome.debugger.sendCommand(target, "Fetch.enable", {
      patterns: [{ urlPattern: "*", requestStage: "Request" }],
    });
    await chrome.debugger.sendCommand(target, "Page.enable");
    await chrome.debugger.sendCommand(target, "Network.enable");
    await chrome.debugger.sendCommand(target, "Network.setBypassServiceWorker", {
      bypass: true,
    });
    await chrome.debugger.sendCommand(target, "Target.setAutoAttach", {
      autoAttach: true,
      waitForDebuggerOnStart: true,
      flatten: true,
    });
    const { frameTree } = await chrome.debugger.sendCommand(
      target,
      "Page.getFrameTree",
    );
    entry.mainFrame = frameTree.frame.id;
    entry.loader = frameTree.frame.loaderId;
    entry.origin = originOf(frameTree.frame.url);
    if (entry.viewport) {
      await chrome.debugger.sendCommand(target, "Emulation.setDeviceMetricsOverride", {
        ...entry.viewport,
        deviceScaleFactor: 1,
        mobile: false,
      });
    }
    state.guardedTabs.add(entry.tabId);
    if (state.settings.allowAll) await syncRules();
  } catch (error) {
    await detach(entry);
    throw new Refusal(
      "failed",
      `Could not take control of the tab: ${error.message || error}`,
    );
  }
}

async function detach(entry) {
  if (!entry || !entry.attached) return;
  if (state.guardedTabs.delete(entry.tabId) && state.settings.allowAll)
    await syncRules();
  entry.attached = false;
  await chrome.debugger.detach({ tabId: entry.tabId }).catch(() => {});
}

// A child target (an out-of-process frame or a worker) starts paused; its
// requests are judged as the tab's before it runs.
async function adopt(entry, source, params) {
  const child = { tabId: source.tabId, sessionId: params.sessionId };
  entry.children.set(params.sessionId, {
    sessionId: params.sessionId,
    type: params.targetInfo.type,
    url: params.targetInfo.url,
    handle: `frame:${randomHex(4)}`,
  });
  try {
    if (params.targetInfo.type === "iframe") {
      await chrome.debugger.sendCommand(child, "Fetch.enable", {
        patterns: [{ urlPattern: "*", requestStage: "Request" }],
      });
      await chrome.debugger.sendCommand(child, "Target.setAutoAttach", {
        autoAttach: true,
        waitForDebuggerOnStart: true,
        flatten: true,
      });
    }
    await chrome.debugger.sendCommand(child, "Runtime.runIfWaitingForDebugger");
  } catch {
    await chrome.debugger
      .sendCommand(source, "Target.detachFromTarget", { sessionId: params.sessionId })
      .catch(() => {});
  }
}

function send(entry, method, params = {}) {
  return chrome.debugger.sendCommand({ tabId: entry.tabId }, method, params);
}

async function judge(sessionId, handle, entry, source, params) {
  const target = {
    tabId: source.tabId,
    ...(source.sessionId ? { sessionId: source.sessionId } : {}),
  };
  const url = params.request.url;
  const scheme = url.slice(0, url.indexOf(":") + 1);
  let allow = false;
  let headers = null;
  if (["data:", "blob:", "about:"].includes(scheme)) {
    allow = true;
  } else if (["http:", "https:", "ws:", "wss:"].includes(scheme)) {
    const origin = originOf(url.replace(/^ws/, "http"));
    if (
      approved(origin) ||
      (state.settings.allowAll && !state.settings.denied.includes(origin))
    ) {
      allow = await judgeNetwork(sessionId, handle, entry, source, params, origin);
    }
    if (
      allow &&
      entry.policy &&
      entry.policy.credentials &&
      originOf(url) === entry.policy.origin
    ) {
      headers = Object.entries({
        ...params.request.headers,
        ...entry.policy.credentials,
      }).map(([name, value]) => ({ name, value }));
    }
  }
  if (allow) {
    await chrome.debugger
      .sendCommand(target, "Fetch.continueRequest", {
        requestId: params.requestId,
        ...(headers ? { headers } : {}),
      })
      .catch(() => {});
  } else {
    await chrome.debugger
      .sendCommand(target, "Fetch.failRequest", {
        requestId: params.requestId,
        errorReason: "BlockedByClient",
      })
      .catch(() => {});
  }
}

async function judgeNetwork(sessionId, handle, entry, source, params, origin) {
  const document =
    params.resourceType === "Document" &&
    params.frameId === entry.mainFrame &&
    !source.sessionId;
  if (
    !(await ask(sessionId, {
      tab: handle,
      ticket: entry.policy ? entry.policy.ticket : "",
      url: params.request.url,
      document,
      redirect: Boolean(params.redirectedRequestId),
    }))
  )
    return false;
  if (approved(origin)) return true;
  if (
    !state.settings.allowAll ||
    state.settings.denied.includes(origin) ||
    !state.guardedTabs.has(entry.tabId)
  )
    return false;
  state.autoAllowedTabs.add(entry.tabId);
  return true;
}

function ask(session, details) {
  if (!state.port || !state.sessions.has(session)) return Promise.resolve(false);
  const request = state.nextRequest++;
  return new Promise((resolve) => {
    state.decisions.set(request, resolve);
    post({ type: "decide", session, request, details });
    setTimeout(() => {
      if (state.decisions.delete(request)) resolve(false);
    }, 10000);
  });
}

// --------------------------------------------------------------- navigation

async function load(session, entry, url, params) {
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  await attach(entry);
  entry.policy = {
    ticket: String(params.ticket || ""),
    origin: originOf(url),
    credentials:
      params.credentials && Object.keys(params.credentials).length
        ? params.credentials
        : null,
  };
  const responses = [];
  const hops = [];
  let committed = null;
  const listener = (method, event, source) => {
    if (source.sessionId) return;
    if (
      method === "Network.responseReceived" &&
      event.type === "Document" &&
      event.frameId === entry.mainFrame
    ) {
      responses.push({
        status: event.response.status,
        headers: lower(event.response.headers),
        url: event.response.url,
      });
    } else if (
      method === "Network.requestWillBeSent" &&
      event.type === "Document" &&
      event.frameId === entry.mainFrame &&
      event.redirectResponse
    ) {
      hops.push({
        status: event.redirectResponse.status,
        headers: lower(event.redirectResponse.headers),
        url: event.redirectResponse.url,
      });
    } else if (method === "Page.frameNavigated" && !event.frame.parentId) {
      committed = event.frame.loaderId;
    }
  };
  entry.listeners.add(listener);
  try {
    if (params.headers && Object.keys(params.headers).length) {
      await send(entry, "Network.setExtraHTTPHeaders", { headers: params.headers });
    }
    const navigated = await within(
      deadline,
      send(entry, "Page.navigate", { url }),
      entry,
    );
    const failed =
      navigated.errorText &&
      navigated.errorText !== "net::ERR_HTTP_RESPONSE_CODE_FAILURE";
    if (failed) {
      if (navigated.errorText === "net::ERR_BLOCKED_BY_CLIENT") {
        const message = hops.length
          ? "A redirect left the approved sites; it was denied by site policy."
          : "The page was denied by site policy.";
        throw new Refusal("denied", message);
      }
      const last = responses.at(-1) || hops.at(-1);
      throw Object.assign(new Refusal("navigation", navigated.errorText), {
        status: last ? last.status : 0,
      });
    }
    if (navigated.loaderId) {
      await within(
        deadline,
        until(() => committed === navigated.loaderId, entry),
        entry,
      );
    }
    await within(deadline, readyState(entry, ["interactive", "complete"]), entry);
    const info = await describe(session, entry.handle);
    const last = responses.at(-1);
    return {
      url: info.url,
      title: info.title,
      status: last ? last.status : 200,
      headers: last ? last.headers : {},
      hops: [...hops, ...responses.slice(0, -1)],
      error_page: Boolean(navigated.errorText),
    };
  } finally {
    entry.listeners.delete(listener);
  }
}

async function settle(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  await within(
    deadline,
    readyState(entry, params.complete ? ["complete"] : ["interactive", "complete"]),
    entry,
  );
  return {};
}

async function readyState(entry, states) {
  for (;;) {
    const { result } = await send(entry, "Runtime.evaluate", {
      expression: "document.readyState",
      returnByValue: true,
    }).catch(() => ({ result: {} }));
    if (states.includes(result.value)) return;
    await sleep(50);
  }
}

// Focus emulation shows a background tab to its renderer, which then defers
// compositor commits until its first contentful paint or a timeout (paint
// holding); Chrome drops input sent meanwhile, so a mousedown can vanish and
// its click never happen. A composited animation finishes only once commits
// flow (crbug.com/41481669); a paint entry is no signal, as a page revealed by
// a composited animation records none. Paint holding follows a navigation, so
// each document waits once; repeated waits measured 1-2 s each.
async function prepareInput(entry) {
  await send(entry, "Page.setWebLifecycleState", { state: "active" }).catch(() => {});
  await send(entry, "Emulation.setFocusEmulationEnabled", { enabled: true });
  if (entry.prepared === entry.loader) return;
  const loader = entry.loader;
  await send(entry, "Runtime.evaluate", {
    expression:
      "document.documentElement.animate([{ opacity: 1 }, { opacity: 1 }], 1).finished",
    awaitPromise: true,
  });
  entry.prepared = loader;
}

async function until(predicate, entry) {
  while (!predicate()) {
    if (!entry.attached)
      throw new Refusal("revoked", "Control of the tab was revoked.");
    await sleep(20);
  }
}

function within(deadline, promise, entry) {
  let timer;
  let wait;
  const expired = new Promise((_, reject) => {
    wait = reject;
    timer = setTimeout(
      () => {
        if (entry) send(entry, "Page.stopLoading").catch(() => {});
        reject(new Refusal("timeout", "The browser action outlived its deadline."));
      },
      Math.max(0, deadline - Date.now()),
    );
  });
  if (entry) entry.waits.add(wait);
  return Promise.race([promise, expired]).finally(() => {
    clearTimeout(timer);
    if (entry) entry.waits.delete(wait);
  });
}

function rejectWaits(entry, error) {
  if (!entry) return;
  for (const reject of entry.waits) reject(error);
  entry.waits.clear();
}

// ------------------------------------------------------------- page actions

async function evaluate(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const reply = await within(
    deadline,
    send(entry, "Runtime.evaluate", {
      expression: String(params.expression || ""),
      awaitPromise: params.await_promise === true,
      returnByValue: true,
      userGesture: false,
    }),
    entry,
  );
  if (reply.exceptionDetails) {
    throw new Refusal(
      "script",
      reply.exceptionDetails.exception?.description?.split("\n")[0] ||
        reply.exceptionDetails.text,
    );
  }
  return { value: reply.result.value === undefined ? null : reply.result.value };
}

async function input(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  await within(
    deadline,
    (async () => {
      await prepareInput(entry);
      for (const event of params.events || []) {
        if (event.kind === "mouse") {
          await send(entry, "Input.dispatchMouseEvent", {
            type: event.type,
            x: event.x,
            y: event.y,
            button: event.button || "none",
            buttons: event.buttons || 0,
            clickCount: event.click_count || 0,
          });
        } else if (event.kind === "key") {
          const key = KEYS[event.key];
          if (!key) throw new Refusal("invalid", "That key is not supported.");
          const base = {
            key: event.key,
            code: key.code,
            windowsVirtualKeyCode: key.keyCode,
            nativeVirtualKeyCode: key.keyCode,
          };
          await send(entry, "Input.dispatchKeyEvent", {
            type: key.text ? "keyDown" : "rawKeyDown",
            ...base,
            ...(key.text ? { text: key.text, unmodifiedText: key.text } : {}),
          });
          await send(entry, "Input.dispatchKeyEvent", { type: "keyUp", ...base });
        } else if (event.kind === "text") {
          await send(entry, "Input.insertText", { text: String(event.text || "") });
        } else {
          throw new Refusal("invalid", "Unknown input event.");
        }
      }
    })(),
    entry,
  );
  return {};
}

// Chrome presents no frame of an idle tab the user is not on, and a screenshot or
// a held drag waits on one (measured, Chrome 159). A screencast has Chrome present
// them; selecting the tab would too, in front of the user.
async function drawn(session, params, action) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  await send(entry, "Page.startScreencast", { format: "jpeg" });
  try {
    return await action(session, params);
  } finally {
    await send(entry, "Page.stopScreencast").catch(() => {});
  }
}

// Chrome hands a native HTML5 drag to the interception and then drops later
// mouse moves, so the path continues as drag events and ends in a drop.
async function drag(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  const [sx, sy] = params.start;
  const [ex, ey] = params.end;
  const steps = Number(params.steps || 25);
  let data = null;
  let entered = false;
  const listener = (method, event, source) => {
    if (!source.sessionId && method === "Input.dragIntercepted") data = event.data;
  };
  entry.listeners.add(listener);
  await send(entry, "Input.setInterceptDrags", { enabled: true });
  try {
    await within(
      deadline,
      (async () => {
        await prepareInput(entry);
        await showCursor(entry, sx, sy);
        await send(entry, "Input.dispatchMouseEvent", {
          type: "mouseMoved",
          x: sx,
          y: sy,
        });
        await send(entry, "Input.dispatchMouseEvent", {
          type: "mousePressed",
          x: sx,
          y: sy,
          button: "left",
          buttons: 1,
          clickCount: 1,
        });
        for (let i = 1; i <= steps; i++) {
          const x = sx + ((ex - sx) * i) / steps;
          const y = sy + ((ey - sy) * i) / steps;
          await showCursor(entry, x, y);
          if (data === null) {
            await send(entry, "Input.dispatchMouseEvent", {
              type: "mouseMoved",
              x,
              y,
              button: "left",
              buttons: 1,
            });
          } else {
            if (!entered) {
              entered = true;
              await send(entry, "Input.dispatchDragEvent", {
                type: "dragEnter",
                x,
                y,
                data,
              });
            }
            await send(entry, "Input.dispatchDragEvent", {
              type: "dragOver",
              x,
              y,
              data,
            });
          }
        }
        if (data !== null)
          await send(entry, "Input.dispatchDragEvent", {
            type: "drop",
            x: ex,
            y: ey,
            data,
          });
        await send(entry, "Input.dispatchMouseEvent", {
          type: "mouseReleased",
          x: ex,
          y: ey,
          button: "left",
          buttons: 0,
          clickCount: 1,
        });
      })(),
      entry,
    );
  } finally {
    entry.listeners.delete(listener);
    await send(entry, "Input.setInterceptDrags", { enabled: false }).catch(() => {});
  }
  return {};
}

async function screenshot(session, params) {
  const entry = entryOf(session, params.tab);
  await attach(entry);
  const deadline = Date.now() + Number(params.deadline_ms || 30000);
  await hideCursor(entry);
  await send(entry, "Page.setWebLifecycleState", { state: "active" }).catch(() => {});
  await send(entry, "Emulation.setFocusEmulationEnabled", { enabled: true });
  const { data } = await within(
    deadline,
    send(entry, "Page.captureScreenshot", { format: "png", fromSurface: true }),
    entry,
  );
  return { png: data };
}

// ------------------------------------------------------------ popup controls

async function control(message) {
  switch (message.cmd) {
    case "status":
      return snapshot();
    case "connect":
      if (message.label) state.settings.label = String(message.label).slice(0, 60);
      state.settings.paired = true;
      await save();
      connect();
      return snapshot();
    case "disconnect":
      state.settings.paired = false;
      await save();
      await disconnect();
      return snapshot();
    case "label":
      state.settings.label =
        String(message.label || "").slice(0, 60) || "Chrome profile";
      await save();
      post({
        type: "hello",
        profile: state.settings.profile,
        label: state.settings.label,
      });
      return snapshot();
    case "approve":
      await decideApproval(Number(message.id), true);
      return snapshot();
    case "deny":
      await decideApproval(Number(message.id), false);
      return snapshot();
    case "revoke-site":
      await revokeSite(String(message.origin));
      return snapshot();
    case "allow-all":
      state.settings.allowAll = message.enabled === true;
      if (state.settings.allowAll) state.approvals = [];
      await save();
      await syncRules();
      if (!state.settings.allowAll) {
        for (const tabId of state.autoAllowedTabs) {
          const owner = state.owners.get(tabId);
          if (owner) await release(owner.session, owner.handle);
        }
      }
      badge();
      return snapshot();
    case "end-session":
      await revokeSession(String(message.session));
      return snapshot();
    case "request":
      await decide(Number(message.id), message.allow === true);
      return snapshot();
    case "user-done":
      await userDone(Number(message.id), message.keep === true);
      return snapshot();
    case "upload-files":
      await uploadFiles(Number(message.id), message.files || []);
      return snapshot();
    case "revoke-grant":
      await revokeGrant(String(message.category));
      return snapshot();
    case "cursor":
      state.settings.cursor = message.enabled !== false;
      await save();
      return snapshot();
    case "picker":
      return { ...snapshot(), picker: await picker(message.query) };
    case "preview":
      return { ...snapshot(), preview: await preview(Number(message.tab)) };
    case "approve-origin":
      await approveOrigin(String(message.origin));
      return snapshot();
    case "share":
      await share(Number(message.tab), String(message.session));
      return snapshot();
    default:
      throw new Error("Unknown command.");
  }
}

function snapshot() {
  return {
    status: state.status,
    profile: state.settings.profile,
    label: state.settings.label,
    paired: state.settings.paired,
    allow_all: state.settings.allowAll,
    approved: [...state.settings.approved],
    denied: [...state.settings.denied],
    approvals: state.approvals.map(({ id, origin, label, time }) => ({
      id,
      origin,
      label,
      time,
    })),
    sessions: [...state.sessions.values()].map((s) => ({
      id: s.id,
      label: s.label,
      tabs: s.tabs.size,
      controlled: [...s.tabs.values()].filter((t) => t.attached).length,
    })),
    activity: state.activity.slice(-50).reverse(),
    requests: requestsView(),
    grants: grantsView(),
    cursor: state.settings.cursor !== false,
    audit: state.audit.slice(-50).reverse(),
    previewing: previewView(),
  };
}

// ------------------------------------------------------------------- helpers

function record(sessionId, action, origin, ok, label) {
  state.activity.push({
    time: new Date().toISOString(),
    profile: state.settings.label,
    session: label || state.sessions.get(sessionId)?.label || "",
    action,
    origin,
    ok,
  });
  if (state.activity.length > MAX_ACTIVITY)
    state.activity.splice(0, state.activity.length - MAX_ACTIVITY);
  chrome.storage.local.set({ activity: state.activity }).catch(() => {});
}

function badge() {
  const controlled = [...state.sessions.values()].some((s) =>
    [...s.tabs.values()].some((t) => t.attached),
  );
  const text = state.approvals.length
    ? String(state.approvals.length)
    : controlled
      ? "ON"
      : state.port
        ? ""
        : "OFF";
  chrome.action.setBadgeText({ text }).catch(() => {});
  chrome.action
    .setBadgeBackgroundColor({
      color: state.approvals.length ? "#b45309" : controlled ? "#1d4ed8" : "#6b7280",
    })
    .catch(() => {});
  chrome.action
    .setTitle({
      title: `wesearch: ${state.status}${controlled ? ", controlling tabs" : ""}`,
    })
    .catch(() => {});
}

async function save() {
  await chrome.storage.local.set({ settings: state.settings });
}

function originOf(url) {
  try {
    const parsed = new URL(url);
    return parsed.origin === "null" ? "" : parsed.origin;
  } catch {
    return "";
  }
}

function lower(headers) {
  return Object.fromEntries(
    Object.entries(headers || {}).map(([k, v]) => [k.toLowerCase(), String(v)]),
  );
}

function randomHex(bytes) {
  return [...crypto.getRandomValues(new Uint8Array(bytes))]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export {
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
  readyState,
  record,
  Refusal,
  release,
  save,
  send,
  sleep,
  state,
  syncRules,
  within,
};
