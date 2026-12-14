# Wesearch Chrome extension: behavior specification

Wesearch exposes one browser backend setting: `isolated` or `extension`.
`isolated` is today's separate, managed Chrome profile and remains the
no-setup default. `extension` drives a running Chrome profile the user
connects. Choose either in wesearch's public API or configuration. An
explicit session choice overrides the configured default; a session keeps
that choice until it ends. The extension choice can name a paired profile.

Standalone wesearch, MCP, and sagent use the same setting and session.
Selecting a backend once applies to `WebBrowser` and every other web tool
when it uses a browser, including `WebFetch` when it takes a browser path.
`WebBrowser` and `WebFetch` can override that default with `backend` and
`profile`; the matching MCP tools accept the same options. Repeat the
selection when acting on tabs or requests from that selection. Omit both
options to use the default. HTTP-only paths are unchanged. A browser retry
never switches profiles or backends on its own.

Browser-backed fetches use a temporary owned tab in the selected profile,
not a personal tab or an existing interactive agent tab. Preserve the
rendered-document result, status, redirect and timeout contracts. Close
only the temporary tab on success, failure, or cancellation. Use the
profile's sign-in in place; never move it to the HTTP transport or forward
origin-bound request credentials to a different origin.

Parity means meeting the current `WebBrowser` contract and supporting the
browser capabilities below in the public wesearch package. The extension's
controls must expose profile pairing, tab selection, previews, permissions,
activity, and disconnect. The chat client and account services are not part
of the browser package.

## Connect to a profile

- Install a Manifest V3 extension in Chrome and register a local native
  messaging host. Installation alone grants no browser session. The
  extension makes the connection from the profile where the user opens its
  controls and approves pairing. No Chrome relaunch or remote-debugging
  launch flags are required.
- Bind each browser session to the selected backend and, for the extension,
  to one paired profile. The caller selects among explicitly paired profiles;
  the user can distinguish two profiles even if their display names match.
  Never infer the profile from the last active window or the first host to
  respond. If no target is selected and the choice is ambiguous, return an
  error without touching any profile.
- Show connection, active control, and disconnect status in Chrome. Document
  that Chrome can show its own debugging notice during a debugger attachment.
  Pairing or listing managed tabs alone must not attach the debugger.
- A page uses its existing sign-in in place. The bridge does not import,
  export, or synchronize cookies, browser storage, or passwords. It does not
  open a private window to imitate a profile. Sites may still ask the user
  to sign in or verify their identity.

## Browser actions

| Action | Extension behavior |
| --- | --- |
| `tabs` | List only tabs owned by the session. Return stable, opaque IDs within that session. |
| `open` | Create a tab in the paired profile, put it in the session's agent tab group, and navigate under the site's access policy. Do not steal focus for ordinary automation. |
| `navigate` | Load a permitted URL in an owned tab, using Chrome's normal session state. Report a denied redirect rather than inspecting its destination. |
| `inspect`, `scroll` | Preserve text bounds, selection and pattern options, and the visible-control result shape. Do not return password field values. |
| `click`, `fill`, `press`, `drag` | Preserve selector validation, action semantics, and deadlines. Use browser input for actions that require trusted events. |
| `screenshot` | Capture the owned tab as PNG, including when another tab is active. Do not capture the user's active tab as a fallback. |
| `close` | Close the specified agent-created tab. Never close a user-owned tab. |
| `mode` | Report `headed` for a connected extension profile. Reject a mode change or restart request without affecting Chrome. |

Preserve the current API's argument and result contracts for common actions.
Use documented Chrome extension APIs for tab and group management and
`chrome.debugger` for capabilities that require it. This is a distinct
backend, not a promise that a debugger extension exposes the same
browser-wide CDP API as a managed Chrome process. Keep selection and common
validation in wesearch; keep browser-specific operations in the backend.

Expose the browser workflows below through wesearch to MCP and sagent.
Operations that need user consent return a pending, denied, or completed
outcome. The agent cannot approve its own request. Report unsupported
operations for the selected backend without switching to another backend.

## Page automation and document tools

- **Inspect:** Return a bounded DOM and accessibility snapshot with roles,
  names, visible text, control states, and frame context. Support read-only
  tab context and element hit-testing at viewport coordinates. Do not
  return password values. Bind snapshot and element handles to the active
  document; a navigation invalidates old handles even at the same URL.
- **Locate:** Find elements by CSS, accessible role and name, visible text,
  label, placeholder, test ID, or a snapshot handle. Support frame-scoped
  search, filtering, descendant matching, and indexed matches. A read can
  return a bounded collection; a single-element action fails on an absent
  or ambiguous match and reports enough detail to refine the locator.
- **Interact:** Support pointer movement, hover, click, double-click, drag,
  scrolling, keyboard shortcuts, typing, fill, option selection, and
  checkbox or radio changes. Support element targets and viewport
  coordinates as appropriate. Wait for the target to be actionable within
  the deadline; do not substitute another element when it moves or detaches.
- **Navigate and wait:** Support back, forward, reload, URL waits, and
  waits for a document to commit, load, or finish initial DOM parsing.
  Support bounded waits for network idle and locator presence, visibility,
  or disappearance. Return the final permitted URL. A wait timeout must
  not cause the underlying action to be issued again.
- **Evaluate:** Run caller-supplied JavaScript in a named authorized document
  or against a locator result. Accept serializable arguments and return a
  bounded serializable result or a structured error. Provide no access to
  the extension, native host, other profiles, or unapproved documents.
  Honor the same site, file, and lifetime rules as other page actions.
- **WebMCP:** Discover tools registered by the active approved document via
  the browser's WebMCP capability. Return their names, descriptions, input
  schemas, and origins. Bind calls to the discovered registration in that
  document, validate arguments, and apply user approval for consequential
  actions. Treat metadata and results as untrusted page content. Reject
  stale registrations after navigation, unregister, replacement, release,
  or revocation. Report unavailable if the browser does not expose WebMCP;
  never substitute shell, network, or agent tools for a page tool.

## Ownership and site access

- Enforce tab and session ownership in the extension before acting, reading,
  or forwarding events. A group is a visible label, not an authorization
  check. Moving a personal tab into the group or guessing a tab ID does not
  grant access. Concurrent sessions never control one another's tabs.
- Site approval is separate from pairing and tab ownership. Keep the
  approved-site list visible and revocable. A new top-level origin needs
  approval before navigation, including redirects and popups. Cross-origin
  frames or requests must not be used to access an unapproved destination.
  Support explicit approvals for dependencies without giving the agent
  permission to inspect unrelated tabs on those origins.
- Enforce request policy on the browser side, not just on the URL passed to
  `open` or `navigate`. Deny special schemes and private destinations under
  the existing wesearch safety policy. Cover redirects, subframes,
  subresources, popups, and target changes induced by clicks or scripts. If
  Chrome cannot enforce the policy on a path, fail closed for that path.
  A committed-URL check alone does not prevent the initial request, and
  URL rules alone do not prove address-level enforcement.
- Profile data operations use the documented Chrome permissions. Page
  content cannot approve a site, claim a tab, or invoke the native host on
  the user's behalf. Do not log filled values, credentials, or raw browser
  traffic.
- Keep the bridge local to the browser host. Use Chrome native messaging
  with a registered extension identity. Authenticate any additional local
  IPC leg and bind requests and events to the approved connection. No
  unauthenticated loopback control endpoint.

## Direct CDP access

- An approved remote-driving connection accepts caller-selected CDP methods
  and parameters and returns results, events, and protocol errors. Do not
  add a separate debugger permission tier, a second confirmation for each
  method, or a fixed list of methods. Keep high-level actions for callers
  that do not need protocol details.
- The bridge issues opaque handles for authorized targets. Bind each handle
  to the connection, paired profile, and current Chrome attachment. Resolve
  the handle in the bridge before forwarding; a caller-supplied Chrome ID
  never grants access. Issue child handles only for descendants Chrome
  reports under an authorized attachment. Route results and events only to
  that attachment's owner. Invalidate handles on detach, release, or restart.
- Treat the browser root as a target in its own right. Expose it only when
  Chrome bounds it to the authorized targets, or when the session has
  exclusive use of its managed Chrome instance. Do not expose the real
  root of a shared profile: its authority includes unshared tabs or state.
  Browser-level methods that Chrome accepts on an authorized attachment
  still work there. If a command needs a root the session cannot use,
  return a scope error. If Chrome does not implement the method on that
  target, return its protocol error. Never switch profiles or backends.
- Enforce ownership, site, and file policy independently of command names.
  If a backend cannot maintain those boundaries for a target with direct
  CDP enabled, do not advertise direct CDP for that target. Disconnect
  revokes pending calls and event subscriptions. Never replay a command
  on reconnect.

## Tab and connection lifecycle

- An agent tab persists across calls in its session. Create the initial tab
  without loading the requested page until ownership and network policy are
  in place. A popup can join the same session only if provenance and policy
  are established before navigation; otherwise block it and tell the caller.
- Revoke access immediately on manual disconnect or when Chrome cancels an
  attachment. Stop accepting actions, reject pending work, and detach
  debuggers and remove policy for released tabs when safe. Keep personal
  tabs untouched. Never reattach after user cancellation without renewed
  approval.
- A host, extension worker, or browser restart must not transfer permission
  to another profile or let old commands act on newly reused tab IDs. A
  reconnect can resume the same ownership only if identity and policy can
  be revalidated; otherwise require explicit reconnection. Cancel or time
  out in-flight commands without replaying a click, submit, or other
  action whose outcome is unknown.

## Share, focus, and hand off tabs

- **Share:** In Chrome, the user selects an existing tab and the receiving
  session. Until they confirm, the agent cannot list, read, or control the
  candidate tab. On confirmation, apply the same site and request policy as
  for a new tab before exposing its ID. Reject private windows, internal
  pages, and tabs already controlled by another session. Keep shared tabs in
  their original groups. They can be released but never closed by the agent.
- **Focus:** The user can bring a managed tab to the front and take over
  without closing it. Focus changes neither ownership nor site approval.
  An agent can request that a tab be shown; only explicit user approval can
  bring the tab to the front. Other actions stay in the background.
- **Hand off:** The session can return an agent-created tab as a result. The
  page, scroll position, and form state stay as they are. Revoke control,
  detach the debugger, and remove the tab from the session's managed group.
  Return its title and permitted URL, not a usable control ID. Further agent
  access requires the user to share the tab again.
- **Pause for the user:** Ask the user to take over a named tab for sign-in,
  MFA, a consent prompt, or other manual interaction. On approval, show the
  tab, suspend agent input and reads, detach, and clearly indicate that the
  user has control. The user completes the flow in Chrome, not chat. Do not
  request, return, store, or log the values of passwords or codes. On an
  explicit resume, revalidate the same tab, profile, and current origin;
  report the resulting page state or continued sign-in requirement without
  claiming success from URL alone. Cancellation leaves the tab with the user.
- **End a turn:** When the caller signals turn completion or cancellation,
  abort its pending operations and release its debugger attachments. Release
  shared tabs and close unkept temporary tabs. A tab kept for continuation
  remains open but cannot be controlled between turns. The next turn may
  resume it only in the same session and profile after checking the current
  tab, document, and permissions. A permanent handoff never resumes this way.
- **End a session:** Release shared and kept tabs, close unkept temporary
  tabs, and invalidate all handles. On an unexpected transport drop, revoke
  access without closing tabs while the outcome is unknown. Cleanup in one
  session must not affect another session's tabs. Name each session's tab
  group so the user can distinguish concurrent tasks in Chrome.

## Upload and download files

- **Upload:** The agent identifies a file control in an owned tab and asks
  the user to approve the destination and select files. Only the selected
  files may reach that control in that document. If the tab, document,
  destination, or control changes, cancel and ask again. Selecting a file
  does not separately authorize submitting the form. Tell the user that a
  page can upload on selection. A canceled chooser changes nothing.
- **Download:** Before starting an agent-requested download, show the site
  and expected file name if known. With approval, track the download from
  the owned tab through completion, failure, or cancellation. Return an
  artifact handle only for a verified, complete file; never infer success
  from a file name. This includes page-generated files when Chrome can
  attribute them to the approved tab and document. If attribution is not
  possible, do not claim the file or offer a path to it.
- Apply configured byte and file-count limits and show them when refusing a
  transfer. Sanitize file names, never overwrite another file, and never
  auto-open or execute downloaded content. Do not list or read the user's
  downloads, arbitrary local paths, or files chosen for another tab. Revoke
  pending approvals on release, disconnect, or document change.

## Viewport and cursor feedback

- **Viewport:** Set or reset an owned tab's viewport in CSS pixels without
  resizing the user's window or moving focus. Accept only positive integer
  dimensions within documented limits. Inspection, input coordinates, and
  screenshots must agree with the effective viewport; report it on success.
  A resize persists across permitted navigations until reset, released, or
  disconnected. Reset restores Chrome's normal viewport for that tab. A
  request for browser-window resize is not a viewport change.
- **Cursor:** Show a labeled agent cursor in a managed tab while it performs
  pointer actions. Indicate the actual target of move, click, and drag. The
  user can disable the overlay without disabling control. It must not steal
  focus, intercept input, alter layout, or send operating-system mouse
  events. Exclude it from inspection and screenshots. Clear it on navigation,
  cancellation, release, or disconnect. If the overlay is unavailable or the
  tab is hidden, actions still run without waiting for the animation.

## List and export page assets

- List exportable assets already observed in the current permitted document
  or one of its permitted frames. Include an opaque asset ID, resource type,
  media type, and available size. Show a safe source label without signed URL
  query strings or credentials. Do not discover assets by crawling links,
  reading other tabs, or returning raw request logs.
- Export only selected IDs from that listing, with user approval. Use bytes
  Chrome already made available to the controlled document or captured for
  that document under its request policy. Do not replay requests, export
  cookies or headers, or fetch outside the browser to recover missing bytes.
  Report unavailable, denied, oversized, and expired items individually.
- Return a local bundle with a manifest mapping IDs to safe file names,
  sizes, and media types. Apply the download limits and file safety rules
  above. IDs expire when their document changes, permission is revoked, or
  the session ends. An ID from another tab, profile, or session is invalid.

## Discover and preview open tabs

- In Chrome, offer a picker for normal open tabs in the connected profile.
  Search by title or URL. Show title, origin, and favicon; when requested,
  show a preview of the selected tab. Do not expose results from the picker
  to the agent until the user selects a tab to share, or grants a bounded
  metadata query as described below.
- A preview is a snapshot for the user, not a grant to inspect or control
  the tab. Mark unavailable previews as such. Invalidate a preview when the
  target navigates, closes, or the grant ends. Never substitute a screenshot
  of another tab or the desktop. A preview for the agent requires tab and
  site approval; passive reads use the same ownership rules as inspection.

## Profile information and notifications

- Require separate, revocable user grants for tab metadata, history,
  bookmarks, recently closed items, and frequently visited sites. Ask in
  Chrome and show the category, selected profile, and scope. Check browser
  permissions and the user's grant before accessing data or returning
  cached results. Do not infer consent from pairing or tab ownership.
- **Open tabs and windows:** Query normal windows and their tabs by title or
  URL, optionally scoped to a window or group. Return bounded metadata, not
  page contents or control IDs. Include group membership, active state, and
  whether a window is focused. Never include private tabs or windows.
- **History:** Search title and URL, with an explicit time range and result
  limit. Return newest matches first, with title, URL, and last visit time.
  History is read-only. Reading an entry never opens it or grants site access.
- **Bookmarks:** List folders and children, read a subtree, and search by
  title or URL. Create, edit, move, or remove a bookmark or folder only
  after the user approves the exact change. Reject unsupported URL schemes
  and protected entries; never recursively delete a nonempty folder.
- **Recently closed and top sites:** List bounded recent tab or window items
  and frequently visited page entries from Chrome. Return metadata only;
  never restore a closed session or visit a returned URL implicitly.
- **Notifications:** With a separate grant, show a native notification with a
  bounded title and message attributed to the session. Suppress duplicates
  and rate-limit delivery. No arbitrary actions or URLs can be attached to
  the notification. Report blocked notifications without a fallback popup.

## Manage tabs, groups, and windows

- Support explicit user-approved browser organization without granting page
  access. Show the exact targets and changes before applying any mutation to
  the user's layout. If a target changes while approval is pending, reject
  the stale operation. Never alter private windows or shared Chrome groups.
- **Tabs and groups:** Move tabs within or between normal windows, pin or
  unpin tabs, close explicitly selected tabs, create or dissolve groups,
  and move or update a group's title, color, and collapsed state. Do not
  change pinning as a side effect of grouping or moving. A command to close
  personal tabs is a separate browser organization action approved by the
  user, not the `close` action on an agent tab. A shared tab cannot be
  closed by the agent through either path while shared.
- **Windows:** Create a normal window with a blank tab or an explicitly
  approved moved tab. Bring a selected window forward, change bounds,
  and minimize, maximize, restore, or enter normal fullscreen. Do not
  create incognito windows or lock fullscreen. Window management does not
  change the operating mode of Chrome or the page viewport override.
- **Activity:** Show what the agent changed, when, in which profile, and
  whether it succeeded. Keep a bounded audit trail of layout, bookmark,
  and permission changes with enough before/after metadata to identify the
  change. Do not include page contents, form values, or raw traffic.

## Acceptance tests

Use disposable profiles and controlled pages with fake sign-ins. Do not use
real user cookies, accounts, or browser history as fixtures.

| Scenario | Pass condition |
| --- | --- |
| Default install | Existing isolated browser and fetch tests pass with no extension or native host installed. |
| Backend selection | Set `extension` once in wesearch. Its browser API, MCP, and sagent's browser-backed web tools use that same profile, including a `WebFetch` browser retry. HTTP-only calls do not connect to Chrome. Disconnect and verify no retry switches backend. Select `isolated` explicitly and verify it overrides the configured default for that session. |
| Backend parity | Run the common action suite through both backends, including selector errors, text truncation, press, drag, deadlines, and PNG output. Test `mode` separately. |
| Existing sign-in | Sign in to a fixture in profile A; leave profile B signed out. Connect A and see the signed-in page in a new managed tab without transferring state. Explicitly connect B and see the signed-out page. |
| Session ownership | Open two sessions plus a personal tab. Cross-session and personal-tab actions and reads fail, including with known IDs and when group membership changes. Only owned events are visible. |
| Site policy | Fixture servers record requests. Denied navigation, redirect, frame, background request, and popup cases send no request to the prohibited destination. The same site works once permitted. Test private destinations and policy install failure. |
| Focus and disclosure | Pairing and listing do not attach a debugger. The first action that needs it attaches only to an owned tab. A background screenshot matches the owned tab while the personal tab stays active. |
| Revocation | Cancel in Chrome or disconnect during an action. Pending calls terminate promptly. No later command or event crosses the revoked connection and no debugger is silently reattached. |
| Restart and wrong profile | Drop the native connection or restart the worker with a second profile connected. Commands never reach that profile or a tab with a reused ID. A replayed write action is rejected. |

Additional browser workflow checks:

- **Browser-backed fetch:** Use a script-rendered fixture that requires the
  selected profile's sign-in. Verify status, redirects, and rendered output.
  On success, rejection, timeout, and cancellation, only the temporary
  fetch tab closes. Verify an origin-bound header is not sent to a redirect
  destination and an HTTP-only retry receives no browser session state.
- **Share and release:** Share one existing tab while two sessions are
  connected. Before consent neither sees it; after consent only the selected
  session can inspect it. `close` fails on the shared tab. Release restores
  exclusive user control without changing its group, focus, or page state.
  Sharing a private, internal, or already controlled tab is rejected.
- **Focus and handoff:** Deny a focus request and verify the active tab does
  not change; approve it and verify only the named tab comes forward. Hand
  off a result containing a partially filled form. The page and form remain,
  but its old ID cannot read or control it and the debugger is detached.
  End the session and verify only its unkept temporary tabs close.
- **Upload:** Select a fixture file and verify only the approved control
  receives its bytes. Cancel the chooser and repeat with a navigation while
  approval is pending; neither attempt populates a control. Verify the agent
  cannot name an arbitrary path or submit solely on upload approval.
- **Download:** Approve a normal fixture download and an attributable
  page-generated file; verify completion, size, and bytes. A denied,
  canceled, oversized, incomplete, or unrelated download yields no artifact
  handle. Duplicate file names do not overwrite files. No file auto-opens.
- **Viewport:** Change the viewport of one background tab. Assert fixture
  layout, input hit-testing, and screenshot size follow the effective
  dimensions while another tab and the window size remain unchanged.
  Navigate, reset, and disconnect; verify the documented lifetime in each
  case and that invalid sizes leave the viewport unchanged.
- **Cursor:** Observe a click and drag in a managed tab and verify the overlay
  tracks the target without changing layout or intercepting input. Verify it
  is absent from inspection, screenshots, and all other tabs. Disable it,
  hide the tab, and disconnect during a drag; verify actions do not wait for
  the overlay and no cursor remains after revocation.
- **Assets:** Load two fixture assets and export exactly one. Inspect the
  bundle bytes and manifest, and verify export produces no network request.
  Deny approval, navigate, and try an ID from another tab; each fails without
  exposing bytes. Cover unreachable bytes, configured limits, and safe names.

- **Document inspection and locators:** Use a fixture with an accessible
  form, two matching controls, and an approved iframe. Check snapshot role,
  name, state, and point hit-test results. Exercise each locator family,
  filtering, and frame scoping. Reject ambiguity and stale handles, including
  after a reload at the same URL. Never include password values.
- **Input, navigation, and waits:** Exercise hover, double-click, typing,
  option selection, check and uncheck, back, forward, and reload. Assert
  the expected fixture events and page state. Check each wait against its
  success condition and a timeout. Verify a timeout cannot repeat input.
- **Evaluation:** Pass arguments into an approved document and compare its
  returned value. Reject stale document handles, unapproved frame access,
  oversized or unserializable output, and access to host or extension APIs.
- **WebMCP:** Discover and invoke a fixture tool. Verify input validation,
  denial of a consequential call, and rejection of a tool replaced or
  removed after discovery. Navigate and verify the old handle cannot run
  in the new document. Report unavailable on browsers without WebMCP.
- **Sign-in takeover:** Pause on a fake login. Verify the agent cannot read
  or act while paused. Have the user sign in and resume explicitly. Verify
  same-tab access is restored only after revalidation and that neither
  the password nor the code enters tool results or logs. Exercise failed
  sign-in, a changed origin, and cancellation.
- **Turn boundaries:** End or cancel a turn with a shared tab, a temporary
  tab, a continuation tab, and a handed-off tab. Only the temporary tab
  closes. No debugger or pending action survives the turn. The next turn
  can reacquire only the continuation tab, not the handed-off tab. Verify
  name changes and cleanup do not affect a parallel session's group.

Additional profile and protocol checks:

- **Picker and preview:** Search two similar tabs, preview one, then navigate
  or close it. Only the selected preview is displayed; it becomes invalid on
  change. Unshared page contents and private tabs are not returned.
- **Profile reads:** Seed two profiles with distinct history, bookmarks,
  recently closed items, top sites, windows, and groups. For each capability,
  verify denial before approval, bounded results from the selected profile
  after approval, and no results after revocation, including cached results.
- **Bookmarks:** Approve create, edit, move, and remove operations in a fixture
  tree. Compare the tree before and after. Deny a mutation and reject a stale
  approval, unsupported URL, and nonempty folder removal.
- **Layout and audit:** Verify each approved tab, group, and window change
  and its audit entry. Exercise stale approval and denied mutations. Leave
  private windows, shared groups, and unrelated tabs unchanged.
- **Notifications:** Verify an approved notification appears once. Verify
  denied, duplicate, and rate-limited requests show nothing extra.
- **CDP:** Reject calls and subscriptions before approval. Once connected,
  send caller-selected commands to a managed tab and its child target and
  receive only their events. Reject guessed Chrome IDs, handles from another
  connection, and handles invalidated by detach or restart. Verify that a
  protocol operation that accepts a target reference cannot reach an
  unshared tab indirectly. Refuse a shared profile's root; exercise a
  supported root command on an exclusive managed instance. Verify that site
  and file policy still hold with direct CDP enabled, and that disconnect
  stops pending calls and event delivery without retry or fallback.

## Cleanroom handoff

- The implementation inputs are this specification, existing wesearch code
  and tests, and public API documentation. The builder gets a fresh context
  and a workspace that does not expose the reference bundle, private review
  notes, or this conversation. Do not ask for protocol compatibility with
  any third-party extension.
- Use this document's expected behaviors to derive new tests. Do not copy
  third-party code, identifiers, messages, schemas, fixtures, or assets.
  Record any external implementation dependency and its license before
  release. Do not ship the reference materials.
- Before release, build the extension and native host from the public source
  alone. Verify the default isolated install and the optional extension
  install from those artifacts on Python 3.12. Run the capability checks
  above against the packaged build on each advertised platform. Publish
  build instructions, permissions, and a capability matrix identifying any
  backend limitations. Do not label a release as parity until the required
  capabilities pass on the advertised backend.
- Public references: [Native messaging], [Debugger], [Tabs], [Tab groups],
  and [Declarative Net Request]. Start with Chrome on Linux; add other OS
  installers after running the same connection and behavior tests there.

[Native messaging]: https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging
[Debugger]: https://developer.chrome.com/docs/extensions/reference/api/debugger
[Tabs]: https://developer.chrome.com/docs/extensions/reference/api/tabs
[Tab groups]: https://developer.chrome.com/docs/extensions/reference/api/tabGroups
[Declarative Net Request]: https://developer.chrome.com/docs/extensions/reference/api/declarativeNetRequest
