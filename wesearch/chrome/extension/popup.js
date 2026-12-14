// The bridge's controls: pairing, requests, sharing, sites, grants, activity.

const $ = (id) => document.getElementById(id);

async function command(message) {
  const reply = await chrome.runtime.sendMessage(message);
  if (reply && reply.error) throw new Error(reply.error);
  render(reply);
  return reply;
}

function item(list, text, buttons = []) {
  const li = document.createElement("li");
  li.textContent = text;
  for (const [label, name, onClick] of buttons) {
    const button = document.createElement("button");
    button.textContent = label;
    button.name = name;
    button.addEventListener("click", onClick);
    li.append(" ", button);
  }
  list.append(li);
  return li;
}

function render(view) {
  $("status").textContent = view.status;
  $("profile").textContent = view.profile;
  if (document.activeElement !== $("label")) $("label").value = view.label;
  $("connect").hidden = view.paired && view.status === "connected";
  $("disconnect").hidden = !view.paired;
  $("cursor").checked = view.cursor;
  $("allow-all").checked = view.allow_all;
  for (const id of [
    "approvals",
    "sessions",
    "approved",
    "denied",
    "grants",
    "activity",
    "audit",
  ])
    $(id).replaceChildren();
  for (const request of view.approvals) {
    item($("approvals"), `${request.label} asks to use ${request.origin}`, [
      [
        "Allow",
        `approve:${request.origin}`,
        () => command({ cmd: "approve", id: request.id }),
      ],
      [
        "Deny",
        `deny:${request.origin}`,
        () => command({ cmd: "deny", id: request.id }),
      ],
    ]);
  }
  renderRequests(view.requests);
  const select = $("share-session");
  const chosen = select.value;
  select.replaceChildren(
    ...view.sessions.map((s) =>
      Object.assign(document.createElement("option"), {
        value: s.id,
        textContent: s.label,
      }),
    ),
  );
  if (chosen) select.value = chosen;
  for (const session of view.sessions) {
    item(
      $("sessions"),
      `${session.label}: ${session.tabs} tab(s), ${session.controlled} under control`,
      [
        [
          "Disconnect",
          `end:${session.label}`,
          () => command({ cmd: "end-session", session: session.id }),
        ],
      ],
    );
  }
  for (const origin of view.approved) {
    item($("approved"), origin, [
      ["Revoke", `revoke:${origin}`, () => command({ cmd: "revoke-site", origin })],
    ]);
  }
  for (const origin of view.denied) {
    item($("denied"), origin, [
      ["Forget", `forget:${origin}`, () => command({ cmd: "revoke-site", origin })],
    ]);
  }
  for (const grant of view.grants) {
    item(
      $("grants"),
      `${grant.category}: ${grant.granted ? "granted" : "not granted"}`,
      grant.granted
        ? [
            [
              "Revoke",
              `revoke-grant:${grant.category}`,
              () => command({ cmd: "revoke-grant", category: grant.category }),
            ],
          ]
        : [],
    );
  }
  for (const entry of view.activity) {
    item(
      $("activity"),
      `${entry.time} ${entry.session || "-"} ${entry.action} ${entry.origin} ${entry.ok ? "ok" : "failed"}`,
    );
  }
  for (const entry of view.audit) {
    item(
      $("audit"),
      `${entry.time} ${entry.session} ${entry.change} ${JSON.stringify(entry.before)} -> ${JSON.stringify(entry.after)}`,
    );
  }
  if (view.picker) renderPicker(view.picker);
  if (view.preview) {
    $("preview").hidden = !view.preview.available;
    $("preview").dataset.tab = String(view.preview.tab);
    $("preview-note").textContent = view.preview.available
      ? ""
      : "Preview unavailable for that tab.";
    if (view.preview.available) $("preview").src = view.preview.image;
  } else if (
    !$("preview").hidden &&
    view.previewing?.tab !== Number($("preview").dataset.tab)
  ) {
    // The previewed tab navigated or closed: its snapshot no longer shows it.
    $("preview").hidden = true;
    $("preview").removeAttribute("src");
    $("preview-note").textContent = "Preview no longer valid.";
  }
}

// Rebuilt only when the set of open requests changes, so a chooser keeps its files.
function renderRequests(requests) {
  const list = $("requests");
  const key = JSON.stringify(requests.map((r) => [r.id, r.status]));
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  list.replaceChildren();
  for (const request of requests) {
    const text = `${request.label} asks to ${request.summary}`;
    if (request.status === "pending") {
      item(list, text, [
        [
          "Allow",
          `allow-request:${request.id}`,
          () => command({ cmd: "request", id: request.id, allow: true }),
        ],
        [
          "Deny",
          `deny-request:${request.id}`,
          () => command({ cmd: "request", id: request.id, allow: false }),
        ],
      ]);
    } else if (request.status === "user") {
      item(list, `You have control: ${request.summary}`, [
        [
          "Done; let the agent continue",
          `resume:${request.id}`,
          () => command({ cmd: "user-done", id: request.id }),
        ],
        [
          "Keep the tab",
          `keep:${request.id}`,
          () => command({ cmd: "user-done", id: request.id, keep: true }),
        ],
      ]);
    } else if (request.status === "choosing") {
      const li = item(
        list,
        `${text}. A page can upload a file as soon as you choose it. Limits: ${request.limits.max_files} file(s), ${request.limits.max_bytes} bytes.`,
      );
      const input = Object.assign(document.createElement("input"), {
        type: "file",
        multiple: request.multiple,
        accept: request.accept,
        name: `files:${request.id}`,
      });
      const send = Object.assign(document.createElement("button"), {
        textContent: "Send",
        name: `upload:${request.id}`,
      });
      send.addEventListener("click", async () => {
        const files = await Promise.all(
          [...input.files].map(async (file) => ({
            name: file.name,
            size: file.size,
            data: encode(new Uint8Array(await file.arrayBuffer())),
          })),
        );
        await command({ cmd: "upload-files", id: request.id, files });
      });
      const cancel = Object.assign(document.createElement("button"), {
        textContent: "Cancel",
        name: `cancel-upload:${request.id}`,
      });
      cancel.addEventListener("click", () =>
        command({ cmd: "upload-files", id: request.id, files: [] }),
      );
      li.append(" ", input, " ", send, " ", cancel);
    }
  }
}

function encode(bytes) {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000)
    text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

function renderPicker(tabs) {
  $("picker").replaceChildren();
  for (const tab of tabs) {
    const li = item($("picker"), `${tab.title} (${tab.origin})`, [
      ["Preview", `preview:${tab.id}`, () => command({ cmd: "preview", tab: tab.id })],
      tab.approved
        ? [
            "Share",
            `share:${tab.id}`,
            () =>
              command({ cmd: "share", tab: tab.id, session: $("share-session").value }),
          ]
        : [
            "Approve site",
            `approve-origin:${tab.origin}`,
            () => command({ cmd: "approve-origin", origin: tab.origin }).then(search),
          ],
    ]);
    if (tab.favicon)
      li.prepend(
        Object.assign(document.createElement("img"), {
          src: tab.favicon,
          width: 16,
          height: 16,
        }),
      );
  }
}

function search() {
  return command({ cmd: "picker", query: $("search").value });
}

$("connect").addEventListener("click", () =>
  command({ cmd: "connect", label: $("label").value }),
);
$("disconnect").addEventListener("click", () => command({ cmd: "disconnect" }));
$("label").addEventListener("change", () =>
  command({ cmd: "label", label: $("label").value }),
);
$("cursor").addEventListener("change", () =>
  command({ cmd: "cursor", enabled: $("cursor").checked }),
);
$("allow-all").addEventListener("change", () =>
  command({ cmd: "allow-all", enabled: $("allow-all").checked }),
);
$("search").addEventListener("input", search);
$("find").addEventListener("click", search);
command({ cmd: "status" });
setInterval(() => command({ cmd: "status" }), 1000);
