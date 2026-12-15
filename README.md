# wesearch🕸️

[![PyPI version](https://img.shields.io/pypi/v/wesearch.svg)](https://pypi.org/project/wesearch/)
[![CI](https://github.com/rekursiv-ai/wesearch/actions/workflows/package-validation.yml/badge.svg?branch=main)](https://github.com/rekursiv-ai/wesearch/actions/workflows/package-validation.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Discord](https://img.shields.io/discord/1530237005311639592?logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/2GZFPPvCqn)

A wascally web research toolkit for agents; web search, web fetch, and publication research.

## Quick Start

```bash
uv add wesearch
```

See [Install](#install) for additional details.

`wesearch` is a synchronous, batteries-included library for programmatic web access: run a
search, fetch a page through a real-browser fingerprint, extract content, and look up scholarly
papers across multiple providers. It is the web layer factored out of a larger agent stack, so
it is built to survive bot-detection, rate limits, and flaky endpoints without a running browser
in the common case.

## Example

```python
from wesearch.search.search import search
from wesearch.fetch import RequestParams, RetryParams, fetch
from wesearch.scrape import get_element_content

# Web search: walks DEFAULT_SEARCH_CHAIN; first non-empty answer wins
hits = search("denoising recursion models", num_results=10)
for r in hits:
    print(r.title, r.url)

# Fetch + scrape
body = fetch(
    "https://example.com", request=RequestParams(retry=RetryParams(timeout_sec=10))
)
title = get_element_content(body.decode("utf-8"), "h1")

# Scholarly papers: Semantic Scholar + OpenAlex, reciprocal-rank-fused by default
from wesearch.paper.search import search as paper_search
from wesearch.paper.ids import normalize_id
from wesearch.paper.details import metadata

result = paper_search("attention is all you need", limit=5)
for rec in result.records:
    print(rec.title, rec.year)

meta = metadata(*normalize_id("arXiv:1706.03762"))
```

Each name is imported from the submodule that defines it; the top-level `__init__` re-exports
nothing.

## What's inside

```
wesearch/
├── types/           the vocabulary every layer shares; imports nothing internal
│   ├── params.py    RequestParams + Content/Retry/Observe/Policy; Transport,
│   │                  Extractor
│   └── errors.py    FetchError, BotDetectionError + subclasses
├── fetch/           the sole HTTP egress
│   ├── fetch.py     fetch(url, request=RequestParams(...)) -> body
│   ├── gate.py      host-wide per-site pacing and block recovery
│   ├── transport/   how bytes are retrieved
│   │   ├── curl.py      curl-cffi transport (TLS/JA3 browser impersonation)
│   │   ├── stdlib.py    dependency-free urllib transport
│   │   ├── zendriver.py opt-in real-Chrome backend for JS-gated pages
│   │   └── transport_routing.py  per-domain transport selection
│   ├── html_to_text.py how a fetched page becomes text
│   ├── providers/   per-site fetch strategies (reddit, google_news, x, ...)
│   └── challenge.py bot-challenge detection and classification
├── search/          web search over pluggable backends
│   └── search.py    search(...) over SearXNG / DuckDuckGo / Google;
│                      SearchResult / PaperResult / ImageResult
├── paper/           scholarly-paper lookup
│   ├── search.py    search(...) across Semantic Scholar, OpenAlex, SearXNG
│   ├── details.py   metadata / references / citations
│   ├── authors.py   author search and publication lists
│   ├── fetch.py     PDF download cascade
│   └── providers/   per-source backends (openalex, s2, searxng)
├── mcp/             the MCP surface; the only place the mcp SDK is imported
│   └── server.py    wesearch-mcp, one tool per public function
├── chrome/          real-browser fingerprints and the extension backend
│   ├── capture.py   finds a usable (non-snap) Chrome
│   ├── headers.py   Chrome request headers (incl. x-browser-validation)
│   ├── extension/   the Manifest V3 extension a user connects a profile with
│   ├── host.py      its native messaging host (python -m wesearch.chrome)
│   ├── bridge.py    frames and pairing records between host and sessions
│   ├── extension.py a session's connection; browser fetches in a temporary tab
│   └── workflows.py consent-gated and document workflows
├── web.py           fetch_web(...): fetch + provider dispatch + extraction
├── profile.py       cross-process per-(egress_ip, domain) cookie jar
└── scrape.py        get_element_content(html, selector)
```

## Install

```bash
uv add wesearch
```

If you're missing `uv`,
- Mac
  ```bash
  brew install uv
  ```
- Linux
  ```bash
  sudo apt install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Or with pip,
```bash
python -m pip install wesearch
```

## Transports

`fetch` picks a transport per domain:

- **curl-cffi** (default): TLS/JA3 browser impersonation, no browser process.
- **stdlib**: dependency-free `urllib` fallback.
- **zendriver**: a headless Chrome for JavaScript-gated pages, used only for domains that
  require it. One Chrome serves every process on the host: the first fetch launches it
  detached, later fetches attach over DevTools and work in their own tab.

A persistent per-`(egress_ip, domain)` cookie profile is loaded and saved
transparently. Every `fetch` is paced host-wide per site and IP (`fetch/gate.py` holds the
per-site table). A block locks the site briefly; one caller then probes it, a success
unlocks every caller, and a failure doubles the lock. Run `webrowser` to clear
blocks by hand: it opens a tab per challenge-locked site, and each site you load
there is unlocked. Run `webrowser URL` to open a specific page or sign in;
`webrowser` shares Chrome's profile and cookies with browser tools and fetches.
The command was previously named `zendriver`; the transport name remains
`"zendriver"`. Search results are cached host-wide for an hour, and a domain
learned to need the browser is re-probed after a week.

Check backend health with `python -m wesearch.tools` (add `--processes 12` to load-test the
shared browser).

## Browser backends

Every browser path -- the `"zendriver"` transport, `browser(...)`, and the MCP and
agent tools built on them -- drives one backend, chosen per `FetchSession`:

- **`isolated`** (default): wesearch's own managed Chrome profile, above. No setup.
- **`extension`**: a running Chrome profile you connect through the wesearch
  extension. Pages use that profile's sign-ins in place; no cookie, storage, or
  password is copied out of it.

Set `WESEARCH_BROWSER_BACKEND=extension` (and `WESEARCH_BROWSER_PROFILE=<id>` when
several profiles are connected) for a default, or pass
`FetchSession(browser_backend=..., browser_profile=...)`; an explicit choice wins
for that session. An unavailable backend is an error: nothing falls back to the
other backend or another profile. HTTP-only fetches never touch Chrome.

With wesearch installed, run `python -m wesearch.chrome install`.
On Linux, the default installs a signed Chrome extension through Chrome policy
so the debugger banner does not appear. It needs Google Chrome and OpenSSL,
and asks before using `sudo`. It installs only wesearch.

1. Run the install command. Open `chrome://policy` and click **Reload policies**.
2. Disable any old unpacked wesearch copy. Open the managed wesearch popup in
   the profile you want and click **Connect this profile**.
3. Run `python -m wesearch.chrome profiles` to check the connection.

Add `--unpacked` to register the host without `sudo` or policy changes. On
Linux or macOS, use **Load unpacked** at `chrome://extensions` and select the
folder the command prints. Chrome shows its debugging notice in this mode.
Banner-free install from a local CRX is not supported by this command on
macOS. Chrome requires managed deployment for off-store force-install there.

The command prints the per-user native-host registration it writes. The
registration's `path` names the launcher. Managed mode also writes
`/etc/opt/chrome/policies/managed/rekursiv-wesearch.json`,
`/etc/opt/chrome/wesearch/wesearch.crx` and
`/etc/opt/chrome/wesearch/updates.xml`, and keeps the signing key in
`rekursiv-ai/secrets/chrome-wesearch.pem` under the user's configuration folder.
To undo either mode, run `python -m wesearch.chrome uninstall`. It removes
the registration and launcher, and asks before using `sudo` to remove the policy
and package files. Then reload `chrome://policy`, and remove any unpacked copy at
`chrome://extensions`. It keeps the signing key, so a reinstall keeps the same
extension ID.

A session acts only on tabs it opened (in its own named tab group) or that you
shared with it, and only on sites you approve in the extension; site approval
is enforced on every request of those tabs, including redirects, frames, and
subresources, and popups they open are closed. Chrome shows its own notice
while a session's debugger is attached to a tab. Consent-gated workflows
(focus, takeover, uploads, downloads, asset export, profile data, bookmarks,
layout, notifications) answer `pending` until you decide in the extension.

Chrome takes at most 1000 approved sites (its limit on regex rules); past that,
no agent tab opens, rather than one opening without its site policy.

The extension asks for `debugger`, `declarativeNetRequest`, `downloads`,
`nativeMessaging`, `tabs`, `tabGroups`, `webNavigation`, `storage`, `history`,
`bookmarks`, `sessions`, `topSites`, and `notifications`, with access to all
sites; each is used only as described above.

| Capability | `isolated` | `extension` |
| --- | --- | --- |
| tabs, open, navigate, inspect, scroll, click, fill, press, drag, screenshot, close | yes | yes |
| mode change | yes | reports `headed`; refuses changes |
| `workflow` operations (`browser(action="workflow", operation=...)`) | unsupported | yes |
| Page-generated downloads (blob/data URLs) | -- | yes, when Chrome reports the download beginning in the tab's document |
| WebMCP (`document.modelContext`) | -- | yes where Chrome exposes it (origin trial, or `chrome://flags/#enable-webmcp-testing`); else reported unavailable |
| Browser root over direct DevTools | -- | refused: the profile is shared |
| Tab previews | -- | the window's visible tab only; a background tab's preview is unavailable |

## API keys & configuration

Everything works keyless out of the box; the environment variables below raise your rate limits
or unlock a backend, and are all optional unless noted.

- `SEMANTIC_SCHOLAR_API_KEY` -- optional. Without it, Semantic Scholar lookups (`paper.search`,
  `paper.details`) share a low-rate public tier, and `paper.search(..., source="fused")` may
  return `complete=False` when S2 throttles the request. Set it for a higher-throughput tier.
- `OPENALEX_EMAIL` -- optional. Identifies you to OpenAlex's "polite pool" for more headroom than
  anonymous requests.
- `OPENALEX_API_KEY` -- optional. A higher OpenAlex request budget.
- `BRAVE_API_KEY` -- optional. Enables the Brave Search API, last in the default
  search chain because it bills per request.
- `SEARXNG_URL` -- optional. The base URL of a SearXNG instance you control or trust; enables
  the `"searxng"` backend and the category tabs.

State (the cookie profile jar, cross-process rate-limit lockfiles, the browser
transport's persistent Chrome profile) is written under the OS's standard per-user data
directory -- `XDG_DATA_HOME` (or `~/.local/share`) on Linux, `~/Library/Application Support` on
macOS, `%LOCALAPPDATA%` on Windows -- namespaced per component (see `wesearch/lib/userdirs.py`).
No configuration file is required or read.

**The `"zendriver"` transport needs a non-snap Chrome or Chromium** (e.g. Google Chrome's
`.deb` on x86_64). Snap-packaged Chromium fails every launch with `BrowserUnavailableError`
for two reasons, neither of which the library can work around:

1. The snap wrapper takes several seconds to expose DevTools -- far beyond the launch budget
   (0.5s per attempt, 6 attempts), which is sized so the `curl-then-zendriver` cascade fails
   fast on hosts with no usable browser rather than stalling every fetch.
2. Snap's AppArmor confinement silently blocks writes under hidden home paths like
   `~/.local/share`, so Chrome dies on its profile lock wherever the profile jar lands by
   default.

## Development

```bash
uv sync --all-groups
```

Tests are tiered with pytest markers; the default run (`uv run pytest`) executes only the fast
unit tier:

```
addopts = -m 'not ci_smoke and not cuda and not integration and not performance and not cluster and not slow'
```

- `ci_smoke` -- slower package smoke tests, run explicitly in CI.
- `cuda` -- requires a real CUDA device.
- `integration` -- requires networking or external CLIs.
- `performance` -- timing-sensitive.
- `cluster` -- requires live cluster access.
- `slow` -- expensive local correctness tests (JIT, full fixtures, git, bash, a fresh interpreter).
- `real_llm` -- spawns a live LLM CLI; skipped unless `RUN_REAL_LLM=1`.

Run a specific tier with `uv run pytest -m integration`, or everything with
`uv run pytest -m ''`.

The `zendriver` backend tests need a Chrome or Chromium binary on `PATH`; without one they are
skipped automatically. No other system dependency is required to run the fast unit tier.

## MCP server

The toolkit is directly callable by coding agents over MCP:

```bash
pip install 'wesearch[mcp]'
wesearch-mcp                  # serves stdio; register it with your MCP client
```

For Claude Code: `claude mcp add --scope user wesearch -- wesearch-mcp`.

Tools exposed: `paper_search` (fused Semantic Scholar + OpenAlex),
`paper_details`, `paper_references`, `paper_citations`, `paper_pdf`
(downloads into the user cache and returns the path), `author_search`,
`author_papers`, `web_search`, and `web_fetch` (extracted page text; the
default transport escalates to a headless browser when a site bot-blocks the
header transports). Outputs are
deliberately compact for model consumption; abstracts are truncated and
empty fields dropped. The server is synchronous and per-client — state that
must be shared (rate limits, cookie profiles) is already cross-process
safe on disk, so no daemon is needed.

## See also

Sibling projects in the [rekursiv-ai](https://github.com/rekursiv-ai) family:

- [sagent](https://github.com/rekursiv-ai/sagent) — The self-mutating multi-provider coding-agent CLI and typed Python library.
- [trackinizer](https://github.com/rekursiv-ai/trackinizer) — Centralized agent database for tracking inquiries, work, and the evidence behind conclusions.
- [madcatter](https://github.com/rekursiv-ai/madcatter) — Rich-based Markdown renderer for the terminal; ships the `mdcat` CLI.
- [priml](https://github.com/rekursiv-ai/priml) — Composable PyTorch building blocks: models, optimizers, losses, and a step-based training loop.
- [configgle](https://github.com/rekursiv-ai/configgle) — Hierarchical experiment configuration in typed pure-Python dataclasses instead of YAML.
- [copybarista](https://github.com/rekursiv-ai/copybarista) — Bidirectional source sync for publishing OSS-ready trees from a monorepo.

## Citing

If you find our work useful, please consider citing:

```bibtex
@misc{rekursivai2026wesearch,
      title={Wesearch - A wascally web research toolkit for agents.},
      author={Joshua V. Dillon},
      year={2026},
      howpublished={Github},
      url={https://github.com/rekursiv-ai/wesearch},
}
```
