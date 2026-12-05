# Security Policy

## Why this file exists

wesearch fetches arbitrary URLs, impersonates real-browser TLS/HTTP
fingerprints, parses untrusted HTML and JSON, and can drive a headless
Chrome. Several of these paths can be pointed at attacker-controlled hosts,
reach internal network addresses, or process hostile documents. Security
reports need a private path so exploit details are not published before
review.

## Reporting a vulnerability

Please report suspected security vulnerabilities privately by emailing hello@rekursiv.ai.

Include:

- Affected version or commit.
- Steps to reproduce.
- Expected impact.
- Any suggested mitigation.

Please do not open public issues for vulnerabilities until we have investigated and coordinated disclosure.

## Known limitations

- DNS rebinding in the Chrome backend. A host's address is checked by
  wesearch's own lookup before each request, but Chrome resolves the name
  again itself; a name that answers publicly to the first lookup and privately
  to the second reaches a loopback or private address. Checking the address
  Chrome connected to instead would refuse every page for a Chrome behind a
  local proxy, which reports the proxy's address.
- Pages that load between browser actions. A tab a person can see is left
  running so it does not show blank, so its page may navigate while no
  request guard is installed. The next action reads that page with only the
  lookup check above.

## Scope

Security reports are especially useful for:

- Server-side request forgery (SSRF): fetches reaching loopback, link-local,
  or private-range addresses, DNS-rebinding, or redirect chains that escape
  an intended host allowlist.
- Unsafe URL handling: scheme confusion (`file://`, `gopher://`), credential
  or header injection via crafted URLs, or open-redirect following.
- Untrusted-input parsing: crashes, resource exhaustion, or code paths
  triggered by hostile HTML/JSON/XML responses (including the paper providers'
  API payloads).
- Headless-browser risk: the opt-in Chrome (zendriver) backend executing
  attacker-controlled JavaScript in a context that leaks local state.
- Scraping ethics and safety: fingerprint/rate-limit logic that could be
  abused to evade site protections at scale.
- Exposure of local state (cookie profile jar, egress IP) in logs,
  errors, or fetched-content side channels.
- Dependency, packaging, or supply-chain concerns in the published wheel or
  its dependency set (curl-cffi, zendriver, beautifulsoup4, brotli, zstandard).
