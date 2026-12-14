"""Hermetic tests for the MCP server's tool wrappers (no network)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast, get_args, get_type_hints

import asyncio
import inspect
import itertools
import re

import pytest


# The MCP server needs the optional [mcp] extra. Skip the whole module when it is
# absent (e.g. a plain `uv run --frozen pytest`) instead of erroring
# on collection; CI installs the extra and exercises these tests.
pytest.importorskip("mcp.server")

from mcp import Client, ClientSession
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from treekle import from_plain

import fastjsonschema
import mcp.types as mcp_types

from wesearch import browser
from wesearch.browser import BrowserMode, BrowserResult
from wesearch.fetch import FetchSession
from wesearch.mcp import server
from wesearch.mcp.schema import Schema, literal_values
from wesearch.mcp.types import (
    BrowserParamsSchema,
    FetchBodyParamsSchema,
    SearchParamsSchema,
)
from wesearch.paper import authors, details, fetch, search
from wesearch.paper.types import AuthorRecord, PaperRecord
from wesearch.search import types
from wesearch.types.params import PolicyParams, Transport
from wesearch.web import FetchResult, _extract_text


if TYPE_CHECKING:
    from collections.abc import Callable


# A bare ``lambda *_a, **_k: value`` loses its signature to the type checker
# (reportUnknownLambdaType). This preserves the return type so patched calls stay fully
# typed.
def _returns[T](value: T) -> Callable[..., T]:
    """Return a typed stub callable for monkeypatching."""

    def returned(*_args: object, **_kwargs: object) -> T:
        return value

    return returned


def _fetch_web_returning(html: bytes, *, max_chars: int) -> Callable[..., FetchResult]:
    """Return a ``fetch_web`` stub that renders ``html`` through the real extractor."""

    def _stub(
        url: str,
        *,
        max_chars: int = max_chars,
        policy: object = None,
        session: object = None,
    ) -> FetchResult:
        del session, policy
        # Pinned, not defaulted: this stub feeds a few-line fixture, which the
        # default trafilatura scores as boilerplate and discards entirely --
        # leaving no text for the truncation assertion to be about.
        text = _extract_text(html, kind="html", url=url, extractor="html2text")
        return FetchResult(
            text=text[:max_chars],
            url=url,
            kind="html",
            truncated=len(text) > max_chars,
        )

    return _stub


_RECORD = PaperRecord(
    title="Microcanonical Sampling",
    authors=("A", "B", "C", "D", "E", "F", "G"),
    year=2025,
    doi="10.1000/x",
    abstract="a" * 900,
)


def test_paper_search_shapes_result(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = search.SearchResult(records=[_RECORD], total=41, complete=False)
    monkeypatch.setattr(search, "search", _returns(fake))
    out = server.paper_search("mclmc")
    assert out["total"] == 41
    assert out["complete"] is False
    first = from_plain(out["records"], list[dict[str, object]])[0]
    assert first["title"] == "Microcanonical Sampling"


def test_paper_details_normalizes_id(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_metadata(
        kind: str,
        canonical: str,
        *,
        session: FetchSession | None = None,
    ) -> PaperRecord:
        del session
        seen["id"] = (kind, canonical)
        return _RECORD

    monkeypatch.setattr(details, "metadata", fake_metadata)
    out = server.paper_details("https://arxiv.org/abs/2503.01234v2")
    assert seen["id"] == ("arxiv", "2503.01234v2")
    assert out["id"] == "arxiv:2503.01234v2"


def test_paper_pdf_writes_cache_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(fetch, "download", _returns((b"%PDF-fake", "arxiv")))
    monkeypatch.setattr(server, "cache_dir", _returns(tmp_path))
    out = server.paper_pdf("arxiv:2503.01234")
    path = out["path"]
    assert isinstance(path, str)
    assert path.endswith(".pdf")
    with open(path, "rb") as handle:  # noqa: PTH123 -- symmetry with write path is irrelevant here.
        assert handle.read() == b"%PDF-fake"
    assert out == {"path": path, "bytes": 9, "source": "arxiv"}


def test_author_search_shapes_result(monkeypatch: pytest.MonkeyPatch) -> None:
    record = AuthorRecord(author_id="123", name="Ada", h_index=40)
    fake = authors.AuthorSearchResult(records=[record], total=1)
    monkeypatch.setattr(authors, "search_authors", _returns(fake))
    out = server.author_search("ada")
    assert out["records"] == [{"author_id": "123", "name": "Ada", "h_index": 40}]


def test_web_search_description_names_the_real_fallback_order() -> None:
    doc = server.web_search.__doc__ or ""
    assert f"tries {', '.join(types.DEFAULT_SEARCH_CHAIN)} in order" in doc


def test_web_search_returns_lean_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [types.SearchResult(url="https://e.co", title="E", snippet="s")]
    monkeypatch.setattr(server, "search", _returns(rows))
    out = server.web_search("q")
    assert out == [{"url": "https://e.co", "title": "E", "snippet": "s"}]


def test_web_fetch_extracts_and_truncates(monkeypatch: pytest.MonkeyPatch) -> None:
    html = b"<html><body><p>Hello</p><script>no</script><p>World</p></body></html>"
    monkeypatch.setattr(server, "fetch_web", _fetch_web_returning(html, max_chars=7))
    out = server.web_fetch("https://e.co", max_chars=7)
    assert out["truncated"] is True
    text = out["text"]
    assert isinstance(text, str)
    assert "Hello" in text


def test_web_fetch_routes_through_the_shared_render_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP tool renders via ``fetch_web``, not a private HTML dump.

    It hand-rolled a BeautifulSoup text dump for a while, so the MCP surface
    silently lacked the provider dispatch, feed rendering, and extractor
    selection every other caller got. Pinned by asserting the ``kind`` only
    ``fetch_web`` can report.
    """
    captured: dict[str, object] = {}

    def _fake(
        url: str,
        *,
        max_chars: int | None = None,
        policy: object = None,
        session: object = None,
    ) -> object:
        del session, max_chars
        captured["extractor"] = getattr(policy, "extractor", None)
        return FetchResult(text="body", url=url, kind="html", truncated=False)

    monkeypatch.setattr(server, "fetch_web", _fake)
    out = server.web_fetch("https://e.co", extractor="trafilatura")
    assert out["kind"] == "html"
    assert captured["extractor"] == "trafilatura"


def test_web_fetch_forwards_every_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each ``Transport`` value reaches the policy verbatim.

    The parameter was a ``browser: bool`` collapsing five transports into two,
    and ``resolve_transport`` maps ``"auto"`` to ``"curl-then-zendriver"`` for
    an eligible GET -- so both boolean values selected the SAME transport and
    the flag chose nothing at all. ``curl`` and ``stdlib`` were unreachable
    from MCP entirely.
    """
    captured: dict[str, object] = {}

    def _fake(
        url: str,
        *,
        max_chars: int | None = None,
        policy: object = None,
        session: object = None,
    ) -> FetchResult:
        del session, max_chars
        captured["transport"] = getattr(policy, "transport", None)
        return FetchResult(text="body", url=url, kind="html", truncated=False)

    monkeypatch.setattr(server, "fetch_web", _fake)
    for transport in cast(tuple[Transport, ...], get_args(Transport)):
        server.web_fetch("https://e.co", transport=transport)
        assert captured["transport"] == transport


def test_web_search_forwards_categories_and_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP search surface exposes what the sagent tool does.

    ``categories`` and ``transport`` were absent, so an MCP client could not
    reach a SearXNG result tab or pin a retrieval path.
    """
    captured: dict[str, object] = {}

    def _fake(query: str, **kwargs: object) -> list[types.SearchResult]:
        del query
        captured.update(kwargs)
        return [types.SearchResult(url="https://e.co", title="E", snippet="s")]

    monkeypatch.setattr(server, "search", _fake)
    server.web_search("q", categories="science", transport="curl")
    assert captured["categories"] == "science"
    assert captured["transport"] == "curl"


# The params a GET-only surface omits BY DESIGN. Named, so the omission is a
# stated boundary a reader can check rather than a gap the comparison happens
# not to look at.
_MCP_OMITS = frozenset({"method", "json", "form"})


_PARAM_SURFACES: list[tuple[type[Schema], str, frozenset[str]]] = [
    (FetchBodyParamsSchema, "web_fetch", _MCP_OMITS),
    (SearchParamsSchema, "web_search", frozenset()),
    (BrowserParamsSchema, "web_browser", frozenset()),
]


@pytest.mark.parametrize(("spec", "tool", "omitted"), _PARAM_SURFACES)
def test_mcp_renders_every_declared_param(
    spec: type[Schema],
    tool: str,
    omitted: frozenset[str],
) -> None:
    """Every declared param, on both surfaces, derived from the spec.

    The first version of this check iterated a hand-typed
    ``("transport", "extractor")`` pair, so the three params the surfaces
    actually differ on -- ``method``, ``json``, ``form`` -- were never
    examined, and a param added to the spec would have gone unnoticed exactly
    as the MCP ``browser`` bool did. ``web_search`` had no check at all.
    """
    fn: object = getattr(server, tool)  # pyright: ignore[reportAny] -- Tool names come from the declared schema table.
    assert callable(fn)
    declared = set(spec.fields())
    hints = cast(dict[str, object], get_type_hints(fn))
    assert declared - set(hints) == omitted
    for name in declared & set(hints):
        field = spec.fields()[name]
        if field.choices:
            assert set(literal_values(hints[name])) == set(field.choices), (
                f"{tool}.{name} values diverged"
            )
        if not field.required:
            assert _signature_default(fn, name) == field.default, (
                f"{tool}.{name} default diverged"
            )


def _signature_default(fn: Callable[..., object], name: str) -> object:
    """Return the default value ``fn``'s signature gives ``name``."""
    parameter = inspect.signature(fn).parameters[name]
    return cast(str | int | float | bool | None, parameter.default)


def test_web_fetch_refuses_private_hosts_for_the_model_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An agent-supplied URL is the SSRF trust boundary. The server no longer has
    # to opt in -- "untrusted" is the default -- so what it owes is simply not
    # opting OUT, which this pins.
    captured: dict[str, object] = {}

    def _fake_fetch(
        url: str,
        *,
        max_chars: int | None = None,
        policy: object = None,
        session: object = None,
    ) -> FetchResult:
        del session, max_chars
        assert isinstance(policy, PolicyParams)
        captured["allow_private_hosts"] = policy.allow_private_hosts
        return FetchResult(text="ok", url=url, kind="html", truncated=False)

    monkeypatch.setattr(server, "fetch_web", _fake_fetch)
    server.web_fetch("https://e.co")
    # The validation itself is pinned in fetch/common_test.py; what this server
    # owes is leaving the safe default alone.
    assert captured["allow_private_hosts"] is False


def test_web_fetch_rejects_a_nonpositive_max_chars() -> None:
    # A negative bound slices from the END, returning nearly the whole page
    # while still reporting truncated=True.
    with pytest.raises(ToolError, match="ValueError: 'max_chars'"):
        server.web_fetch("https://e.co", max_chars=-1)


def test_paper_search_rejects_a_nonpositive_limit() -> None:
    # Unbounded, this reaches paginate's own ValueError, which escapes the
    # PaperError contract every caller catches.
    with pytest.raises(ToolError, match="ValueError: 'limit'"):
        server.paper_search("q", limit=0)


@pytest.mark.parametrize(
    ("tool", "first"),
    [
        (server.paper_references, "10.1000/x"),
        (server.paper_citations, "10.1000/x"),
        (server.author_search, "ada"),
        (server.author_papers, "123"),
    ],
)
def test_every_limited_tool_rejects_a_nonpositive_limit(
    monkeypatch: pytest.MonkeyPatch,
    tool: Callable[..., object],
    first: str,
) -> None:
    _refuse_backends(monkeypatch)
    with pytest.raises(ToolError, match=r"^ValueError: 'limit' must be >= 1, got 0\.$"):
        tool(first, limit=0)


def _refuse_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any backend call, so a validation the tool skipped stays offline."""

    def reached(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("backend reached")

    for owner, name in (
        (details, "references"),
        (details, "citations"),
        (authors, "search_authors"),
        (authors, "author_papers"),
    ):
        monkeypatch.setattr(owner, name, reached)


def test_author_papers_rejects_an_inverted_year_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_backends(monkeypatch)
    with pytest.raises(
        ToolError,
        match=r"^ValueError: 'year_from' \(2021\) exceeds 'year_to' \(2020\)\.$",
    ):
        server.author_papers("123", year_from=2021, year_to=2020)


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        (
            "web_search",
            {"query": "q", "backend": "searxng"},
            "SearchError: SEARXNG_URL must be set",
        ),
        ("paper_details", {"paper_id": "not-an-id"}, "InvalidIdError: "),
    ],
)
def test_tool_errors_reach_the_client_with_their_message(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, object],
    message: str,
) -> None:
    """A library error reaches the MCP client as a ToolError carrying its text.

    The SDK withholds the text of every other exception, so each of these read
    as a bare ``Error executing tool <name>`` -- a missing ``SEARXNG_URL`` was
    indistinguishable from a DuckDuckGo CAPTCHA. Both cases fail before any
    network I/O.
    """
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    with pytest.raises(ToolError, match=message) as caught:
        asyncio.run(server.mcp.call_tool(tool, arguments))
    assert not isinstance(caught.value, UnexpectedToolError)


def test_paper_pdf_gives_colliding_slugs_distinct_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # ``id_slug`` maps every unsafe character to ``_``, so these two valid DOIs
    # slug identically and one paper's bytes overwrote the other's.
    monkeypatch.setattr(server, "cache_dir", _returns(tmp_path))
    monkeypatch.setattr(fetch, "download", _returns((b"%PDF-a", "oa")))
    first = server.paper_pdf("10.1234/a_b")["path"]
    monkeypatch.setattr(fetch, "download", _returns((b"%PDF-b", "oa")))
    second = server.paper_pdf("10.1234/a/b")["path"]
    assert first != second
    assert isinstance(first, str)
    assert Path(first).read_bytes() == b"%PDF-a"


def test_paper_pdf_survives_a_long_doi_suffix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # An unbounded slug exceeds the 255-byte filename limit and raises OSError.
    monkeypatch.setattr(server, "cache_dir", _returns(tmp_path))
    monkeypatch.setattr(fetch, "download", _returns((b"%PDF-x", "oa")))
    path = server.paper_pdf("10.1234/" + "a" * 300)["path"]
    assert isinstance(path, str)
    assert Path(path).read_bytes() == b"%PDF-x"


def test_paper_search_emits_library_records_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deduplication and the ``limit`` trim belong to the library, which owns the
    # identifier graph and the ranking. A server-side pass can only re-decide
    # identity from the lean fields it kept -- which is how the prior casefolded
    # -title dedup destroyed distinct papers that share a title ("Discussion",
    # "Editorial introduction"). Emit exactly what the library returned.
    distinct = PaperRecord(title="Discussion", doi="10.1/a", year=1998)
    namesake = PaperRecord(title="Discussion", doi="10.1/b", year=1997)
    fake = search.SearchResult(records=[distinct, namesake], total=2, complete=True)
    monkeypatch.setattr(search, "search", _returns(fake))
    out = server.paper_search("discussion")
    assert len(from_plain(out["records"], list[object])) == 2


_TOOLS = (
    "paper_search",
    "paper_details",
    "paper_references",
    "paper_citations",
    "paper_pdf",
    "author_search",
    "author_papers",
    "web_search",
    "web_fetch",
    "web_browser",
)


_LISTING = details.Listing(records=[_RECORD], complete=True)


_SESSION_CALLS: list[tuple[str, dict[str, object], tuple[object, str, object]]] = [
    (
        "paper_search",
        {"query": "q"},
        (search, "search", search.SearchResult(records=[], total=0, complete=True)),
    ),
    ("paper_details", {"paper_id": "10.1000/x"}, (details, "metadata", _RECORD)),
    ("paper_references", {"paper_id": "10.1000/x"}, (details, "references", _LISTING)),
    ("paper_citations", {"paper_id": "10.1000/x"}, (details, "citations", _LISTING)),
    ("paper_pdf", {"paper_id": "10.1000/x"}, (fetch, "download", (b"%PDF-x", "oa"))),
    (
        "author_search",
        {"query": "ada"},
        (authors, "search_authors", authors.AuthorSearchResult(records=[], total=0)),
    ),
    ("author_papers", {"author_id": "1"}, (authors, "author_papers", _LISTING)),
    ("web_search", {"query": "q"}, (server, "search", [])),
    ("web_browser", {"action": "tabs"}, (browser, "browser", BrowserResult())),
    (
        "web_fetch",
        {"url": "https://e.co"},
        (
            server,
            "fetch_web",
            FetchResult(text="t", url="https://e.co", kind="html", truncated=False),
        ),
    ),
]


@pytest.fixture
def fast_output_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check each tool result against its output schema with fastjsonschema.

    mcp's client imports jsonschema for its first check: 720 ms, 614 of them
    ``rfc3987_syntax`` building an IRI grammar these schemas never use.
    """
    compiled: dict[str, Callable[[object], object]] = {}

    async def validate(
        self: ClientSession,
        name: str,
        result: mcp_types.CallToolResult,
    ) -> None:
        if name not in compiled:
            listed = await self.list_tools()
            [tool] = [tool for tool in listed.tools if tool.name == name]
            schema = tool.output_schema
            compiled[name] = (
                _accept if schema is None else fastjsonschema.compile(schema)
            )
        _ = compiled[name](cast(object, result.structured_content))

    monkeypatch.setattr(ClientSession, "validate_tool_result", validate)


def _accept(content: object) -> object:
    """Stand in for a tool that declares no output schema."""
    return content


@pytest.mark.usefixtures("fast_output_validation")
def test_every_tool_shares_one_session_per_server_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen: list[object] = []
    for _, _, (owner, attribute, value) in _SESSION_CALLS:

        def record(*args: object, value: object = value, **kwargs: object) -> object:
            del args
            seen.append(kwargs.get("session"))
            return value

        monkeypatch.setattr(owner, attribute, record)
    monkeypatch.setattr(server, "cache_dir", _returns(tmp_path))
    closed: list[FetchSession] = []

    def close(self: FetchSession) -> None:
        closed.append(self)

    monkeypatch.setattr(FetchSession, "close", close)

    async def run() -> None:
        async with Client(server.mcp) as client:
            for tool, arguments, _ in _SESSION_CALLS:
                result = await client.call_tool(tool, arguments)
                assert not result.is_error, (tool, result.content)

    asyncio.run(run())
    assert len(seen) == len(_SESSION_CALLS)
    assert isinstance(seen[0], FetchSession)
    assert all(session is seen[0] for session in seen)
    assert closed == [seen[0]]


def test_append_doc_preserves_existing_text_and_adds_extra() -> None:
    def tool() -> None:
        """Existing."""

    decorated = server._append_doc("Generated.")(tool)
    assert decorated is tool
    assert tool.__doc__ == "Existing.\n\nGenerated.\n"


def test_append_doc_dedents_to_the_extras_column_and_accepts_no_doc() -> None:
    """Python 3.12 keeps the body indentation that 3.13+ strips from __doc__."""

    def tool() -> None:
        pass

    tool.__doc__ = "Summary.\n\n    Args:\n      x: An arg.\n    "
    assert server._append_doc("Extra")(tool).__doc__ == (
        "Summary.\n\nArgs:\n  x: An arg.\n\nExtra\n"
    )

    tool.__doc__ = None
    assert server._append_doc("Extra")(tool).__doc__ == "\n\nExtra\n"


def test_main_runs_server(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[bool] = []
    monkeypatch.setattr(server.mcp, "run", lambda: called.append(True))
    assert server.main() == 0
    assert called == [True]


def test_published_descriptions_are_dedented_on_every_python() -> None:
    # Python 3.12 keeps a docstring's indentation; 3.13 strips it at compile time.
    # Simulate the 3.12 form so this bites on any interpreter.
    def tool() -> None:
        pass

    tool.__doc__ = "Head.\n\n    Args:\n      x: y\n    "
    assert server._surface_errors(tool).__doc__ == "Head.\n\nArgs:\n  x: y"


def test_all_tools_registered() -> None:
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == set(_TOOLS)


# A client reads each tool's docstring as its description, and the gates require
# that docstring to carry ``Args:`` and ``Returns:``. Both sections drifted from the
# code once already -- ``web_fetch`` advertised transports that do not exist and four
# return fields it never sent -- so both are pinned to what each tool really takes
# and returns.
@pytest.mark.parametrize("tool", _TOOLS)
def test_tool_description_documents_every_parameter(tool: str) -> None:
    published = {t.name: t for t in asyncio.run(server.mcp.list_tools())}[tool]
    entries = _entries(_section(published.description or "", "Args"))
    schema = cast(dict[str, object], published.input_schema)
    properties = from_plain(schema["properties"], dict[str, object])
    assert list(entries) == list(properties)
    for name, text in entries.items():
        # A value an entry quotes must be one the parameter accepts.
        allowed = _enum_values(properties[name])
        quoted = {match.group(1) for match in re.finditer(r'"([^"]+)"', text)}
        assert not allowed or quoted <= allowed, f"{tool}.{name}: {quoted - allowed}"


# Keys are written in double quotes under ``Returns:``, values in single quotes, so
# the documented key set can be read back exactly. ``paper_details`` (one paper's
# lean record, whose keys vary with the fields it has) and ``web_search`` (a list)
# return no fixed key set and are absent by design.
_RETURN_SHAPES: list[tuple[str, Callable[..., object], tuple[object, str, object]]] = [
    (
        "paper_search",
        server.paper_search,
        (
            search,
            "search",
            search.SearchResult(records=[_RECORD], total=1, complete=True),
        ),
    ),
    ("paper_references", server.paper_references, (details, "references", _LISTING)),
    ("paper_citations", server.paper_citations, (details, "citations", _LISTING)),
    ("paper_pdf", server.paper_pdf, (fetch, "download", (b"%PDF-x", "arxiv"))),
    (
        "author_search",
        server.author_search,
        (authors, "search_authors", authors.AuthorSearchResult(records=[], total=0)),
    ),
    ("author_papers", server.author_papers, (authors, "author_papers", _LISTING)),
    (
        "web_fetch",
        server.web_fetch,
        (
            server,
            "fetch_web",
            FetchResult(text="t", url="https://e.co", kind="html", truncated=False),
        ),
    ),
]


@pytest.mark.parametrize(("name", "tool", "stub"), _RETURN_SHAPES)
def test_tool_description_names_every_returned_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    tool: Callable[..., object],
    stub: tuple[object, str, object],
) -> None:
    owner, attribute, value = stub
    monkeypatch.setattr(owner, attribute, _returns(value))
    monkeypatch.setattr(server, "cache_dir", _returns(tmp_path))
    published = {t.name: t for t in asyncio.run(server.mcp.list_tools())}[name]
    returns = "\n".join(_section(published.description or "", "Returns"))
    documented = {match.group(1) for match in re.finditer(r'"(\w+)"', returns)}
    # One positional argument serves every tool here: each takes a query or an id
    # first, and the stub ignores it.
    out = tool("10.1000/x")
    assert isinstance(out, dict)
    assert documented == set(cast(dict[str, object], out))


def _section(description: str, name: str) -> list[str]:
    """Return the indented lines under ``description``'s ``name:`` header."""
    # `cleandoc`: Python 3.12 keeps the docstring indentation 3.13+ strips.
    lines = inspect.cleandoc(description).splitlines()
    body = lines[lines.index(f"{name}:") + 1 :]
    return list(itertools.takewhile(lambda line: line.startswith("  "), body))


def _entries(lines: list[str]) -> dict[str, str]:
    """Map each ``name: text`` entry of a docstring section to its whole text."""
    entries: dict[str, str] = {}
    name = ""
    for line in lines:
        if entry := re.match(r"  (\w+): (.*)", line):
            name = entry.group(1)
            entries[name] = entry.group(2)
        else:
            entries[name] += f" {line.strip()}"
    return entries


def _enum_values(schema: object) -> set[object]:
    """Return every ``enum`` member of a JSON-Schema property, through ``anyOf``."""
    prop = from_plain(schema, dict[str, object])
    values = set(from_plain(prop.get("enum"), list[object], default=list[object]()))
    for branch in from_plain(
        prop.get("anyOf"),
        list[dict[str, object]],
        default=list[dict[str, object]](),
    ):
        values |= _enum_values(branch)
    return values


def test_browser_forwards_all_arguments_and_returns_native_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    def act(action: str, **kwargs: object) -> BrowserResult:
        seen.append({"action": action, **kwargs})
        return BrowserResult(text="bounded", truncated=True, screenshot=b"png")

    monkeypatch.setattr(browser, "browser", act)
    arguments = {
        "action": "fill",
        "tab_id": "t",
        "url": "",
        "selector": "#p",
        "text": "secret",
        "key": "",
        "to_selector": "#slot",
        "dx": 12.5,
        "dy": -3.0,
        "max_chars": 17,
        "timeout_sec": 4.5,
        "pattern": "jepa",
        "ignore_case": True,
        "before": 1,
        "after": 2,
        "context": 3,
        "invert": True,
        "word": True,
        "fixed": True,
        "only_matching": True,
        "max_count": 4,
        "multiline": True,
    }
    result = asyncio.run(server.mcp.call_tool("web_browser", arguments))
    assert isinstance(result, mcp_types.CallToolResult)
    assert seen == [
        {
            **arguments,
            "mode": None,
            "restart": False,
            "operation": "",
            "params": {},
            "session": None,
        },
    ]
    assert cast(object, result.structured_content) == {
        "tab": None,
        "tabs": [],
        "text": "bounded",
        "elements": [],
        "truncated": True,
        "mode": None,
        "restarted": False,
        "data": {},
    }
    images = [
        part for part in result.content if isinstance(part, mcp_types.ImageContent)
    ]
    assert len(images) == 1
    assert images[0].mime_type == "image/png"
    assert images[0].data == "cG5n"
    assert all(
        "cG5n" not in part.text
        for part in result.content
        if isinstance(part, mcp_types.TextContent)
    )


def test_browser_forwards_a_workflow_and_returns_its_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    def act(action: str, **kwargs: object) -> BrowserResult:
        seen.append({"action": action, **kwargs})
        return BrowserResult(data={"outcome": "pending", "request": 2})

    monkeypatch.setattr(browser, "browser", act)
    result = asyncio.run(
        server.mcp.call_tool(
            "web_browser",
            {
                "action": "workflow",
                "tab_id": "t",
                "operation": "focus",
                "params": {"reason": "sign in"},
                "backend": "extension",
                "profile": "work",
            },
        ),
    )
    assert isinstance(result, mcp_types.CallToolResult)
    assert seen[0]["operation"] == "focus"
    assert seen[0]["params"] == {"reason": "sign in"}
    session = seen[0]["session"]
    assert isinstance(session, FetchSession)
    assert (session.browser_backend, session.browser_profile) == ("extension", "work")
    structured = cast(object, result.structured_content)
    assert isinstance(structured, dict)
    assert structured["data"] == {"outcome": "pending", "request": 2}


def test_browser_surfaces_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> BrowserResult:
        del args, kwargs
        raise ValueError("Unknown tab")

    monkeypatch.setattr(browser, "browser", fail)
    with pytest.raises(ToolError, match="ValueError: Unknown tab"):
        asyncio.run(
            server.mcp.call_tool(
                "web_browser",
                {"action": "inspect", "tab_id": "gone"},
            ),
        )


@pytest.mark.parametrize("mode", [None, "headed", "headless"])
@pytest.mark.parametrize("restart", [False, True])
def test_browser_mode_control_reaches_library(
    monkeypatch: pytest.MonkeyPatch,
    mode: BrowserMode | None,
    restart: bool,
) -> None:
    seen: list[dict[str, object]] = []

    def act(action: str, **kwargs: object) -> BrowserResult:
        seen.append({"action": action, **kwargs})
        return BrowserResult(mode=mode, restarted=restart)

    monkeypatch.setattr(browser, "browser", act)
    result = asyncio.run(
        server.mcp.call_tool(
            "web_browser",
            {"action": "mode", "mode": mode, "restart": restart},
        ),
    )
    assert isinstance(result, mcp_types.CallToolResult)
    assert seen[0]["mode"] == mode
    assert seen[0]["restart"] is restart
    data = from_plain(cast(object, result.structured_content), dict[str, object])
    assert data["mode"] == mode
    assert data["restarted"] is restart
    assert "consent" in (server.web_browser.__doc__ or "")


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
