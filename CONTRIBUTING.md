# Contributing to wesearch

Thanks for helping improve wesearch.

## Why this file exists

wesearch accepts public changes through a generated public repository while the source tree stays canonical. Contributors need to know how to validate changes locally and which branches are safe to edit.

## Development setup

Requires Python 3.12 and uv.

```bash
uv sync --all-groups
uv run pytest
```

Before opening a pull request, run:

```bash
uv sync --all-groups
uv run ruff check --no-fix --no-cache .
uv run ruff format --check --no-cache .
uv run codespell .
uv run ty check
uv run basedpyright wesearch
uv run pytest
uv run python -c "import wesearch"
uv build
```

### Docker Compose smoke test

Run these commands when changing Docker packaging. They check the Chromium
binary and the MCP entry point without contacting research providers. The
[Compose workflow](.github/workflows/compose-smoke.yml) also exercises the
MCP handshake and tool listing over stdio.

```bash
docker compose -p wesearch-smoke build
docker compose -p wesearch-smoke run --rm -T --entrypoint chromium wesearch --version
docker compose -p wesearch-smoke run --rm -T wesearch </dev/null
docker compose -p wesearch-smoke down --volumes
```

## Public contribution flow

The public repository is synchronized with the canonical source tree. Public
changes should be made on normal contributor branches. After validation, the
sync workflow imports accepted changes back to the source repository for review.

Do not edit generated `wesearch/export/*` branches directly.

## Pull request expectations

- Keep changes focused.
- Include tests for behavior changes.
- Update README or docs when public behavior changes.
- Do not include secrets, private credentials, generated caches, or local environment files.
