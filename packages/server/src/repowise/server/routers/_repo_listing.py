"""Row assembly for ``GET /api/repos``: merge primary and workspace databases,
flag unindexed repos, and in workspace mode attach aliases and placeholders.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from repowise.core.docs_mode import resolve_docs_mode
from repowise.core.persistence.models import GraphNode, Repository
from repowise.server.mcp_server._meta import resolve_indexed_commit
from repowise.server.routers._sorting import repository_sort_key
from repowise.server.schemas import RepoResponse


def _select_repos_with_index_flag():
    """``(Repository, has file nodes)`` rows: the honest "was it indexed" test."""
    has_files_subq = (
        select(GraphNode.repository_id)
        .where(GraphNode.node_type == "file")
        .group_by(GraphNode.repository_id)
        .subquery()
    )
    return select(Repository, has_files_subq.c.repository_id.is_not(None)).outerjoin(
        has_files_subq, Repository.id == has_files_subq.c.repository_id
    )


async def load_repositories(
    session: AsyncSession, ws_sessions: Mapping[str, Callable[[], Any]]
) -> tuple[list[Repository], set[str]]:
    """Every registered repository, newest first, and the ids that are indexed."""
    result = await session.execute(
        _select_repos_with_index_flag().order_by(Repository.updated_at.desc())
    )
    repos: list[Repository] = []
    indexed_repo_ids: set[str] = set()
    for r, is_indexed in result.all():
        repos.append(r)
        if is_indexed:
            indexed_repo_ids.add(r.id)
    seen_ids = {r.id for r in repos}

    # In workspace mode, also fetch repos from other workspace DBs
    for repo_id, ws_factory in ws_sessions.items():
        if repo_id in seen_ids:
            continue
        try:
            async with ws_factory() as ws_session:
                ws_result = await ws_session.execute(
                    _select_repos_with_index_flag().where(Repository.id == repo_id)
                )
                row = ws_result.first()
                if row:
                    ws_repo, ws_is_indexed = row
                    repos.append(ws_repo)
                    seen_ids.add(ws_repo.id)
                    if ws_is_indexed:
                        indexed_repo_ids.add(ws_repo.id)
        except Exception:
            pass

    # Rows from different backends mix aware and naive timestamps; the key normalizes them.
    repos.sort(key=repository_sort_key, reverse=True)
    return repos, indexed_repo_ids


#: The last assembled listing: ``(key, rows)``. Assembling it opens each
#: checkout's ``state.json`` and ``config.yaml`` five times, about 10 ms an
#: open on a network mount: 1.6 s for 31 repositories, on the event loop, for
#: a call every page's layout waits on.
_listing: tuple[Any, list[RepoResponse]] | None = None


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _is_dir(path: Path) -> bool | None:
    try:
        return path.is_dir()
    except OSError:  # the assembly reads an unreadable directory as "needs_index"
        return None


def listing_key(
    repos: list[Repository], indexed_repo_ids: set[str], ws_config: Any, ws_root: Any
) -> tuple[Any, ...]:
    """Everything the assembled rows are read from: the stored rows, the two
    files each checkout is read through, and the workspace's members."""
    rows = []
    for r in repos:
        files: tuple[Any, ...] = ()
        if r.local_path:
            root = Path(r.local_path) / ".repowise"
            files = (
                _file_identity(root / "state.json"),
                _file_identity(root / "config.yaml"),
                _is_dir(Path(r.local_path)),
            )
        rows.append(
            (
                r.id,
                r.name,
                r.url,
                r.local_path,
                r.default_branch,
                r.head_commit,
                r.settings_json,
                r.created_at,
                r.updated_at,
                r.id in indexed_repo_ids,
                files,
            )
        )
    members = None
    if ws_config is not None and ws_root is not None:
        members = tuple(
            (e.alias, str(e.path), bool(e.is_primary), _is_dir(Path(ws_root) / e.path))
            for e in ws_config.repos
        )
    return (tuple(rows), members, str(ws_root) if ws_root else None)


def kept_listing(key: tuple[Any, ...]) -> list[RepoResponse] | None:
    """Copies of the rows assembled under *key*, or ``None`` when something moved."""
    if _listing is None or _listing[0] != key:
        return None
    return [r.model_copy(deep=True) for r in _listing[1]]


def keep_listing(key: tuple[Any, ...], rows: list[RepoResponse]) -> None:
    global _listing
    _listing = (key, [r.model_copy(deep=True) for r in rows])


def heal_indexed_commits(responses: list[RepoResponse]) -> None:
    # The resolved indexed commit; diverged stamps keep the row's own value.
    for resp in responses:
        if resp.local_path:
            resp.head_commit = (
                resolve_indexed_commit(resp.head_commit, resp.local_path) or resp.head_commit
            )


def flag_unindexed(responses: list[RepoResponse], indexed_repo_ids: set[str]) -> None:
    # head_commit is stamped at registration, so "indexed" means file nodes exist.
    for resp in responses:
        if resp.workspace_status is None and resp.local_path and resp.id not in indexed_repo_ids:
            try:
                if not Path(resp.local_path).is_dir():
                    resp.workspace_status = "missing_dir"
                else:
                    resp.workspace_status = "needs_index"
            except OSError:
                resp.workspace_status = "needs_index"


def _apply_state_file(resp: RepoResponse) -> None:
    # The docs mode and index tier are recorded per-repo in state.json.
    # Read it once per response: cheap, and never failing.
    state_path = Path(resp.local_path) / ".repowise" / "state.json"
    if not state_path.is_file():
        return
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        resp.docs_mode = resolve_docs_mode(state)
        # A state file with no docs fields at all keeps the legacy docs_enabled=True.
        if not any(k in state for k in ("docs_mode", "docs_enabled", "provider", "model")):
            resp.docs_enabled = True
        else:
            resp.docs_enabled = resp.docs_mode != "none"
        resp.docs_skip_reason = state.get("docs_skip_reason")
        resp.run_mode = state.get("run_mode")
        resp.git_tier = state.get("git_tier")
    except Exception:
        pass


def attach_workspace_metadata(
    responses: list[RepoResponse],
    ws_config: Any,
    ws_root_path: Path,
    indexed_repo_ids: set[str],
) -> set[str]:
    """Attach alias + identity + docs status to registered rows.

    Returns the aliases that matched a registered row.
    """
    # Map local_path → alias entry for quick attach on registered rows.
    by_path: dict[str, object] = {
        str((ws_root_path / e.path).resolve()): e for e in ws_config.repos
    }
    matched_aliases: set[str] = set()
    for resp in responses:
        if not resp.local_path:
            continue
        entry = by_path.get(str(Path(resp.local_path).resolve()))
        if entry is None:
            continue
        resp.workspace_alias = entry.alias
        resp.is_primary = bool(entry.is_primary)
        if resp.id in indexed_repo_ids:
            resp.workspace_status = "indexed"
        matched_aliases.add(entry.alias)
        _apply_state_file(resp)
    return matched_aliases


def unregistered_workspace_rows(
    ws_config: Any, ws_root_path: Path, matched_aliases: set[str]
) -> list[RepoResponse]:
    """Synthesize entries for repos in the workspace that aren't registered yet."""
    now = datetime.now(UTC)
    rows: list[RepoResponse] = []
    for entry in ws_config.repos:
        if entry.alias in matched_aliases:
            continue
        abs_path = (ws_root_path / entry.path).resolve()
        status = "needs_index" if abs_path.is_dir() else "missing_dir"
        # Synthetic, stable, prefixed ID so the frontend can route to a
        # CTA card without colliding with real repo UUIDs.
        synthetic_id = f"ws:{entry.alias}"
        rows.append(
            RepoResponse(
                id=synthetic_id,
                name=entry.alias,
                url="",
                local_path=str(abs_path),
                default_branch="main",
                head_commit=None,
                settings={},
                created_at=now,
                updated_at=now,
                workspace_alias=entry.alias,
                workspace_status=status,
                is_primary=bool(entry.is_primary),
                docs_enabled=False,
                docs_mode="none",
                docs_skip_reason="not indexed yet",
            )
        )
    return rows
