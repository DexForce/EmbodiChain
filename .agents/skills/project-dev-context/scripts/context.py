# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Validate, route, and inspect change impact for the agent context map."""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote

import yaml

__all__ = [
    "affected_topics",
    "affected_user_docs",
    "load_map",
    "main",
    "route_topics",
    "validate_map",
]

_REQUIRED_TOPIC_FIELDS = {
    "id",
    "title",
    "aliases",
    "keywords",
    "paths",
    "source_of_truth",
    "related_topics",
    "status",
}
_LIST_FIELDS = {"aliases", "keywords", "paths", "source_of_truth", "related_topics"}
_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]*)\)")
_CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EXTERNAL_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_MAP_PATH = "agent_context/MAP.yaml"
_USER_DOCS_ROOT = "docs/source"
_API_REFERENCE_ROOT = "docs/source/api_reference"
_GLOBAL_CONTEXT_PATHS = (
    "agent_context/conventions",
    ".agents/skills/project-dev-context",
    ".claude/skills/project-dev-context",
    ".github/copilot/project-dev-context.md",
)


def load_map(root: str | Path) -> dict[str, Any]:
    """Load the context registry.

    Args:
        root: Repository root containing ``agent_context/MAP.yaml``.

    Returns:
        Parsed registry mapping, before schema validation.
    """
    map_path = Path(root) / "agent_context/MAP.yaml"
    with map_path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{map_path} must contain a mapping")
    return data


def _safe_path(base: Path, value: str, label: str, errors: list[str]) -> Path | None:
    if not value.strip():
        errors.append(f"{label}: empty path is unsafe")
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        errors.append(f"{label}: unsafe relative path {value!r}")
        return None

    base_resolved = base.resolve()
    candidate = base / relative
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError:
        errors.append(f"{label}: path {value!r} escapes {base}")
        return None
    return candidate


def _string_list(
    owner: dict[str, Any],
    field: str,
    label: str,
    errors: list[str],
    *,
    nonempty: bool = False,
) -> list[str]:
    value = owner.get(field)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        errors.append(f"{label}.{field} must be a list of strings")
        return []
    if nonempty and not value:
        errors.append(f"{label}.{field} must not be empty")
    return value


def _markdown_targets(markdown_path: Path) -> list[str]:
    targets: list[str] = []
    for match in _LINK_PATTERN.finditer(markdown_path.read_text(encoding="utf-8")):
        target = match.group(1).strip()
        if target.startswith("<") and ">" in target:
            target = target[1 : target.index(">")]
        else:
            target = target.split(maxsplit=1)[0] if target else ""
        target = unquote(target.partition("#")[0].partition("?")[0])
        if target and not target.startswith("#") and not _EXTERNAL_SCHEME.match(target):
            targets.append(target)
    return targets


def _validate_markdown_links(
    repository_root: Path, context_root: Path, errors: list[str]
) -> None:
    repository_resolved = repository_root.resolve()
    for markdown_path in context_root.rglob("*.md"):
        for target in _markdown_targets(markdown_path):
            linked_path = (markdown_path.parent / target).resolve()
            try:
                linked_path.relative_to(repository_resolved)
            except ValueError:
                errors.append(
                    f"{markdown_path.relative_to(context_root)}: broken local Markdown "
                    f"link {target!r} escapes repository"
                )
                continue
            if not linked_path.exists():
                errors.append(
                    f"{markdown_path.relative_to(context_root)}: broken local Markdown "
                    f"link {target!r}"
                )


def _validate_topic_reachability(
    context_root: Path, registered_paths: list[Path], errors: list[str]
) -> None:
    context_resolved = context_root.resolve()
    pending = [path.resolve() for path in registered_paths if path.is_file()]
    reachable: set[Path] = set()
    while pending:
        markdown_path = pending.pop()
        if markdown_path in reachable:
            continue
        reachable.add(markdown_path)
        for target in _markdown_targets(markdown_path):
            linked_path = (markdown_path.parent / target).resolve()
            try:
                linked_path.relative_to(context_resolved)
            except ValueError:
                continue
            if linked_path.is_file() and linked_path.suffix.casefold() == ".md":
                pending.append(linked_path)

    topics_root = context_root / "topics"
    if not topics_root.exists():
        return
    for markdown_path in topics_root.rglob("*.md"):
        if markdown_path.resolve() not in reachable:
            errors.append(
                f"orphan topic Markdown: {markdown_path.relative_to(context_root)}"
            )


def _validate_user_docs(
    repository_root: Path, values: Sequence[str], label: str, errors: list[str]
) -> None:
    docs_source_resolved = (repository_root / _USER_DOCS_ROOT).resolve()
    api_reference_resolved = (repository_root / _API_REFERENCE_ROOT).resolve()
    for value in values:
        path = _safe_path(repository_root, value, f"{label}.user_docs", errors)
        if path is None:
            continue
        normalized = _normalize_repo_path(value)
        if normalized == _USER_DOCS_ROOT:
            errors.append(
                f"{label}.user_docs: {value!r} must reference a file or subdirectory under '{_USER_DOCS_ROOT}/'"
            )
            continue
        if not normalized.startswith(f"{_USER_DOCS_ROOT}/"):
            errors.append(
                f"{label}.user_docs: {value!r} must live under '{_USER_DOCS_ROOT}/'"
            )
            continue
        if normalized == _API_REFERENCE_ROOT or normalized.startswith(
            f"{_API_REFERENCE_ROOT}/"
        ):
            errors.append(
                f"{label}.user_docs: {value!r} must not reference '{_API_REFERENCE_ROOT}/'"
            )
            continue
        resolved = path.resolve()
        try:
            resolved.relative_to(docs_source_resolved)
        except ValueError:
            errors.append(f"{label}.user_docs: {value!r} escapes '{_USER_DOCS_ROOT}/'")
            continue
        if resolved == docs_source_resolved:
            errors.append(
                f"{label}.user_docs: {value!r} must reference a file or subdirectory under '{_USER_DOCS_ROOT}/'"
            )
            continue
        try:
            resolved.relative_to(api_reference_resolved)
        except ValueError:
            pass
        else:
            errors.append(
                f"{label}.user_docs: {value!r} must not reference '{_API_REFERENCE_ROOT}/'"
            )
            continue
        if not path.exists():
            errors.append(f"{label}.user_docs: {value!r} does not exist")


def validate_map(root: str | Path, data: dict[str, Any]) -> list[str]:
    """Check registry structure and local references without importing project code.

    Args:
        root: Repository root used to resolve paths.
        data: Parsed context registry.

    Returns:
        Validation errors; an empty list means structural checks passed.
    """
    repository_root = Path(root)
    context_root = repository_root / "agent_context"
    errors: list[str] = []

    if not isinstance(data, dict):
        return ["MAP.yaml must contain a mapping"]
    if type(data.get("version")) is not int or data["version"] != 1:
        errors.append("version must be 1")

    defaults = data.get("defaults")
    if not isinstance(defaults, dict):
        errors.append("defaults must be a mapping")
        defaults = {}
    if "contexts" in defaults:
        errors.append("defaults.contexts is replaced by defaults.write_contexts")
    write_contexts = _string_list(defaults, "write_contexts", "defaults", errors)
    for value in write_contexts:
        path = _safe_path(context_root, value, "defaults.write_contexts", errors)
        if path is not None and not path.is_file():
            errors.append(
                f"defaults.write_contexts: {value!r} does not exist as a file"
            )
        elif path is not None and path.suffix.casefold() != ".md":
            errors.append(f"defaults.write_contexts: {value!r} must be a Markdown file")

    topics = data.get("topics")
    if not isinstance(topics, list):
        errors.append("topics must be a list")
        topics = []

    topic_entries: list[dict[str, Any]] = []
    topic_ids: list[str] = []
    registered_paths: list[Path] = []
    for index, topic in enumerate(topics):
        label = f"topics[{index}]"
        if not isinstance(topic, dict):
            errors.append(f"{label} must be a mapping")
            continue
        topic_entries.append(topic)
        topic_id = topic.get("id")
        if isinstance(topic_id, str) and topic_id:
            label = topic_id
            topic_ids.append(topic_id)
        else:
            errors.append(f"{label}.id must be a non-empty string")

        missing = sorted(_REQUIRED_TOPIC_FIELDS - topic.keys())
        if missing:
            errors.append(f"{label}: missing required fields {missing}")
        for field in ("title", "status"):
            if not isinstance(topic.get(field), str) or not topic.get(field):
                errors.append(f"{label}.{field} must be a non-empty string")
        lists = {
            field: _string_list(
                topic,
                field,
                label,
                errors,
                nonempty=field in {"paths", "source_of_truth"},
            )
            for field in _LIST_FIELDS
        }
        watch_paths: list[str] = []
        if "watch_paths" in topic:
            watch_paths = _string_list(topic, "watch_paths", label, errors)
        user_docs: list[str] = []
        if "user_docs" in topic:
            user_docs = _string_list(topic, "user_docs", label, errors)

        for value in lists["paths"]:
            path = _safe_path(context_root, value, f"{label}.paths", errors)
            if path is not None:
                if not path.is_file():
                    errors.append(f"{label}.paths: {value!r} does not exist as a file")
                elif path.suffix.casefold() != ".md":
                    errors.append(f"{label}.paths: {value!r} must be a Markdown file")
                else:
                    registered_paths.append(path)
        for field, values in (
            ("source_of_truth", lists["source_of_truth"]),
            ("watch_paths", watch_paths),
        ):
            for value in values:
                path = _safe_path(repository_root, value, f"{label}.{field}", errors)
                if path is not None and not path.exists():
                    errors.append(f"{label}.{field}: {value!r} does not exist")
        _validate_user_docs(repository_root, user_docs, label, errors)

        status = topic.get("status")
        if status not in ("active", "deprecated"):
            errors.append(f"{label}: invalid status {status!r}")
        if status == "deprecated" and not isinstance(topic.get("replaced_by"), str):
            errors.append(f"{label}: deprecated topic requires replaced_by")

    seen: set[str] = set()
    for topic_id in topic_ids:
        if topic_id in seen:
            errors.append(f"duplicate topic id: {topic_id}")
        seen.add(topic_id)

    by_id = {
        topic.get("id"): topic
        for topic in topic_entries
        if isinstance(topic.get("id"), str)
    }
    for topic in topic_entries:
        topic_id = topic.get("id", "<missing-id>")
        related_topics = topic.get("related_topics", [])
        if isinstance(related_topics, list):
            for related_id in related_topics:
                if isinstance(related_id, str) and related_id not in by_id:
                    errors.append(f"{topic_id}: unknown related topic {related_id!r}")
        if topic.get("status") == "deprecated":
            replacement = topic.get("replaced_by")
            if not isinstance(replacement, str):
                continue
            replacement_topic = by_id.get(replacement)
            if (
                replacement_topic is not None
                and replacement_topic.get("status") != "active"
            ):
                errors.append(
                    f"{topic_id}: replaced_by must reference an active topic, got {replacement!r}"
                )
            elif replacement_topic is None:
                errors.append(
                    f"{topic_id}: replaced_by references unknown topic {replacement!r}"
                )

    _validate_markdown_links(repository_root, context_root, errors)
    _validate_topic_reachability(context_root, registered_paths, errors)
    return errors


def _phrase_matches(query: str, phrase: str) -> bool:
    normalized_phrase = phrase.strip().casefold()
    if not normalized_phrase:
        return False
    if _CJK_PATTERN.search(normalized_phrase):
        return normalized_phrase in query
    pattern = rf"(?<![a-z0-9_]){re.escape(normalized_phrase)}(?![a-z0-9_])"
    return re.search(pattern, query) is not None


def _id_matches(query: str, topic_id: str) -> bool:
    pattern = rf"(?<![a-z0-9_-]){re.escape(topic_id.casefold())}(?![a-z0-9_-])"
    return re.search(pattern, query) is not None


def route_topics(data: dict[str, Any], query: str) -> list[str]:
    """Route a query by id, alias, then keyword, preserving equal-best matches.

    Alias and keyword candidates are scored by the lengths of all distinct
    matching phrases, longest first. Comparing those tuples prefers a more
    specific phrase, then uses additional qualifying phrases to break a tie.

    Args:
        data: Context registry.
        query: Natural-language request or explicit topic id.

    Returns:
        Best-matching topic ids in registry order, including unresolved ties.
    """
    topics = [topic for topic in data.get("topics", []) if isinstance(topic, dict)]
    normalized_query = query.strip().casefold()
    id_matches = [
        topic["id"]
        for topic in topics
        if isinstance(topic.get("id"), str)
        and _id_matches(normalized_query, topic["id"])
    ]
    if id_matches:
        return id_matches

    for field in ("aliases", "keywords"):
        candidates: list[tuple[str, tuple[int, ...]]] = []
        for topic in topics:
            phrases = topic.get(field, [])
            if not isinstance(phrases, list) or not isinstance(topic.get("id"), str):
                continue
            matched = {
                phrase.strip().casefold()
                for phrase in phrases
                if isinstance(phrase, str) and _phrase_matches(normalized_query, phrase)
            }
            if matched:
                score = tuple(sorted((len(phrase) for phrase in matched), reverse=True))
                candidates.append((topic["id"], score))
        if candidates:
            best_score = max(score for _, score in candidates)
            return [topic_id for topic_id, score in candidates if score == best_score]
    return []


def _normalize_repo_path(value: str) -> str:
    normalized = posixpath.normpath(value.replace("\\", "/"))
    return normalized.removeprefix("./").rstrip("/")


def _path_matches(changed_path: str, mapped_path: str) -> bool:
    changed = _normalize_repo_path(changed_path)
    mapped = _normalize_repo_path(mapped_path)
    return bool(mapped) and (changed == mapped or changed.startswith(f"{mapped}/"))


def affected_topics(
    data: dict[str, Any],
    paths: Sequence[str],
    *,
    previous_data: dict[str, Any] | None = None,
) -> list[str]:
    """Identify topics to review after source or context changes.

    Args:
        data: Context registry with source and optional watch paths.
        paths: Changed repository-relative paths, including deleted paths.
        previous_data: Baseline map for entry-level comparison and old source
            scopes. Without a baseline, a MAP change selects all active topics.

    Returns:
        Candidate topic ids in registry order; this does not prove stale prose.
    """
    return list(_affected_reasons(data, paths, previous_data=previous_data))


def affected_user_docs(
    data: dict[str, Any],
    paths: Sequence[str],
    *,
    previous_data: dict[str, Any] | None = None,
) -> list[str]:
    """Collect mapped Sphinx user documentation paths for affected topics.

    Args:
        data: Context registry with topic mappings and optional ``user_docs``.
        paths: Changed repository-relative paths, including deleted paths.
        previous_data: Baseline map for entry-level comparison and old scopes.

    Returns:
        Deduplicated repository-relative ``user_docs`` paths from current
        definitions of affected topics, preserving registry order.
    """
    current = _topics_by_id(data)
    docs: list[str] = []
    for topic_id in affected_topics(data, paths, previous_data=previous_data):
        topic = current.get(topic_id, {})
        raw_docs = topic.get("user_docs", [])
        if isinstance(raw_docs, list):
            docs.extend(doc for doc in raw_docs if isinstance(doc, str))
    return list(dict.fromkeys(docs))


def _topics_by_id(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        topic["id"]: topic
        for topic in data.get("topics", [])
        if isinstance(topic, dict) and isinstance(topic.get("id"), str)
    }


def _affected_reasons(
    data: dict[str, Any],
    paths: Sequence[str],
    *,
    previous_data: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    current = _topics_by_id(data)
    previous = _topics_by_id(previous_data or {})
    changed_paths = list(dict.fromkeys(_normalize_repo_path(path) for path in paths))
    global_reasons = [
        f"global context rules: {path}"
        for path in changed_paths
        if any(_path_matches(path, scope) for scope in _GLOBAL_CONTEXT_PATHS)
    ]
    map_changed = _MAP_PATH in changed_paths
    if map_changed:
        if previous_data is None:
            global_reasons.append("MAP changed; no baseline available (use --base REF)")
        elif {key: value for key, value in data.items() if key != "topics"} != {
            key: value for key, value in previous_data.items() if key != "topics"
        }:
            global_reasons.append("MAP global settings changed")

    affected: dict[str, list[str]] = {}
    for topic_id in dict.fromkeys([*current, *previous]):
        topic = current.get(topic_id, previous.get(topic_id, {}))
        reasons = list(global_reasons) if topic.get("status") == "active" else []
        if map_changed and previous_data is not None:
            if current.get(topic_id) != previous.get(topic_id):
                change = (
                    "added"
                    if topic_id not in previous
                    else "removed" if topic_id not in current else "updated"
                )
                reasons.append(f"MAP entry {change}: {topic_id}")
        versions = [("", current.get(topic_id, {}))]
        if previous.get(topic_id) != current.get(topic_id):
            versions.append(("previous ", previous.get(topic_id, {})))
        seen_scopes: set[tuple[str, str]] = set()
        for prefix, version in versions:
            scopes = [
                (field, scope)
                for field in ("source_of_truth", "watch_paths", "user_docs")
                for scope in version.get(field, [])
                if isinstance(scope, str)
            ]
            scopes.extend(
                ("context", f"agent_context/{posixpath.dirname(path)}")
                for path in version.get("paths", [])
                if isinstance(path, str) and posixpath.dirname(path)
            )
            scopes = [
                scope for scope in dict.fromkeys(scopes) if scope not in seen_scopes
            ]
            seen_scopes.update(scopes)
            for path in changed_paths:
                for field, scope in scopes:
                    if _path_matches(path, scope):
                        reasons.append(f"{path} matches {prefix}{field}: {scope}")
        if reasons:
            affected[topic_id] = list(dict.fromkeys(reasons))
    return affected


def _git_merge_base(root: Path, base: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "merge-base", base, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_text(root: Path, revision: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "show", f"{revision}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _git_context_files(root: Path, revision: str) -> list[str]:
    return (
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-tree",
                "-r",
                "--name-only",
                "-z",
                revision,
                "--",
                "agent_context",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.rstrip("\0")
        .split("\0")
    )


def _git_map(root: Path, revision: str) -> dict[str, Any] | None:
    if _MAP_PATH not in _git_context_files(root, revision):
        return None
    data = yaml.safe_load(_git_text(root, revision, _MAP_PATH))
    if not isinstance(data, dict):
        raise ValueError(f"{revision}:{_MAP_PATH} must contain a mapping")
    return data


def _git_changed_paths(root: Path, merge_base: str) -> list[str]:
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            merge_base,
            "--",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    untracked = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return list(
        dict.fromkeys(
            [
                path
                for output in (diff.stdout, untracked.stdout)
                for path in output.split("\0")
                if path
            ]
        )
    )


def _print_stats(
    root: Path,
    data: dict[str, Any],
    revision: str | None,
    previous_data: dict[str, Any] | None,
) -> None:
    current_text = {
        str(path.relative_to(root)): path.read_text(encoding="utf-8")
        for path in (root / "agent_context").rglob("*.md")
    }
    previous_text = (
        {
            path: _git_text(root, revision, path)
            for path in _git_context_files(root, revision)
            if path.endswith(".md")
        }
        if revision
        else {}
    )

    def count(texts: dict[str, str], metric: str) -> int:
        if metric == "files":
            return len(texts)
        if metric == "lines":
            return sum(len(text.splitlines()) for text in texts.values())
        return sum(len(text.split()) for text in texts.values())

    def value(current: int, previous: int) -> str:
        return f"{current} ({current - previous:+d})" if revision else str(current)

    print("Whitespace words (not tokens); overview sizes are advisory, not a CI gate.")
    if revision:
        print(f"Baseline: merge base {revision}")
    for metric in ("files", "lines", "words"):
        print(
            f"Total Markdown {metric}: {value(count(current_text, metric), count(previous_text, metric))}"
        )
    overview_paths = dict.fromkeys(
        f"agent_context/{path}"
        for registry in (data, previous_data or {})
        for topic in _topics_by_id(registry).values()
        for path in topic.get("paths", [])
    )
    print("Overview words (delta) | path")
    for path in sorted(
        overview_paths,
        key=lambda path: (-len(current_text.get(path, "").split()), path),
    ):
        current = len(current_text.get(path, "").split())
        previous = len(previous_text.get(path, "").split())
        flags = []
        if current > 1200:
            flags.append("over 1200 words")
        if (
            revision
            and previous
            and current - previous >= 100
            and current > previous * 1.25
        ):
            flags.append("growth over 25% and at least 100 words")
        suffix = f" [REVIEW: {', '.join(flags)}]" if flags else ""
        print(f"{value(current, previous)} | {path}{suffix}")


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="validate MAP.yaml and local Markdown links")
    stats_parser = subparsers.add_parser(
        "stats", help="report context size and advisory overview growth"
    )
    stats_parser.add_argument(
        "--base", help="compare sizes with the merge base of a Git ref"
    )

    route_parser = subparsers.add_parser("route", help="route a context query")
    route_parser.add_argument("query", nargs="+", help="query text")

    affected_parser = subparsers.add_parser(
        "affected", help="list topics affected by repository paths"
    )
    affected_parser.add_argument("paths", nargs="*", help="changed repository paths")
    affected_parser.add_argument(
        "--base",
        help="include tracked changes and untracked files relative to a Git ref",
    )
    affected_parser.add_argument(
        "--explain",
        action="store_true",
        help="show matching paths, impact reasons, and mapped user_docs",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, root: str | Path | None = None) -> int:
    """Run the agent-context maintenance command-line interface.

    Args:
        argv: CLI arguments, or ``None`` to use the process arguments.
        root: Repository override, or ``None`` to use this script's repository.

    Returns:
        Zero for success, one for failed checks/no route, or two for input errors.
    """
    args = _parser().parse_args(argv)
    repository_root = Path(root) if root is not None else _repository_root()
    try:
        data = load_map(repository_root)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"failed to load context map: {error}", file=sys.stderr)
        return 2

    if args.command == "check":
        errors = validate_map(repository_root, data)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("agent context map: ok")
        return 0

    if args.command == "route":
        topic_ids = route_topics(data, " ".join(args.query))
        if not topic_ids:
            print("no matching topic")
            return 1
        if len(topic_ids) > 1:
            print(f"ambiguous match: {', '.join(topic_ids)}")
        topics_by_id = {topic.get("id"): topic for topic in data.get("topics", [])}
        for topic_id in topic_ids:
            paths = topics_by_id[topic_id].get("paths", [])
            print(f"{topic_id}: {', '.join(paths)}")
        return 0

    if args.command == "affected" and not args.paths and not args.base:
        print("affected requires PATH... and/or --base REF", file=sys.stderr)
        return 2
    changed_paths = list(args.paths) if args.command == "affected" else []
    revision = None
    previous_data = None
    try:
        if args.base:
            revision = _git_merge_base(repository_root, args.base)
            previous_data = _git_map(repository_root, revision)
            if args.command == "affected":
                changed_paths.extend(_git_changed_paths(repository_root, revision))
        if args.command == "stats":
            _print_stats(repository_root, data, revision, previous_data)
            return 0
    except (
        subprocess.CalledProcessError,
        OSError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError) and error.stderr
            else str(error)
        )
        print(f"failed to inspect Git/context data: {detail}", file=sys.stderr)
        return 2
    reasons = _affected_reasons(data, changed_paths, previous_data=previous_data)
    if not reasons:
        print("no affected topics")
    else:
        current_topics = _topics_by_id(data)
        shared = (
            set.intersection(*(set(matches) for matches in reasons.values()))
            if args.explain and len(reasons) > 1
            else set()
        )
        if shared:
            print("Shared reasons (apply to every topic below):")
            for reason in next(iter(reasons.values())):
                if reason in shared:
                    print(f"  - {reason}")
        for topic_id, matches in reasons.items():
            print(topic_id)
            if args.explain:
                for reason in matches:
                    if reason not in shared:
                        print(f"  - {reason}")
                raw_user_docs = current_topics.get(topic_id, {}).get("user_docs", [])
                user_docs = (
                    [doc for doc in raw_user_docs if isinstance(doc, str)]
                    if isinstance(raw_user_docs, list)
                    else []
                )
                if user_docs:
                    print(f"  - user_docs: {', '.join(user_docs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
