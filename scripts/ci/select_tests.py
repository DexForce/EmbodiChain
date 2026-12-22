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

"""Build a conservative, explainable pytest plan from a repository diff.

The selector deliberately works without importing EmbodiChain.  CI can run it
on a small Python installation before starting the CUDA container.  Static
rules and the AST graph provide the first line of impact analysis; callers may
add coverage-derived selectors to the same plan in a later stage.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import tomllib

__all__ = [
    "ChangedPath",
    "ImportGraph",
    "TestPlan",
    "build_plan",
    "collect_changed_paths",
    "load_manifest",
    "main",
]

PLAN_VERSION = 1
DEFAULT_MANIFEST = ".ci/test-impact.toml"
DEFAULT_MAP = "agent_context/MAP.yaml"
TEST_ROOT = "tests"
_GLOB_CHARS = "*?["
_EXTENSION_SOURCE_ROOT = Path("extensions/src")
_SOURCE_ROOTS = ("embodichain", _EXTENSION_SOURCE_ROOT, "scripts", "examples", "tests")
_DOC_PATTERNS = (
    "docs/**",
    "docs/scripts/**",
    "tests/docs/**",
    "design/**",
    "agent_context/topics/**",
    "agent_context/conventions/**",
    "README.md",
    "**/README.md",
    "AGENTS.md",
    "CONTRIBUTORS.md",
    "CONTRIBUTING.md",
    "assets/imgs/**",
    "assets/*.svg",
    "assets/*.png",
    ".gitignore",
)
_SPHINX_DOC_PATTERNS = (
    "docs/**",
    "docs/scripts/**",
    "tests/docs/**",
    "README.md",
    "assets/imgs/**",
    "assets/*.svg",
    "assets/*.png",
)
_HIGH_RISK_TOKENS = (
    "register_env",
    "entry_points",
    "PhysicsBackend",
)
_HIGH_RISK_INITS = frozenset(
    {
        "embodichain/__init__.py",
        "extensions/src/embodichain/extensions/__init__.py",
        "extensions/src/embodichain/extensions/tasks/__init__.py",
        "embodichain/lab/sim/__init__.py",
        "embodichain/lab/gym/envs/__init__.py",
    }
)
_LOCAL_TEST_ASSET_DIRS = frozenset({"fixtures", "data"})
_LANES = ("docs", "fast", "sim", "distributed", "gpu")
_RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


def _is_test_file(path: Path) -> bool:
    return path.name.startswith("test_") or path.name.endswith("_test.py")


@dataclass(frozen=True)
class ChangedPath:
    """One path changed between the PR base and head revisions."""

    path: str
    status: str = "M"
    old_path: str | None = None

    @property
    def paths(self) -> tuple[str, ...]:
        """Return both old and new names, preserving rename impact."""
        if self.old_path and self.old_path != self.path:
            return (self.old_path, self.path)
        return (self.path,)


@dataclass
class TestPlan:
    """Serializable test selection and its audit information."""

    mode: str
    risk: str
    base_sha: str | None
    head_sha: str | None
    changed: list[dict[str, Any]] = field(default_factory=list)
    selectors: list[str] = field(default_factory=list)
    lanes: dict[str, list[str]] = field(default_factory=dict)
    slow_lanes: dict[str, list[str]] = field(default_factory=dict)
    reasons: dict[str, list[str]] = field(default_factory=dict)
    resource_hints: list[str] = field(default_factory=list)
    install: dict[str, bool] = field(default_factory=dict)
    topics: list[str] = field(default_factory=list)
    fallback_reason: str | None = None
    graph_warnings: list[str] = field(default_factory=list)
    deferred_gpu: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON representation consumed by CI runners."""
        return {
            "version": PLAN_VERSION,
            "mode": self.mode,
            "risk": self.risk,
            "base_sha": self.base_sha,
            "head_sha": self.head_sha,
            "changed": self.changed,
            "selectors": self.selectors,
            "lanes": self.lanes,
            "slow_lanes": self.slow_lanes,
            "reasons": self.reasons,
            "resource_hints": self.resource_hints,
            "install": self.install,
            "topics": self.topics,
            "fallback_reason": self.fallback_reason,
            "graph_warnings": self.graph_warnings,
            "deferred_gpu": self.deferred_gpu,
        }


def _normalize_path(value: str) -> str:
    """Normalize a repository path to a safe POSIX spelling."""
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or ".." in Path(normalized).parts:
        raise ValueError(f"unsafe repository path: {value!r}")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    while "//" in normalized:
        normalized = normalized.replace("//", "/")
    if not normalized:
        raise ValueError(f"unsafe repository path: {value!r}")
    return normalized


def path_matches(path: str, pattern: str) -> bool:
    """Match a repository path against a file, directory, or glob pattern."""
    path = _normalize_path(path)
    pattern = _normalize_path(pattern)
    if pattern.endswith("/**") and "**" not in pattern[:-3]:
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(f"{prefix}/")
    if pattern.endswith("/"):
        prefix = pattern.rstrip("/")
        return path == prefix or path.startswith(f"{prefix}/")
    if "**" not in pattern:
        path_parts = path.split("/")
        pattern_parts = pattern.split("/")
        return len(path_parts) == len(pattern_parts) and all(
            fnmatch.fnmatchcase(path_part, pattern_part)
            for path_part, pattern_part in zip(path_parts, pattern_parts)
        )
    return fnmatch.fnmatchcase(path, pattern)


def _patterns_match(path: str, patterns: Iterable[str]) -> bool:
    return any(path_matches(path, pattern) for pattern in patterns)


def _git_output(root: Path, args: Sequence[str]) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def collect_changed_paths(
    root: str | Path,
    base: str,
    head: str = "HEAD",
) -> list[ChangedPath]:
    """Collect changed paths using git's rename-aware NUL format.

    Args:
        root: Repository root.
        base: Base revision or merge-base revision.
        head: Head revision, defaulting to ``HEAD``.

    Returns:
        Changed paths in git's reported order.

    Raises:
        RuntimeError: If git cannot resolve either revision.
    """
    try:
        output = _git_output(
            Path(root),
            ["diff", "--name-status", "--find-renames", "-z", base, head, "--"],
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if error.stderr else "unknown git error"
        raise RuntimeError(f"cannot compute diff {base}..{head}: {detail}") from error

    tokens = [token for token in output.split("\0") if token]
    changed: list[ChangedPath] = []
    index = 0
    while index < len(tokens):
        status = tokens[index]
        index += 1
        if status[:1] in {"R", "C"}:
            if index + 1 >= len(tokens):
                raise RuntimeError("malformed rename entry in git diff")
            old_path, new_path = tokens[index], tokens[index + 1]
            index += 2
            changed.append(
                ChangedPath(
                    path=_normalize_path(new_path),
                    old_path=_normalize_path(old_path),
                    status=status[:1],
                )
            )
            continue
        if index >= len(tokens):
            raise RuntimeError("malformed entry in git diff")
        changed.append(
            ChangedPath(path=_normalize_path(tokens[index]), status=status[:1] or "M")
        )
        index += 1
    return changed


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate the CI impact manifest."""
    manifest_path = Path(path)
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"cannot read impact manifest {manifest_path}: {error}"
        ) from error
    if data.get("version") != PLAN_VERSION:
        raise RuntimeError(
            f"unsupported impact manifest version: {data.get('version')!r}"
        )
    if not isinstance(data.get("rules", []), list):
        raise RuntimeError("impact manifest 'rules' must be an array of tables")
    if not isinstance(data.get("topics", {}), dict):
        raise RuntimeError("impact manifest 'topics' must be a table")
    for key in ("slow_tests_if", "gpu_tests_if"):
        mapping = data.get(key, {})
        if not isinstance(mapping, dict):
            raise RuntimeError(f"impact manifest {key!r} must be a table")
        for selector, patterns in mapping.items():
            if not _is_test_path(_normalize_path(selector)) or not selector.endswith(
                ".py"
            ):
                raise RuntimeError(f"expected a test file under tests/: {selector!r}")
            if (
                not isinstance(patterns, list)
                or not patterns
                or not all(isinstance(pattern, str) and pattern for pattern in patterns)
            ):
                raise RuntimeError(f"test {selector!r} requires source path patterns")
    for field_name in ("always", "full_pr_if"):
        value = data.get(field_name, [])
        if not isinstance(value, list) or any(
            not isinstance(item, str) for item in value
        ):
            raise RuntimeError(
                f"impact manifest '{field_name}' must be an array of strings"
            )
    depth = data.get("reverse_import_depth", 4)
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise RuntimeError(
            "impact manifest 'reverse_import_depth' must be a positive integer"
        )
    for index, rule in enumerate(data.get("rules", [])):
        if not isinstance(rule, dict):
            raise RuntimeError(f"impact rule {index} must be a table")
        for field_name in ("paths", "tests", "contracts", "resource_hints"):
            value = rule.get(field_name, [])
            if not isinstance(value, list) or any(
                not isinstance(item, str) for item in value
            ):
                raise RuntimeError(
                    f"impact rule {index} '{field_name}' must be an array of strings"
                )
        if not rule.get("paths"):
            raise RuntimeError(f"impact rule {index} is missing path patterns")
        mode = rule.get("mode", "partial")
        if not isinstance(mode, str) or mode not in {"partial", "full-pr", "full"}:
            raise RuntimeError(f"impact rule {index} has an unsupported mode: {mode!r}")
        if mode == "partial" and not (rule.get("tests") or rule.get("contracts")):
            raise RuntimeError(f"partial impact rule {index} is missing test selectors")
        rule_risk = rule.get("risk", "medium")
        if not isinstance(rule_risk, str) or rule_risk not in _RISK_ORDER:
            raise RuntimeError(f"impact rule {index} has an unsupported risk")
    for topic_id, topic in data.get("topics", {}).items():
        if not isinstance(topic, dict):
            raise RuntimeError(f"impact topic {topic_id!r} must be a table")
        for field_name in ("tests", "contracts", "resource_hints"):
            value = topic.get(field_name, [])
            if not isinstance(value, list) or any(
                not isinstance(item, str) for item in value
            ):
                raise RuntimeError(
                    f"impact topic {topic_id!r} '{field_name}' must be an array of strings"
                )
    return data


def _load_map(path: Path) -> dict[str, Any]:
    """Load MAP.yaml when PyYAML is available; absence is a warning upstream."""
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _map_topics(
    map_data: Mapping[str, Any], changed: Sequence[ChangedPath]
) -> list[str]:
    topics = map_data.get("topics", [])
    if not isinstance(topics, list):
        return []
    result: list[str] = []
    for topic in topics:
        if not isinstance(topic, Mapping) or not isinstance(topic.get("id"), str):
            continue
        mapped: list[str] = []
        for field in ("source_of_truth", "watch_paths"):
            values = topic.get(field, [])
            if isinstance(values, list):
                mapped.extend(value for value in values if isinstance(value, str))
        if any(
            _patterns_match(path, mapped) for change in changed for path in change.paths
        ):
            result.append(topic["id"])
    return result


def _topic_related(map_data: Mapping[str, Any], topic_ids: Sequence[str]) -> list[str]:
    by_id = {
        topic.get("id"): topic
        for topic in map_data.get("topics", [])
        if isinstance(topic, Mapping) and isinstance(topic.get("id"), str)
    }
    related: list[str] = []
    for topic_id in topic_ids:
        topic = by_id.get(topic_id, {})
        values = topic.get("related_topics", []) if isinstance(topic, Mapping) else []
        if isinstance(values, list):
            related.extend(value for value in values if isinstance(value, str))
    return list(dict.fromkeys(related))


def _module_name(path: Path, root: Path) -> tuple[str, bool] | None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return None
    if relative.suffix != ".py":
        return None
    if relative.is_relative_to(_EXTENSION_SOURCE_ROOT):
        relative = relative.relative_to(_EXTENSION_SOURCE_ROOT)
    parts = list(relative.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def _discover_modules(root: Path) -> tuple[dict[str, Path], dict[str, bool]]:
    modules: dict[str, Path] = {}
    package_modules: dict[str, bool] = {}
    for source_root in _SOURCE_ROOTS:
        directory = root / source_root
        if not directory.exists():
            continue
        for path in directory.rglob("*.py"):
            if any(part in {"__pycache__", ".venv"} for part in path.parts):
                continue
            result = _module_name(path, root)
            if result is None:
                continue
            name, is_package = result
            if name:
                modules[name] = path
                package_modules[name] = is_package
    return modules, package_modules


def _resolve_import(
    imported: str,
    modules: Mapping[str, Path],
) -> set[str]:
    """Resolve an import to the longest known module and package prefixes."""
    candidates: set[str] = set()
    pieces = imported.split(".") if imported else []
    for end in range(len(pieces), 0, -1):
        candidate = ".".join(pieces[:end])
        if candidate in modules:
            candidates.add(candidate)
            break
    return candidates


def _relative_module(
    current: str,
    level: int,
    module: str | None,
    *,
    current_is_package: bool,
) -> str:
    current_parts = current.split(".") if current else []
    package_parts = current_parts if current_is_package else current_parts[:-1]
    if level <= 1:
        base = package_parts
    else:
        base = package_parts[: max(0, len(package_parts) - level + 1)]
    suffix = module.split(".") if module else []
    return ".".join((*base, *suffix))


def _literal_imports(
    tree: ast.AST,
    current: str,
    *,
    current_is_package: bool,
    top_level_only: bool = False,
) -> set[str]:
    imports: set[str] = set()
    if top_level_only and isinstance(tree, ast.Module):
        # For conftest.py files, ignore lazy imports tucked inside fixture or
        # hook function bodies (e.g., SimulationManager in tests/conftest.py)
        # so unrelated leaf modules do not trigger repo-wide full-pr runs.
        nodes: list[ast.AST] = []
        stack: list[ast.AST] = list(tree.body)
        while stack:
            node = stack.pop()
            nodes.append(node)
            if isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                for child in ast.iter_child_nodes(node):
                    if not isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    ):
                        stack.append(child)
    else:
        nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = (
                _relative_module(
                    current,
                    node.level,
                    node.module,
                    current_is_package=current_is_package,
                )
                if node.level
                else (node.module or "")
            )
            if module:
                imports.add(module)
                imports.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr != "import_module" or not node.args:
                continue
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                imports.add(argument.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in {"__import__", "import_module"} or not node.args:
                continue
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                imports.add(argument.value)
    return imports


class ImportGraph:
    """A lightweight repository-local reverse import graph."""

    def __init__(
        self,
        root: str | Path,
        modules: Mapping[str, Path],
        reverse: Mapping[str, set[str]],
        warnings: Sequence[str] = (),
    ) -> None:
        self.root = Path(root)
        self.modules = dict(modules)
        self.reverse = {key: set(value) for key, value in reverse.items()}
        self.warnings = list(warnings)

    @classmethod
    def build(cls, root: str | Path) -> "ImportGraph":
        """Build a graph without importing project modules."""
        repository_root = Path(root)
        modules, package_modules = _discover_modules(repository_root)
        reverse: dict[str, set[str]] = defaultdict(set)
        warnings: list[str] = []
        for name, path in modules.items():
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except (OSError, SyntaxError, UnicodeError) as error:
                warnings.append(f"cannot parse {path}: {error}")
                continue
            for imported in _literal_imports(
                tree,
                name,
                current_is_package=package_modules[name],
                top_level_only=path.name == "conftest.py",
            ):
                for target in _resolve_import(imported, modules):
                    reverse[target].add(name)
        return cls(repository_root, modules, reverse, warnings)

    def impacted_test_paths(
        self,
        changed: Sequence[ChangedPath],
        *,
        max_depth: int = 4,
    ) -> set[str]:
        """Return nearby test modules that transitively import changed modules.

        Import graphs in framework packages can fan out through a package
        initializer and make every test appear related to a leaf helper.  A
        bounded walk keeps the static hint useful; explicit manifest rules and
        topic contracts remain authoritative for deeper integration coverage.
        """
        if max_depth < 1:
            raise ValueError("max_depth must be positive")
        targets: set[str] = set()
        for change in changed:
            for path_value in change.paths:
                path = self.root / path_value
                result = _module_name(path, self.root)
                if result is not None:
                    targets.add(result[0])
        impacted_modules: set[str] = set(targets)
        queue: deque[tuple[str, int]] = deque((target, 0) for target in targets)
        while queue:
            target, depth = queue.popleft()
            for importer in self.reverse.get(target, ()):
                if importer not in impacted_modules:
                    impacted_modules.add(importer)
                    if depth + 1 < max_depth:
                        queue.append((importer, depth + 1))
        result: set[str] = set()
        for module in impacted_modules:
            path = self.modules.get(module)
            if path is None or not module.startswith("tests"):
                continue
            if path.name != "conftest.py" and not _is_test_file(path):
                continue
            result.add(path.relative_to(self.root).as_posix())
        return result


def _as_strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _rule_matches(rule: Mapping[str, Any], changed: Sequence[ChangedPath]) -> bool:
    patterns = _as_strings(rule.get("paths"))
    return any(
        _patterns_match(path, patterns) for change in changed for path in change.paths
    )


def _expand_selector(root: Path, selector: str) -> list[str]:
    """Validate a manifest selector and return paths pytest can consume.

    ``pytest`` does not consistently expand shell globs when it receives an
    argv list.  Expand file and recursive directory globs here so every
    selector in the serialized plan is an actual path.
    """
    normalized = _normalize_path(selector)
    if normalized == TEST_ROOT:
        return [normalized]
    candidate = root / normalized
    if candidate.exists():
        return [normalized]
    if not any(char in normalized for char in _GLOB_CHARS):
        return []

    if normalized.endswith("/**"):
        prefix = normalized[:-3].rstrip("/")
        directory = root / prefix
        if directory.is_dir():
            matches = [
                path.relative_to(root).as_posix()
                for path in directory.rglob("*.py")
                if _is_test_file(path)
            ]
            if matches:
                return sorted(dict.fromkeys(matches))
            return []

    matches: list[str] = []
    for path in (root / TEST_ROOT).rglob("*.py"):
        if not _is_test_file(path):
            continue
        relative = path.relative_to(root).as_posix()
        if fnmatch.fnmatchcase(relative, normalized) or path_matches(
            relative, normalized
        ):
            matches.append(relative)
    return sorted(dict.fromkeys(matches))


def _add_selector(
    selectors: set[str],
    reasons: dict[str, set[str]],
    root: Path,
    selector: str,
    reason: str,
    *,
    selector_hints: dict[str, set[str]] | None = None,
    resource_hints: Iterable[str] = (),
) -> bool:
    expanded = _expand_selector(root, selector)
    if not expanded:
        return False
    for value in expanded:
        selectors.add(value)
        reasons.setdefault(value, set()).add(reason)
        if selector_hints is not None:
            selector_hints.setdefault(value, set()).update(resource_hints)
    return True


def _is_doc_path(path: str) -> bool:
    return _patterns_match(path, _DOC_PATTERNS)


def _is_sphinx_doc_path(path: str) -> bool:
    return _patterns_match(path, _SPHINX_DOC_PATTERNS)


def _is_test_path(path: str) -> bool:
    return path == TEST_ROOT or path.startswith(f"{TEST_ROOT}/")


def _local_test_asset_scope(root: Path, path: str) -> str | None:
    """Return an enclosing domain test directory for a local fixtures/data asset.

    Top-level ``tests/fixtures/**`` or ``tests/assets/**`` can have arbitrary
    cross-suite consumers and therefore remain global-risk.  Non-Python files
    inside a domain-local ``fixtures/`` or ``data/`` subdirectory (e.g.,
    ``tests/lab/expansion/fixtures/validated_grasps.yaml``) scope safely to
    that enclosing domain test directory when it contains test modules.
    """
    parts = Path(_normalize_path(path)).parts
    for index in range(2, len(parts) - 1):
        if parts[index] in _LOCAL_TEST_ASSET_DIRS:
            owner = Path(*parts[:index])
            owner_dir = root / owner
            if owner_dir.is_dir() and any(
                _is_test_file(candidate) for candidate in owner_dir.rglob("*.py")
            ):
                return f"{owner.as_posix()}/**"
    return None


def _is_global_path(path: str, manifest: Mapping[str, Any]) -> bool:
    return _patterns_match(path, _as_strings(manifest.get("full_pr_if")))


def _is_risk_scanned_source_path(path: str) -> bool:
    normalized = _normalize_path(path)
    if (
        _is_doc_path(normalized)
        or _is_test_path(normalized)
        or normalized.startswith(("examples/", "scripts/", "tools/"))
    ):
        return False
    return normalized.endswith(".py")


def _content_risk_details(
    changed: Sequence[ChangedPath], diff_text: str | None = None
) -> tuple[str, list[str]]:
    """Raise risk for changed source code with global registration/lifecycle tokens."""
    risk = "low"
    reasons: list[str] = []
    if diff_text:
        current_file: str | None = None
        matched_tokens: set[str] = set()
        for line in diff_text.splitlines():
            if line.startswith("+++ "):
                target = line[4:].strip()
                if target.startswith("b/"):
                    target = target[2:]
                current_file = None if target == "/dev/null" else target
                continue
            if not line.startswith("+") or line.startswith("+++"):
                continue
            if current_file is not None and not _is_risk_scanned_source_path(
                current_file
            ):
                continue
            added = line[1:].strip()
            if not added or added.startswith("#"):
                continue
            for token in _HIGH_RISK_TOKENS:
                if token in added:
                    matched_tokens.add(token)
        if matched_tokens:
            risk = "high"
            reasons.append(f"high-risk tokens ({', '.join(sorted(matched_tokens))})")
    # Top-level/catalog package entry points affect global discovery and imports.
    matched_inits: list[str] = []
    for change in changed:
        for path_value in change.paths:
            path = _normalize_path(path_value)
            if path in _HIGH_RISK_INITS:
                matched_inits.append(path)
    if matched_inits:
        risk = "high"
        reasons.append(
            f"core package initializer ({', '.join(sorted(dict.fromkeys(matched_inits)))})"
        )
    return risk, reasons


def _content_risk(changed: Sequence[ChangedPath], diff_text: str | None = None) -> str:
    """Raise risk for changed code with global registration/lifecycle tokens."""
    risk, _ = _content_risk_details(changed, diff_text)
    return risk


def _max_risk(*values: str) -> str:
    normalized = [value if value in _RISK_ORDER else "high" for value in values]
    return max(normalized, key=lambda value: _RISK_ORDER[value])


def _contains_gpu_token(value: str) -> bool:
    lowered = value.lower()
    return "cuda" in lowered or "gpu" in lowered


def _tree_has_simulation_manager(tree: ast.AST) -> bool:
    """Return whether a test AST imports or calls SimulationManager."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == "SimulationManager" for alias in node.names):
                return True
        elif isinstance(node, ast.Name) and node.id == "SimulationManager":
            return True
        elif isinstance(node, ast.Attribute) and node.attr == "SimulationManager":
            return True
    return False


def _node_param_markers_and_gpu(
    decorator: ast.AST,
) -> tuple[set[str], set[str], bool]:
    """Return ``(direct_markers, param_markers, has_gpu_param)`` for a decorator."""
    direct_markers: set[str] = set()
    param_markers: set[str] = set()
    has_gpu_param = False
    is_parametrize = (
        isinstance(decorator, ast.Call)
        and _marker_name(decorator.func) == "parametrize"
    )
    if is_parametrize:
        for node in ast.walk(decorator):
            marker = _marker_name(node)
            if marker is not None and marker != "parametrize":
                param_markers.add(marker)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _contains_gpu_token(node.value):
                    has_gpu_param = True
    else:
        for expr in ast.walk(decorator):
            marker = _marker_name(expr)
            if marker is not None:
                direct_markers.add(marker)
    return direct_markers, param_markers, has_gpu_param


def _file_resource_hints(path: Path) -> set[str]:
    """Infer resource lanes from AST markers and nodeid conventions."""
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {"sim", "gpu"}
    return set(_cached_file_resource_hints(key))


@lru_cache(maxsize=4096)
def _cached_file_resource_hints(key: tuple[str, int, int]) -> frozenset[str]:
    """Cached AST resource-lane inference keyed by path and stat metadata.

    Mirrors ``tests/conftest.py`` so that:
    - A single ``@pytest.mark.no_sim`` test does not silence sibling
      ``requires_sim`` tests in the same module.
    - Class/function names and parametrize literals containing ``cuda``/``gpu``
      (which ``tests/conftest.py`` auto-marks as ``gpu``) always route the file
      to the ``gpu`` lane rather than falling between ``fast`` and ``gpu``.
    - String literals mentioning ``SimulationManager`` do not drag pure-Python
      tests into the serial ``sim`` lane.
    """
    path = Path(key[0])
    hints: set[str] = set()
    if path.name == "test_rl_distributed.py":
        hints.add("distributed")
    if _contains_gpu_token(path.name):
        hints.add("gpu")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError):
        hints.update({"sim", "gpu"})
        return frozenset(hints)

    module_markers: set[str] = set()
    module_gpu_names: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            for target in targets:
                if isinstance(target, ast.Name):
                    if target.id == "pytestmark" and statement.value is not None:
                        module_markers.update(_assignment_marker_names(statement.value))
                    elif statement.value is not None:
                        # Capture module-level constant tables (e.g. DEVICES = ["cpu", "cuda:0"])
                        # that may be passed to @pytest.mark.parametrize.
                        for sub in ast.walk(statement.value):
                            if isinstance(sub, ast.Constant) and isinstance(
                                sub.value, str
                            ):
                                if _contains_gpu_token(sub.value):
                                    module_gpu_names.add(target.id)
                                    break

    if "gpu" in module_markers:
        hints.add("gpu")

    has_sim_manager = _tree_has_simulation_manager(tree)
    has_non_gpu_sim_test = False
    has_any_test = False

    def inspect_node(node: ast.AST, inherited: set[str], inherited_gpu: bool) -> None:
        nonlocal has_non_gpu_sim_test, has_any_test
        active = set(inherited)
        param_markers: set[str] = set()
        gpu_param = False
        gpu_direct = inherited_gpu
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if _contains_gpu_token(node.name):
                gpu_direct = True
            for decorator in node.decorator_list:
                dec_direct, dec_param, dec_gpu = _node_param_markers_and_gpu(decorator)
                active.update(dec_direct)
                param_markers.update(dec_param)
                if "gpu" in dec_direct:
                    gpu_direct = True
                if dec_gpu or "gpu" in dec_param:
                    gpu_param = True
                if (
                    isinstance(decorator, ast.Call)
                    and _marker_name(decorator.func) == "parametrize"
                ):
                    for sub in ast.walk(decorator):
                        if isinstance(sub, ast.Name) and sub.id in module_gpu_names:
                            gpu_param = True
            for statement in node.body:
                if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    targets = (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else [statement.target]
                    )
                    if any(
                        isinstance(target, ast.Name) and target.id == "pytestmark"
                        for target in targets
                    ):
                        if statement.value is not None:
                            active.update(_assignment_marker_names(statement.value))
                            if "gpu" in active:
                                gpu_direct = True

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name.startswith("test_")
        ):
            has_any_test = True
            if gpu_direct or gpu_param or "gpu" in active or "gpu" in param_markers:
                hints.add("gpu")
            # Mirror tests/conftest.py:_requires_real_sim precedence:
            # subprocess_sim > requires_sim > no_sim > SimulationManager presence.
            if "subprocess_sim" in active:
                requires_sim = False
            elif "requires_sim" in active or "requires_sim" in param_markers:
                requires_sim = True
            elif "no_sim" in active:
                requires_sim = False
            else:
                requires_sim = has_sim_manager
            # Only exclude `sim` when every parametrized row is unconditionally GPU.
            unconditionally_gpu = (
                "gpu" in active
                or _contains_gpu_token(path.name)
                or _contains_gpu_token(node.name)
                or gpu_direct
            )
            if requires_sim and not unconditionally_gpu:
                has_non_gpu_sim_test = True
            return

        if isinstance(node, ast.ClassDef):
            if node.name.startswith("Test") or any(
                isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name.startswith("test_")
                for child in node.body
            ):
                for child in node.body:
                    inspect_node(child, active, gpu_direct)
            return

        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                inspect_node(child, active, gpu_direct)

    # Also treat inherited Test classes (e.g., class TestRigidObjectCPU(BaseRigidObjectTest))
    # whose test_* methods live on a base class in the same file.
    base_classes_with_tests: dict[str, list[ast.AST]] = {}
    for statement in tree.body:
        if isinstance(statement, ast.ClassDef):
            methods = [
                child
                for child in statement.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name.startswith("test_")
            ]
            if methods:
                base_classes_with_tests[statement.name] = methods

    for statement in tree.body:
        if isinstance(statement, ast.ClassDef) and statement.name.startswith("Test"):
            cls_markers = set(module_markers)
            cls_gpu = _contains_gpu_token(statement.name) or "gpu" in cls_markers
            for decorator in statement.decorator_list:
                dm, dp, _ = _node_param_markers_and_gpu(decorator)
                cls_markers.update(dm)
                if "gpu" in dm:
                    cls_gpu = True
                if "gpu" in dp:
                    hints.add("gpu")
            for base in statement.bases:
                if isinstance(base, ast.Name) and base.id in base_classes_with_tests:
                    for method in base_classes_with_tests[base.id]:
                        inspect_node(method, cls_markers, cls_gpu)
        inspect_node(statement, module_markers, "gpu" in module_markers)

    if has_non_gpu_sim_test:
        hints.add("sim")
    elif (
        not has_any_test
        and has_sim_manager
        and "no_sim" not in module_markers
        and "subprocess_sim" not in module_markers
    ):
        hints.add("sim")
    return frozenset(hints)


def _test_hints(root: Path, selector: str) -> set[str]:
    """Infer resource lanes from test file ASTs without importing project code."""
    hints: set[str] = set()
    normalized = _normalize_path(selector)
    paths: list[Path] = []
    candidate = root / normalized
    if candidate.is_file():
        paths = [candidate]
    elif candidate.is_dir():
        paths = [path for path in candidate.rglob("*.py") if _is_test_file(path)]
    else:
        for path in (root / TEST_ROOT).rglob("*.py"):
            if not _is_test_file(path):
                continue
            relative = path.relative_to(root).as_posix()
            if fnmatch.fnmatchcase(relative, normalized) or path_matches(
                relative, normalized
            ):
                paths.append(path)
    if not paths:
        if "test_rl_distributed.py" in normalized:
            hints.add("distributed")
        if _contains_gpu_token(normalized):
            hints.add("gpu")
        return hints
    for path in paths:
        hints.update(_file_resource_hints(path))
    return hints


def _is_slow_marker(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    if not isinstance(node, ast.Attribute) or node.attr != "slow":
        return False
    return (isinstance(node.value, ast.Attribute) and node.value.attr == "mark") or (
        isinstance(node.value, ast.Name) and node.value.id == "mark"
    )


def _selector_has_slow_marker(root: Path, selector: str) -> bool:
    """Detect actual slow decorators/pytestmark assignments, ignoring strings."""
    normalized = _normalize_path(selector)
    candidate = root / normalized
    if candidate.is_file():
        paths = [candidate]
    elif candidate.is_dir():
        paths = [path for path in candidate.rglob("*.py") if _is_test_file(path)]
    else:
        paths = []
    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError):
            return True
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if any(_is_slow_marker(decorator) for decorator in node.decorator_list):
                    return True
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(
                    isinstance(target, ast.Name) and target.id == "pytestmark"
                    for target in targets
                ):
                    if node.value is not None and any(
                        _is_slow_marker(value) for value in ast.walk(node.value)
                    ):
                        return True
            elif isinstance(node, ast.Call) and any(
                _is_slow_marker(value) for value in ast.walk(node)
            ):
                # This covers parameter-level marks such as
                # ``pytest.param(..., marks=pytest.mark.slow)`` without
                # treating a string mentioning the marker as executable.
                return True
    return False


def _marker_name(node: ast.AST) -> str | None:
    """Return a pytest marker name for a marker expression."""
    if isinstance(node, ast.Call):
        node = node.func
    if not isinstance(node, ast.Attribute):
        return None
    if isinstance(node.value, ast.Attribute) and node.value.attr == "mark":
        return node.attr
    if isinstance(node.value, ast.Name) and node.value.id == "mark":
        return node.attr
    return None


def _assignment_marker_names(node: ast.AST) -> set[str]:
    """Extract marker names from a ``pytestmark`` assignment value."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        names: set[str] = set()
        for element in node.elts:
            names.update(_assignment_marker_names(element))
        return names
    marker = _marker_name(node)
    return {marker} if marker else set()


def _slow_resource_hints(root: Path, selector: str) -> set[str]:
    """Infer resources from markers attached to slow nodes only.

    File-level hints are conservative for ordinary lanes, but using every
    marker in a file for a slow lane can create an empty GPU command when a
    separate non-slow test happens to use CUDA.  Walk decorators and inherited
    module/class markers so the slow lane follows the actual slow node.
    """
    normalized = _normalize_path(selector)
    candidate = root / normalized
    if candidate.is_file():
        paths = [candidate]
    elif candidate.is_dir():
        paths = [path for path in candidate.rglob("*.py") if _is_test_file(path)]
    else:
        return _test_hints(root, selector)

    path_lower = normalized.lower()
    path_sim = normalized in {"tests/sim", "tests/gym/envs", "tests/lab/task_program"}
    path_sim |= normalized.startswith(
        ("tests/sim/", "tests/gym/envs/", "tests/lab/task_program/")
    )
    path_distributed = "test_rl_distributed.py" in normalized
    path_gpu = any(token in path_lower for token in ("cuda", "gpu"))
    resources: set[str] = set()
    saw_slow = False

    def visit(node: ast.AST, inherited: set[str]) -> None:
        nonlocal saw_slow
        active = set(inherited)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if _contains_gpu_token(node.name):
                active.add("gpu")
            for decorator in node.decorator_list:
                direct, parameter, gpu_param = _node_param_markers_and_gpu(decorator)
                active.update(direct)
                if "slow" in parameter:
                    active.add("slow")
                if "gpu" in parameter or gpu_param:
                    active.add("gpu_param")
            for statement in node.body:
                if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    targets = (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else [statement.target]
                    )
                    if any(
                        isinstance(target, ast.Name) and target.id == "pytestmark"
                        for target in targets
                    ):
                        active.update(_assignment_marker_names(statement.value))

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            "slow" in active
        ):
            saw_slow = True
            if "distributed" in active or path_distributed:
                resources.add("distributed")
            elif "gpu" in active or path_gpu:
                resources.add("gpu")
            else:
                # A GPU parameter does not apply to every row. A sim path alone
                # also cannot establish that the slow rows need a native world.
                if "gpu_param" in active:
                    resources.add("gpu")
                if "requires_sim" in active or "sim" in active:
                    resources.add("sim")
                else:
                    resources.add("fast")
                    if path_sim and not active.intersection(
                        {"no_sim", "subprocess_sim"}
                    ):
                        resources.add("sim")
            return

        if isinstance(node, ast.ClassDef):
            for child in node.body:
                visit(child, active)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, active)

    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError):
            # An incomplete AST is evidence for the conservative file-level
            # classification; pytest will report the syntax/collection error.
            return _test_hints(root, selector)
        module_markers: set[str] = set()
        for statement in tree.body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = (
                    statement.targets
                    if isinstance(statement, ast.Assign)
                    else [statement.target]
                )
                if any(
                    isinstance(target, ast.Name) and target.id == "pytestmark"
                    for target in targets
                ):
                    module_markers.update(_assignment_marker_names(statement.value))
        visit(tree, module_markers)

    if not saw_slow:
        return _test_hints(root, selector)
    return resources or {"fast"}


def _lane_selectors(
    root: Path,
    selectors: Sequence[str],
    selector_hints: Mapping[str, Iterable[str]] | None,
    mode: str,
) -> dict[str, list[str]]:
    if mode in {"full", "full-pr"}:
        return {
            "docs": ["tests/docs"],
            "fast": ["tests"],
            "sim": ["tests"],
            "distributed": ["tests/learning/test_rl_distributed.py"],
            "gpu": ["tests"],
        }
    lanes: dict[str, set[str]] = {lane: set() for lane in _LANES}
    for selector in selectors:
        if _patterns_match(selector, ("tests/docs/**", "tests/docs")):
            lanes["docs"].add(selector)
            continue
        lanes["fast"].add(selector)
        hints = _test_hints(root, selector)
        if selector_hints is not None:
            hints.update(selector_hints.get(selector, ()))
        for lane in ("sim", "distributed", "gpu"):
            if lane in hints:
                lanes[lane].add(selector)
    return {lane: sorted(values) for lane, values in lanes.items() if values}


def _slow_lane_selectors(root: Path, selectors: Sequence[str]) -> dict[str, list[str]]:
    """Assign explicitly impacted slow selectors to isolated resource lanes.

    Normal PR lanes exclude ``slow``. An impacted slow test therefore needs a
    second, narrow command so the test is still exercised without promoting an
    otherwise local change to the repository-wide slow suite.
    """
    lanes: dict[str, set[str]] = defaultdict(set)
    for selector in selectors:
        if _patterns_match(selector, ("tests/docs/**", "tests/docs")):
            lanes["slow-docs"].add(selector)
            continue
        hints = _slow_resource_hints(root, selector)
        if "fast" in hints:
            lanes["slow-fast"].add(selector)
        if "sim" in hints:
            lanes["slow-sim"].add(selector)
        if "distributed" in hints:
            lanes["slow-distributed"].add(selector)
        if "gpu" in hints:
            lanes["slow-gpu"].add(selector)
    return {lane: sorted(values) for lane, values in sorted(lanes.items()) if values}


def _install_requirements(
    selectors: Sequence[str],
    changed: Sequence[ChangedPath],
    mode: str,
    resource_hints: set[str],
) -> dict[str, bool]:
    all_paths = [path for change in changed for path in change.paths]
    all_paths.extend(selectors)
    if mode in {"full", "full-pr"}:
        return {"gensim": True, "curobo": True}
    gensim = any(
        path.startswith("embodichain/gen_sim/") or path.startswith("tests/gen_sim/")
        for path in all_paths
    )
    curobo = "curobo" in " ".join(all_paths).lower()
    if "gensim" in resource_hints:
        gensim = True
    if "curobo" in resource_hints:
        curobo = True
    return {"gensim": gensim, "curobo": curobo}


def _full_plan(
    root: Path,
    *,
    mode: str,
    base_sha: str | None,
    head_sha: str | None,
    changed: Sequence[ChangedPath],
    reason: str,
    risk: str = "high",
    topics: Sequence[str] = (),
    graph_warnings: Sequence[str] = (),
    slow_selectors: Sequence[str] = (),
) -> TestPlan:
    return TestPlan(
        mode=mode,
        risk=risk,
        base_sha=base_sha,
        head_sha=head_sha,
        changed=[change.__dict__ for change in changed],
        selectors=["tests"],
        lanes=_lane_selectors(root, ["tests"], None, mode),
        slow_lanes=_slow_lane_selectors(root, slow_selectors) if mode != "full" else {},
        reasons={"*": [reason]},
        resource_hints=["sim", "gpu"],
        install={"gensim": True, "curobo": True},
        topics=list(topics),
        fallback_reason=reason,
        graph_warnings=list(graph_warnings),
    )


def _local_rl_registration(
    root: Path, changed: Sequence[ChangedPath], risk_reasons: Sequence[str]
) -> bool:
    """Bound the GPU exception to new RL tasks with their own configs and tests."""
    if list(risk_reasons) != ["high-risk tokens (register_env)"]:
        return False
    task_root = "extensions/src/embodichain/extensions/tasks/"
    configs = task_root + "configs/tasks/"
    tasks = set()
    new_configs = set()
    registered: set[str] = set()
    tested: set[str] = set()
    for change in changed:
        path = change.path
        if _is_doc_path(path):
            continue
        if _is_test_path(path):
            if path.startswith("tests/gym/envs/tasks/"):
                try:
                    tree = ast.parse((root / path).read_text(encoding="utf-8"))
                except (OSError, SyntaxError, UnicodeError):
                    return False
                tested.update(
                    node.value
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                )
            continue
        if path == configs + "portfolio.yaml":
            continue
        if path.startswith(configs) and change.status == "A":
            new_configs.add(path.removeprefix(configs))
            continue
        if path.startswith(task_root) and change.status == "A" and path.endswith(".py"):
            try:
                tree = ast.parse((root / path).read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeError):
                return False
            decorators = [
                node
                for cls in tree.body
                if isinstance(cls, ast.ClassDef)
                for node in cls.decorator_list
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "register_env"
            ]
            if len(decorators) != 1:
                return False
            registration = decorators[0]
            if not (
                registration.args
                and isinstance(registration.args[0], ast.Constant)
                and isinstance(registration.args[0].value, str)
                and any(
                    kw.arg == "supports_rl"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in registration.keywords
                )
            ):
                return False
            registered.add(registration.args[0].value)
            tasks.add(path.removeprefix(task_root).removesuffix(".py"))
            continue
        if not _patterns_match(
            path,
            (
                "embodichain/learning/rl/**",
                "embodichain/lab/sim/diff/**",
                "embodichain/lab/differentiation.py",
                "embodichain/lab/gym/envs/differentiable_env.py",
                "scripts/benchmark/rl/**",
            ),
        ):
            return False
    return (
        registered <= tested
        and bool(tasks)
        and all(f"{task}/env.yaml" in new_configs for task in tasks)
        and all(any(p.startswith(task + "/") for task in tasks) for p in new_configs)
    )


def _touches_grasp(root: Path, path: str) -> bool:
    """Keep physical outcomes for direct or imported grasp dependencies."""
    tokens = ("grasp", "atomic_skill", "gripper")
    if any(token in path.lower() for token in tokens):
        return True
    if not path.endswith(".py"):
        return False
    try:
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return True
    imports = _literal_imports(
        tree,
        path.removesuffix(".py").replace("/", "."),
        current_is_package=path.endswith("/__init__.py"),
    )
    return any(token in module.lower() for module in imports for token in tokens)


def _deferred_gpu_files(
    root: Path,
    changed: Sequence[ChangedPath],
    manifest: Mapping[str, Any],
    reasons: Mapping[str, set[str]],
    mode: str,
    risk_reasons: Sequence[str],
    slow_selectors: Sequence[str],
) -> list[str]:
    """Keep direct tests, contracts, graph edges and all explicit domain triggers."""
    eligible = set(manifest.get("gpu_tests_if", {})) - set(slow_selectors)
    if not eligible or any(
        change.status not in {"A", "M"}
        or change.old_path
        or (_is_test_path(change.path) and not _is_test_file(Path(change.path)))
        for change in changed
    ):
        return []
    paths = {p for change in changed for p in change.paths}
    broad: set[str] = set()
    if mode == "full-pr" and _local_rl_registration(root, changed, risk_reasons):
        # Adding a local RL benchmark or task reaches these recursive globs.
        broad = {
            "rule:benchmark-scripts",
            "rule:environment-framework",
            "rule:task-program",
            "rule:sim-core-helpers",
        }
    elif mode == "partial":
        # Unrelated example trees share launch contracts, not physical grasps.
        if (
            any(p.startswith(("examples/learning/", "examples/gensim/")) for p in paths)
            and all(
                p.startswith(("examples/learning/", "examples/gensim/"))
                or _is_doc_path(p)
                or _is_test_path(p)
                for p in paths
            )
            and not any(_touches_grasp(root, p) for p in paths)
        ):
            broad.add("rule:runnable-examples")
        if any(p.startswith("scripts/benchmark/rl/") for p in paths) and all(
            p.startswith("scripts/benchmark/rl/") or _is_doc_path(p) or _is_test_path(p)
            for p in paths
        ):
            broad.add("rule:benchmark-scripts")
        eligible.intersection_update(reasons)
    if not broad:
        return []
    return sorted(
        f for f in eligible if f not in paths and reasons.get(f, set()) <= broad
    )


def build_plan(
    root: str | Path,
    changed: Sequence[ChangedPath],
    manifest: Mapping[str, Any],
    *,
    base_sha: str | None = None,
    head_sha: str | None = None,
    map_data: Mapping[str, Any] | None = None,
    force_full: bool = False,
    diff_text: str | None = None,
) -> TestPlan:
    """Build a test plan from changed paths and repository metadata.

    Args:
        root: Repository root.
        changed: Rename-aware changed paths.
        manifest: Parsed impact manifest.
        base_sha: Optional base revision for audit output.
        head_sha: Optional head revision for audit output.
        map_data: Optional parsed ``agent_context/MAP.yaml`` data.
        force_full: Select all tests, including slow tests.

    Returns:
        A serializable :class:`TestPlan`.
    """
    repository_root = Path(root)
    changed = [
        ChangedPath(
            _normalize_path(change.path),
            status=change.status,
            old_path=_normalize_path(change.old_path) if change.old_path else None,
        )
        for change in changed
    ]
    if force_full:
        return _full_plan(
            repository_root,
            mode="full",
            base_sha=base_sha,
            head_sha=head_sha,
            changed=changed,
            reason="forced full run",
        )

    if not changed:
        return _full_plan(
            repository_root,
            mode="full-pr",
            base_sha=base_sha,
            head_sha=head_sha,
            changed=changed,
            reason="empty diff cannot establish impact safely",
        )

    map_data = map_data or _load_map(repository_root / DEFAULT_MAP)
    direct_topic_ids = _map_topics(map_data, changed)
    topic_ids = list(direct_topic_ids)
    # Include source-triggered slow cases before any full-pr fallback. These
    # extra cases must not count as coverage for ordinary source impact rules.
    changed_paths = {path for change in changed for path in change.paths}
    slow_candidates = {
        path for path in changed_paths if _is_test_path(path) and path.endswith(".py")
    }
    for selector, patterns in manifest.get("slow_tests_if", {}).items():
        if any(_patterns_match(path, patterns) for path in changed_paths):
            slow_candidates.add(_normalize_path(selector))
    slow_selectors = sorted(
        path
        for path in slow_candidates
        if _selector_has_slow_marker(repository_root, path)
    )

    for change in changed:
        if any(_is_global_path(path, manifest) for path in change.paths):
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"global-risk path: {change.path}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )
        if (
            change.status in {"D"}
            and not _is_test_path(change.path)
            and not _is_doc_path(change.path)
        ):
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"deleted source path: {change.path}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )
        if (
            change.status in {"D"}
            and _is_test_path(change.path)
            and not _is_doc_path(change.path)
        ):
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"deleted test path: {change.path}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )

    local_asset_selectors: list[str] = []
    for change in changed:
        for path in change.paths:
            if (
                _is_test_path(path)
                and Path(path).suffix != ".py"
                and not _is_doc_path(path)
            ):
                scoped = _local_test_asset_scope(repository_root, path)
                if scoped is not None:
                    local_asset_selectors.append(scoped)
                    continue
                # Fixture consumers can live outside the asset's directory.
                # Do not parse media as Python or pass assets to pytest.
                return _full_plan(
                    repository_root,
                    mode="full-pr",
                    base_sha=base_sha,
                    head_sha=head_sha,
                    changed=changed,
                    reason=f"changed test asset requires consumer coverage: {path}",
                    topics=topic_ids,
                    slow_selectors=slow_selectors,
                )

    docs_changed = any(
        _is_doc_path(path) for change in changed for path in change.paths
    )
    sphinx_docs_changed = any(
        _is_sphinx_doc_path(path) for change in changed for path in change.paths
    )
    source_paths = {
        _normalize_path(path)
        for change in changed
        for path in change.paths
        if not _is_doc_path(path) and not _is_test_path(path)
    }
    source_changed = bool(source_paths)
    test_changed = any(
        _is_test_path(path) and not _is_doc_path(path)
        for change in changed
        for path in change.paths
    )
    if docs_changed and not source_changed and not test_changed:
        docs_selectors = ["tests/docs"]
        return TestPlan(
            mode="docs-only",
            risk="low",
            base_sha=base_sha,
            head_sha=head_sha,
            changed=[change.__dict__ for change in changed],
            selectors=docs_selectors,
            lanes={"docs": docs_selectors},
            slow_lanes=_slow_lane_selectors(repository_root, slow_selectors),
            reasons={"tests/docs": ["documentation-only change"]},
            resource_hints=[],
            install={"gensim": False, "curobo": False},
            topics=topic_ids,
        )

    selectors: set[str] = set()
    reasons: dict[str, set[str]] = {}
    selector_hints: dict[str, set[str]] = {}
    resource_hints: set[str] = set()
    risk, risk_reasons = _content_risk_details(changed, diff_text)
    rule_covered_paths: set[str] = set()
    reverse_paths: set[str] = set()

    for selector in _as_strings(manifest.get("always")):
        _add_selector(
            selectors,
            reasons,
            repository_root,
            selector,
            "always",
            selector_hints=selector_hints,
        )

    for scoped_selector in local_asset_selectors:
        _add_selector(
            selectors,
            reasons,
            repository_root,
            scoped_selector,
            "changed-test-asset",
            selector_hints=selector_hints,
        )

    for change in changed:
        for path in change.paths:
            if _is_test_path(path) and Path(path).suffix == ".py":
                _add_selector(
                    selectors,
                    reasons,
                    repository_root,
                    path,
                    "changed-test",
                    selector_hints=selector_hints,
                )

    for selector, patterns in manifest.get("gpu_tests_if", {}).items():
        if any(_patterns_match(path, patterns) for path in changed_paths):
            _add_selector(
                selectors,
                reasons,
                repository_root,
                selector,
                "gpu-impact",
                selector_hints=selector_hints,
                resource_hints=("gpu",),
            )

    for index, rule in enumerate(manifest.get("rules", [])):
        if not isinstance(rule, Mapping) or not _rule_matches(rule, changed):
            continue
        matching_source_paths = {
            path
            for path in source_paths
            if _patterns_match(path, _as_strings(rule.get("paths")))
        }
        rule_covered_paths.update(matching_source_paths)
        rule_id = str(rule.get("id", f"rule-{index}"))
        rule_risk = str(rule.get("risk", "medium"))
        if rule_risk == "high":
            risk_reasons.append(f"rule:{rule_id}")
        risk = _max_risk(risk, rule_risk)
        rule_hints = _as_strings(rule.get("resource_hints"))
        resource_hints.update(rule_hints)
        if rule.get("include_reverse", False):
            reverse_paths.update(matching_source_paths)
        if str(rule.get("mode", "partial")) in {"full", "full-pr"}:
            return _full_plan(
                repository_root,
                mode=str(rule.get("mode")),
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"rule:{rule_id}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )
        rule_has_tests = False
        for selector in (
            *_as_strings(rule.get("tests")),
            *_as_strings(rule.get("contracts")),
        ):
            # Only apply rule-level lane hints to explicit file selectors, not
            # recursive directory globs where AST-based per-file hints prevent
            # broadcasting pure-CPU files to serial GPU/sim lanes.
            apply_hints = (
                ()
                if any(char in selector for char in _GLOB_CHARS)
                or selector.endswith("/")
                else rule_hints
            )
            rule_has_tests |= _add_selector(
                selectors,
                reasons,
                repository_root,
                selector,
                f"rule:{rule_id}",
                selector_hints=selector_hints,
                resource_hints=apply_hints,
            )
        if matching_source_paths and not rule_has_tests:
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"rule:{rule_id} has no runnable test selector",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )

    fallback_paths = source_paths - rule_covered_paths
    fallback_topic_ids: list[str] = []
    for path in sorted(fallback_paths):
        path_topics = _map_topics(map_data, [ChangedPath(path)])
        if not path_topics:
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"source path has no impact rule or topic: {path}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )
        path_has_mapping = False
        for topic_id in path_topics:
            topic_cfg = manifest.get("topics", {}).get(topic_id)
            if not isinstance(topic_cfg, Mapping):
                continue
            configured = (
                *_as_strings(topic_cfg.get("tests")),
                *_as_strings(topic_cfg.get("contracts")),
            )
            if any(
                _expand_selector(repository_root, selector) for selector in configured
            ):
                path_has_mapping = True
                break
        if not path_has_mapping:
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason=f"source topic has no runnable test mapping: {path}",
                topics=topic_ids,
                slow_selectors=slow_selectors,
            )
        fallback_topic_ids.extend(path_topics)
    fallback_topic_ids = list(dict.fromkeys(fallback_topic_ids))
    reverse_paths.update(fallback_paths)
    related_seeds = fallback_topic_ids if source_changed else direct_topic_ids
    related_ids = _topic_related(map_data, related_seeds)
    topic_ids = list(dict.fromkeys((*direct_topic_ids, *related_ids)))

    for topic_id in topic_ids:
        topic_cfg = manifest.get("topics", {}).get(topic_id, {})
        if not isinstance(topic_cfg, Mapping):
            continue
        topic_contracts = _as_strings(topic_cfg.get("contracts"))
        topic_hints = _as_strings(topic_cfg.get("resource_hints"))
        resource_hints.update(topic_hints)
        for selector in topic_contracts:
            apply_hints = (
                ()
                if any(char in selector for char in _GLOB_CHARS)
                or selector.endswith("/")
                else topic_hints
            )
            _add_selector(
                selectors,
                reasons,
                repository_root,
                selector,
                f"topic:{topic_id}:contract",
                selector_hints=selector_hints,
                resource_hints=apply_hints,
            )
        if topic_id in fallback_topic_ids:
            for selector in _as_strings(topic_cfg.get("tests")):
                apply_hints = (
                    ()
                    if any(char in selector for char in _GLOB_CHARS)
                    or selector.endswith("/")
                    else topic_hints
                )
                _add_selector(
                    selectors,
                    reasons,
                    repository_root,
                    selector,
                    f"topic:{topic_id}:fallback",
                    selector_hints=selector_hints,
                    resource_hints=apply_hints,
                )

    graph_warnings: list[str] = []
    try:
        graph_depth = int(manifest.get("reverse_import_depth", 4))
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "impact manifest 'reverse_import_depth' must be an integer"
        ) from error
    # Explicit rules are curated boundaries.  Their tests can opt into the
    # bounded graph when a leaf has important consumers; otherwise skipping a
    # high-fanout transitive closure keeps partial plans genuinely partial.
    if reverse_paths:
        graph = ImportGraph.build(repository_root)
        graph_warnings = graph.warnings
        impacted_paths = graph.impacted_test_paths(
            [ChangedPath(path) for path in sorted(reverse_paths)],
            max_depth=graph_depth,
        )
        if any(path in {"conftest.py", "tests/conftest.py"} for path in impacted_paths):
            return _full_plan(
                repository_root,
                mode="full-pr",
                base_sha=base_sha,
                head_sha=head_sha,
                changed=changed,
                reason="reverse-import reaches shared test fixture",
                topics=topic_ids,
                graph_warnings=graph_warnings,
                slow_selectors=slow_selectors,
            )
        for selector in sorted(impacted_paths):
            if selector.endswith("/conftest.py"):
                # A subdirectory conftest only affects tests beneath its directory.
                parent = Path(selector).parent.as_posix()
                _add_selector(
                    selectors,
                    reasons,
                    repository_root,
                    f"{parent}/**",
                    f"reverse-import:{selector}",
                )
                continue
            _add_selector(
                selectors, reasons, repository_root, selector, "reverse-import"
            )

    if not selectors:
        return _full_plan(
            repository_root,
            mode="full-pr",
            base_sha=base_sha,
            head_sha=head_sha,
            changed=changed,
            reason="impact analysis produced no test selector",
            topics=topic_ids,
            graph_warnings=graph_warnings,
            slow_selectors=slow_selectors,
        )

    if graph_warnings and source_changed:
        # A parse failure makes the dependency evidence incomplete.  Keep the
        # explicit selectors in the audit output, but require the conservative
        # PR-wide non-slow run instead of treating the partial graph as proof.
        risk = _max_risk(risk, "high")
        risk_reasons.append("import graph parse warnings")

    mode = "partial"
    fallback_reason: str | None = None
    if risk == "high":
        mode = "full-pr"
        fallback_reason = (
            f"high-risk escalation: {'; '.join(dict.fromkeys(risk_reasons))}"
            if risk_reasons
            else "high-risk escalation"
        )
    lanes = _lane_selectors(repository_root, sorted(selectors), selector_hints, mode)
    if sphinx_docs_changed:
        _add_selector(
            selectors,
            reasons,
            repository_root,
            "tests/docs",
            "documentation-change",
            selector_hints=selector_hints,
        )
        lanes = _lane_selectors(
            repository_root, sorted(selectors), selector_hints, mode
        )
    elif mode == "full-pr" and not docs_changed:
        # Avoid spinning up Playwright/Chromium docs browser tests on full-pr
        # code runs that did not touch any documentation or frontend files.
        lanes.pop("docs", None)
    deferred_gpu = _deferred_gpu_files(
        repository_root,
        changed,
        manifest,
        reasons,
        mode,
        risk_reasons,
        slow_selectors,
    )
    if deferred_gpu and mode == "partial":
        gpu = [f for f in lanes.get("gpu", []) if f not in deferred_gpu]
        if gpu:
            lanes["gpu"] = gpu
        else:
            lanes.pop("gpu", None)
    install = _install_requirements(
        sorted(selectors),
        changed,
        mode,
        resource_hints,
    )
    return TestPlan(
        mode=mode,
        risk=risk,
        base_sha=base_sha,
        head_sha=head_sha,
        changed=[change.__dict__ for change in changed],
        selectors=sorted(selectors),
        lanes=lanes,
        slow_lanes=(
            _slow_lane_selectors(repository_root, slow_selectors)
            if mode != "full"
            else {}
        ),
        reasons={key: sorted(value) for key, value in sorted(reasons.items())},
        resource_hints=sorted(resource_hints),
        install=install,
        topics=topic_ids,
        fallback_reason=fallback_reason,
        graph_warnings=graph_warnings,
        deferred_gpu=deferred_gpu,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--base", help="base revision for a PR diff")
    parser.add_argument("--head", default="HEAD", help="head revision")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--map", dest="map_path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("test-plan.json"))
    parser.add_argument("--full", action="store_true", help="force a full plan")
    parser.add_argument(
        "--changed-file",
        action="append",
        default=[],
        help="explicit changed path (repeatable; useful outside git)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point used by the CI planning job."""
    args = _parser().parse_args(argv)
    root = args.repo_root.resolve()
    manifest_path = args.manifest or root / DEFAULT_MANIFEST
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    try:
        manifest = load_manifest(manifest_path)
        if args.changed_file:
            changed = [
                ChangedPath(_normalize_path(path), status="M")
                for path in args.changed_file
            ]
        elif args.base:
            changed = collect_changed_paths(root, args.base, args.head)
        else:
            changed = []
        map_path = args.map_path or root / DEFAULT_MAP
        if not map_path.is_absolute():
            map_path = root / map_path
        map_data = _load_map(map_path.resolve())
        diff_text = None
        if args.base:
            try:
                diff_text = _git_output(
                    root,
                    ["diff", "--unified=0", args.base, args.head, "--"],
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    "cannot inspect diff content for risk classification"
                ) from error
        plan = build_plan(
            root,
            changed,
            manifest,
            base_sha=args.base,
            head_sha=args.head,
            map_data=map_data,
            force_full=args.full,
            diff_text=diff_text,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"impact analysis failed: {error}", file=sys.stderr)
        return 2
    output = args.output
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "mode": plan.mode,
                "risk": plan.risk,
                "selectors": len(plan.selectors),
                "lanes": {lane: len(values) for lane, values in plan.lanes.items()},
                "topics": plan.topics,
                "fallback_reason": plan.fallback_reason,
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
