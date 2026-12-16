"""Exact code, model and package versions for research runs."""

from __future__ import annotations

from hashlib import sha256
import importlib.metadata
from pathlib import Path
import platform
import subprocess
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": None if status is None else bool(status),
    }


def hf_model_revision(model_name: str) -> str | None:
    """Commit hash of the locally cached Hugging Face model, or None if it is not cached."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(model_name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def package_versions(names: tuple[str, ...] = ("numpy", "pandas", "scikit-learn", "torch", "transformers", "pyarrow")) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def research_provenance(model_name: str, code_files: list[Path] | None = None) -> dict[str, Any]:
    return {
        "git": git_state(),
        "model": {"name": model_name, "revision": hf_model_revision(model_name)},
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "code_sha256": {path.resolve().relative_to(PROJECT_ROOT).as_posix(): file_digest(path) for path in code_files or []},
    }
