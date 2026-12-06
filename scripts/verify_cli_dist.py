"""Verify CLI-only Daphnis sdist and wheel contents, metadata, and sdist rebuildability."""

from __future__ import annotations

import argparse
import configparser
import email.parser
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

_FORBIDDEN_PACKAGES = ("starlette", "uvicorn", "python-multipart", "websockets", "ruff")
_REQUIRED_WHEEL_MODULES = (
    "daphnis/__init__.py",
    "daphnis/cli.py",
    "daphnis/agent.py",
    "daphnis/app.py",
    "daphnis/operations.py",
    "daphnis/session_runtime.py",
    "daphnis/runtime.py",
    "daphnis/config.py",
    "daphnis/history.py",
    "daphnis/skills.py",
    "daphnis/memory.py",
    "daphnis/mcp/__init__.py",
    "daphnis/tools/web_search.py",
    "daphnis/tools/web_fetch.py",
    "daphnis/web_access.py",
)
_FORBIDDEN_PATH_PARTS = ("__pycache__", ".git", ".venv", ".env", "tests", "experiments", "AGENTS.md")


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _check_clean_path(path: str) -> None:
    parts = Path(path).parts
    for forbidden in _FORBIDDEN_PATH_PARTS:
        _assert(forbidden not in parts, f"Forbidden path entry in distribution: {path}")
    _assert(not any(part.startswith(".env") for part in parts), f"Env file leaked into distribution: {path}")
    _assert(not path.endswith((".pyc", ".pyo")), f"Compiled bytecode found in distribution: {path}")
    _assert("/web/" not in f"/{path}" and not path.startswith("web/"), f"Web files leaked into distribution: {path}")
    _assert("/tui/" not in f"/{path}" and not path.startswith("tui/"), f"TUI files leaked into distribution: {path}")


def _verify_wheel(wheel: Path, expected_version: str, expected_deps: set[str], expected_python: str) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for name in names:
            if name.endswith("/"):
                continue
            _check_clean_path(name)

        for required in _REQUIRED_WHEEL_MODULES:
            _assert(required in names, f"Missing required module in wheel: {required}")

        dist_info = f"daphnis-{expected_version}.dist-info"
        _assert(f"{dist_info}/METADATA" in names, "Missing METADATA in wheel")
        _assert(f"{dist_info}/WHEEL" in names, "Missing WHEEL in wheel")
        _assert(f"{dist_info}/entry_points.txt" in names, "Missing entry_points.txt in wheel")
        license_members = [name for name in names if name.startswith(f"{dist_info}/") and name.endswith("/LICENSE")]
        _assert(bool(license_members), "Missing LICENSE file in wheel dist-info")
        license_text = archive.read(license_members[0]).decode("utf-8")
        _assert("MIT License" in license_text and "GilbertXD" in license_text, "Unexpected LICENSE text in wheel")

        wheel_meta = archive.read(f"{dist_info}/WHEEL").decode("utf-8")
        _assert("Tag: py3-none-any" in wheel_meta, f"Unexpected wheel tag:\n{wheel_meta}")
        _assert("Root-Is-Purelib: true" in wheel_meta, f"Wheel must be purelib:\n{wheel_meta}")

        ep = configparser.ConfigParser()
        ep.read_string(archive.read(f"{dist_info}/entry_points.txt").decode("utf-8"))
        _assert(ep.has_section("console_scripts"), "Missing console_scripts section")
        scripts = dict(ep.items("console_scripts"))
        _assert(
            scripts == {"daphnis": "daphnis.cli:main"},
            f"Unexpected console_scripts in wheel: {scripts}",
        )

        metadata = email.parser.Parser().parsestr(archive.read(f"{dist_info}/METADATA").decode("utf-8"))
        _assert(bool((metadata.get_payload() or "").strip()), "Missing README long description in wheel METADATA")
        _assert(metadata["Name"] == "daphnis", f"Unexpected package name: {metadata['Name']}")
        _assert(metadata["Version"] == expected_version, f"Metadata version mismatch: {metadata['Version']}")
        _assert(
            metadata["Requires-Python"].replace(" ", "") == expected_python.replace(" ", ""),
            f"Requires-Python mismatch: {metadata['Requires-Python']} != {expected_python}",
        )
        license_expr = metadata.get("License-Expression") or metadata.get("License") or ""
        _assert("MIT" in license_expr, f"Expected MIT license in metadata, got: {license_expr!r}")
        extras = metadata.get_all("Provides-Extra") or []
        _assert("web" not in extras, f"Web extra leaked into wheel metadata: {extras}")

        requires_dist = metadata.get_all("Requires-Dist") or []
        _assert(
            set(requires_dist) == expected_deps,
            f"Wheel dependencies mismatch:\nactual:   {sorted(requires_dist)}\nexpected: {sorted(expected_deps)}",
        )
        for req in requires_dist:
            lower = req.lower()
            for forbidden in _FORBIDDEN_PACKAGES:
                _assert(not lower.startswith(forbidden), f"Forbidden dependency in wheel: {req}")

    return {name for name in names if not name.endswith("/")}


def _verify_sdist(sdist: Path, expected_version: str, expected_wheel_files: set[str], expected_deps: set[str], expected_python: str) -> None:
    prefix = f"daphnis-{expected_version}/"
    with tarfile.open(sdist, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        names = set()
        for member in members:
            _assert(member.name.startswith(prefix), f"Unexpected sdist root path: {member.name}")
            rel = member.name.removeprefix(prefix)
            _check_clean_path(rel)
            names.add(rel)

        for required in ("pyproject.toml", "README.md", "LICENSE", "PKG-INFO", "src/daphnis/cli.py"):
            _assert(required in names, f"Missing required file in sdist: {required}")

        pyproject_member = archive.extractfile(f"{prefix}pyproject.toml")
        _assert(pyproject_member is not None, "Could not read pyproject.toml from sdist")
        sdist_pyproject = tomllib.loads(pyproject_member.read().decode("utf-8"))
        _assert(sdist_pyproject["project"]["version"] == expected_version, "sdist pyproject version mismatch")
        _assert(
            sdist_pyproject["project"]["scripts"] == {"daphnis": "daphnis.cli:main"},
            f"Unexpected sdist scripts: {sdist_pyproject['project']['scripts']}",
        )
        _assert("optional-dependencies" not in sdist_pyproject["project"], "sdist must not define optional-dependencies")
        _assert("dependency-groups" not in sdist_pyproject, "sdist must not define dependency-groups")

    with tempfile.TemporaryDirectory(prefix="daphnis-sdist-rebuild-") as temp:
        out_dir = Path(temp)
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(sdist)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        rebuilt = out_dir / f"daphnis-{expected_version}-py3-none-any.whl"
        _assert(rebuilt.is_file(), f"sdist failed to build expected wheel: {rebuilt.name}")
        rebuilt_files = _verify_wheel(rebuilt, expected_version, expected_deps, expected_python)
        _assert(
            rebuilt_files == expected_wheel_files,
            f"Rebuilt wheel file set differs from release wheel:\n"
            f"only in release: {sorted(expected_wheel_files - rebuilt_files)}\n"
            f"only in rebuilt: {sorted(rebuilt_files - expected_wheel_files)}",
        )


def verify_distributions(repo_root: Path, dist_dir: Path, expected_version: str | None = None) -> None:
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    repo_version = project["version"]
    version = expected_version or repo_version
    _assert(version == repo_version, f"Version mismatch: expected {version!r}, pyproject.toml has {repo_version!r}")

    expected_deps = set(project["dependencies"])
    expected_python = project["requires-python"]

    sdist = dist_dir / f"daphnis-{version}.tar.gz"
    wheel = dist_dir / f"daphnis-{version}-py3-none-any.whl"
    _assert(sdist.is_file(), f"Missing sdist: {sdist}")
    _assert(wheel.is_file(), f"Missing wheel: {wheel}")

    artifacts = sorted(p.name for p in dist_dir.glob("daphnis-*") if p.is_file())
    _assert(
        artifacts == sorted([sdist.name, wheel.name]),
        f"Unexpected artifacts in {dist_dir}: {artifacts}",
    )

    wheel_files = _verify_wheel(wheel, version, expected_deps, expected_python)
    _verify_sdist(sdist, version, wheel_files, expected_deps, expected_python)


def main(argv: list[str] | None = None) -> int:
    repo_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Verify CLI-only Daphnis distribution artifacts.")
    parser.add_argument("--repo-root", type=Path, default=repo_default)
    parser.add_argument("--dist-dir", type=Path, default=repo_default / "dist")
    parser.add_argument("--expected-version", default=None)
    args = parser.parse_args(argv)

    verify_distributions(args.repo_root.resolve(), args.dist_dir.resolve(), args.expected_version)
    print("CLI distribution verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
