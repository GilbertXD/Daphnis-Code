"""Build the standalone CLI-only Daphnis sdist and wheel without altering the repo layout."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from typing import Any

_EXCLUDED_PACKAGE_DIRS = frozenset({"web", "tui", "__pycache__"})
_EXCLUDED_FILE_NAMES = frozenset({".DS_Store", ".env"})
_EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_array(values: list[str]) -> str:
    if not values:
        return "[]"
    if len(values) == 1:
        return f"[{_toml_string(values[0])}]"
    lines = ["["]
    for item in values:
        lines.append(f"    {_toml_string(item)},")
    lines.append("]")
    return "\n".join(lines)


def _render_cli_pyproject(source: dict[str, Any]) -> str:
    project = source["project"]
    build_system = source["build-system"]
    scripts = project.get("scripts", {})
    if "daphnis" not in scripts:
        raise ValueError("pyproject.toml is missing the 'daphnis' console script.")

    lines = [
        "[project]",
        f"name = {_toml_string(project['name'])}",
        f"version = {_toml_string(project['version'])}",
        f"description = {_toml_string(project['description'])}",
        f"readme = {_toml_string(project['readme'])}",
        f"license = {_toml_string(project['license'])}",
        f"license-files = {_toml_array(list(project['license-files']))}",
        f"requires-python = {_toml_string(project['requires-python'])}",
    ]
    if classifiers := project.get("classifiers"):
        lines.append(f"classifiers = {_toml_array(list(classifiers))}")
    lines.append(f"dependencies = {_toml_array(list(project['dependencies']))}")

    if urls := project.get("urls"):
        lines.append("")
        lines.append("[project.urls]")
        for key, value in urls.items():
            lines.append(f"{key} = {_toml_string(value)}")

    lines.extend([
        "",
        "[project.scripts]",
        f"daphnis = {_toml_string(scripts['daphnis'])}",
        "",
        "[build-system]",
        f"requires = {_toml_array(list(build_system['requires']))}",
        f"build-backend = {_toml_string(build_system['build-backend'])}",
        "",
    ])
    rendered = "\n".join(lines)
    parsed = tomllib.loads(rendered)
    if parsed["project"]["version"] != project["version"]:
        raise ValueError("Rendered pyproject.toml version mismatch.")
    return rendered


def _copy_cli_package(src_package: Path, dst_package: Path) -> None:
    def ignore(directory: str, names: list[str]) -> set[str]:
        current = Path(directory)
        ignored: set[str] = set()
        for name in names:
            if (
                name in _EXCLUDED_FILE_NAMES
                or name.startswith(".env")
                or name == "__pycache__"
                or Path(name).suffix in _EXCLUDED_SUFFIXES
                or (current == src_package and name in _EXCLUDED_PACKAGE_DIRS)
            ):
                ignored.add(name)
        return ignored

    shutil.copytree(src_package, dst_package, ignore=ignore)


def build_cli_distributions(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    pyproject_path = repo_root / "pyproject.toml"
    source = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = source["project"]["version"]

    license_path = repo_root / "LICENSE"
    readme_path = repo_root / source["project"]["readme"]
    src_package = repo_root / "src" / "daphnis"
    for required in (license_path, readme_path, src_package):
        if not required.exists():
            raise FileNotFoundError(f"Required release input is missing: {required}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("daphnis-*"):
        if stale.is_file():
            stale.unlink()

    with tempfile.TemporaryDirectory(prefix="daphnis-cli-build-") as temp:
        staging = Path(temp) / "staging"
        staging.mkdir()
        (staging / "pyproject.toml").write_text(_render_cli_pyproject(source), encoding="utf-8")
        shutil.copy2(license_path, staging / "LICENSE")
        shutil.copy2(readme_path, staging / readme_path.name)
        _copy_cli_package(src_package, staging / "src" / "daphnis")

        subprocess.run(
            ["uv", "build", "--sdist", "--out-dir", str(out_dir), str(staging)],
            check=True,
        )
        sdist = out_dir / f"daphnis-{version}.tar.gz"
        if not sdist.is_file():
            raise FileNotFoundError(f"Expected sdist was not produced: {sdist}")

        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(sdist)],
            check=True,
        )
        wheel = out_dir / f"daphnis-{version}-py3-none-any.whl"
        if not wheel.is_file():
            raise FileNotFoundError(f"Expected wheel was not produced: {wheel}")

    return sdist, wheel


def main(argv: list[str] | None = None) -> int:
    repo_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build CLI-only Daphnis sdist and wheel.")
    parser.add_argument("--repo-root", type=Path, default=repo_default)
    parser.add_argument("--out-dir", type=Path, default=repo_default / "dist")
    args = parser.parse_args(argv)

    sdist, wheel = build_cli_distributions(args.repo_root.resolve(), args.out_dir.resolve())
    print(f"Built sdist: {sdist}")
    print(f"Built wheel: {wheel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
