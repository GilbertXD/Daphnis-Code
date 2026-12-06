"""Run Daphnis test suites separated by Core/CLI and Web boundaries."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

_WEB_TEST_FILES = frozenset({"test_web.py", "test_memory.py"})
_WEB_EXTRA_TEST_NAMES = ("test_mcp.MCPTests.test_streamable_http_auth_and_lifecycle",)


def _build_suite(tests_dir: Path, suite_name: str) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    if suite_name == "all":
        return loader.discover(str(tests_dir), pattern="test_*.py")

    suite = unittest.TestSuite()
    if suite_name == "web":
        for filename in sorted(_WEB_TEST_FILES):
            suite.addTests(loader.loadTestsFromName(Path(filename).stem))
        for test_name in _WEB_EXTRA_TEST_NAMES:
            suite.addTests(loader.loadTestsFromName(test_name))
        return suite

    for path in sorted(tests_dir.glob("test_*.py")):
        if path.name in _WEB_TEST_FILES:
            continue
        suite.addTests(loader.loadTestsFromName(path.stem))
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Daphnis unit tests by suite.")
    parser.add_argument("--suite", choices=("core", "web", "all"), default="all")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    tests_dir = repo_root / "tests"
    sys.path.insert(0, str(tests_dir))

    suite = _build_suite(tests_dir, args.suite)
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
