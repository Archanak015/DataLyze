"""
Repository code quality, syntax, and formatting checker for DataLyze.
Supports:
  --check   Verify formatting & syntax (default, non-destructive)
  --fix     Strip UTF-8 BOMs and trailing whitespace on source files
"""

import argparse
import os
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"node_modules", "venv", ".git", "__pycache__", "dist", "uploads"}
TEXT_EXTS = {".js", ".jsx", ".py", ".json", ".css", ".html", ".md", ".txt"}


def iter_source_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() in TEXT_EXTS:
                yield p


def check_or_fix_formatting(fix: bool) -> list[str]:
    issues = []
    for path in iter_source_files():
        raw = path.read_bytes()
        changed = False

        if raw.startswith(b"\xef\xbb\xbf"):
            if fix:
                raw = raw[3:]
                changed = True
            else:
                issues.append(f"UTF-8 BOM detected: {path.relative_to(ROOT)}")

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            issues.append(f"Invalid UTF-8 in {path.relative_to(ROOT)}: {exc}")
            continue

        lines = text.splitlines(keepends=False)
        trailing = [idx + 1 for idx, line in enumerate(lines) if line != line.rstrip(" \t")]
        if trailing:
            if fix:
                cleaned = "\n".join(line.rstrip(" \t") for line in lines)
                if text.endswith(("\n", "\r\n")):
                    cleaned += "\n"
                raw = cleaned.encode("utf-8")
                changed = True
            else:
                issues.append(
                    f"Trailing whitespace in {path.relative_to(ROOT)} (lines {trailing[:5]})"
                )

        if fix and changed:
            path.write_bytes(raw)

    return issues


def check_syntax() -> list[str]:
    issues = []
    for path in iter_source_files():
        rel = path.relative_to(ROOT)
        if path.suffix == ".py":
            try:
                py_compile.compile(str(path), doraise=True)
            except py_compile.PyCompileError as exc:
                issues.append(f"Python syntax error in {rel}: {exc}")
        elif path.suffix == ".js":
            res = subprocess.run(
                ["node", "--check", str(path)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                issues.append(f"JS syntax error in {rel}: {res.stderr.strip()}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="DataLyze quality & formatting check")
    parser.add_argument("--fix", action="store_true", help="Auto-fix formatting issues")
    args = parser.parse_args()

    fmt_issues = check_or_fix_formatting(fix=args.fix)
    syntax_issues = check_syntax()
    all_issues = fmt_issues + syntax_issues

    if all_issues:
        for item in all_issues:
            print(f"[QUALITY ERROR] {item}", file=sys.stderr)
        return 1

    print("DataLyze quality, syntax, and formatting checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
