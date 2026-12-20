from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / "repo_snapshot.txt"

# Folders completely excluded from both tree and code dump
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "demo_clips", "demo_recorder"}

# Files to exclude from dumping (including this script and its output)
SKIP_FILES = {Path(__file__).name, OUTPUT_FILE.name}

# Text/code extensions to include in full
INCLUDE_EXTS = {
    ".py", ".json", ".md", ".txt", ".bat", ".sh",
    ".html", ".css", ".js", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".gitignore"
}

MAX_FILE_BYTES = 500_000  # Skip unexpectedly huge generated files


def fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def build_tree(base: Path) -> list[str]:
    lines = [f"{base.name}/"]
    for path in sorted(base.rglob("*")):
        rel = path.relative_to(base)
        if any(part in SKIP_DIRS for part in rel.parts) or path.name in SKIP_FILES:
            continue
        indent = "  " * (len(rel.parts) - 1)
        if path.is_dir():
            lines.append(f"{indent}|-- {path.name}/")
        else:
            lines.append(f"{indent}|-- {path.name} ({fmt_size(path.stat().st_size)})")
    return lines


def main() -> None:
    sections: list[str] = []
    sections.append("=" * 80)
    sections.append("PROJECT DIRECTORY TREE (Excludes .venv, demo_clips, demo_recorder)")
    sections.append("=" * 80)
    sections.extend(build_tree(ROOT))
    sections.append("")

    included_count = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_dir() or any(part in SKIP_DIRS for part in rel.parts) or path.name in SKIP_FILES:
            continue

        is_text_ext = path.suffix.lower() in INCLUDE_EXTS or path.name in {".gitignore", "Dockerfile", "Makefile"}
        if not is_text_ext:
            continue

        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            sections.append(f"\n[SKIPPED LARGE FILE: {rel.as_posix()} ({fmt_size(size)})]\n")
            continue

        content = path.read_text(encoding="utf-8", errors="replace")
        sections.append("=" * 80)
        sections.append(f"FILE: {rel.as_posix()} ({fmt_size(size)})")
        sections.append("=" * 80)
        sections.append(content.rstrip())
        sections.append("")
        included_count += 1

    OUTPUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    print(f"Done! Exported {included_count} files into: {OUTPUT_FILE}")
    print(f"Snapshot size: {fmt_size(OUTPUT_FILE.stat().st_size)}")


if __name__ == "__main__":
    main()