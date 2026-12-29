from __future__ import annotations

from pathlib import Path

from notebooks.main import DATA_DIR, OPENML_DATASETS, download_dataset


def _format_size(path: Path) -> str:
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GB"


def main(data_dir: Path = DATA_DIR) -> int:
    failures = 0
    for name in OPENML_DATASETS:
        target_path = data_dir / f"{name}.csv"
        existed = target_path.exists()
        try:
            path = download_dataset(name, data_dir=data_dir)
            status = "exists" if existed else "downloaded"
            print(f"[{status}] {name} -> {path} ({_format_size(path)})")
        except Exception as exc:
            failures += 1
            print(f"[failed] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
