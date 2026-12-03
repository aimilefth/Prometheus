#!/usr/bin/env python3
import argparse
import os


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find gemm* run directories and remove CSV files "
            "and xrt.run_summary files directly inside them."
        )
    )
    parser.add_argument(
        "root_dir",
        nargs="?",
        default=".",
        help="Root directory to search recursively (default: current directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show files that would be removed without deleting them.",
    )
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root_dir)

    if not os.path.isdir(root_dir):
        print(f"[ERROR] Directory does not exist: {root_dir}")
        return 1

    gemm_dir_count = 0
    removed_count = 0
    error_count = 0

    for current_dir, _, filenames in os.walk(root_dir):
        if not os.path.basename(current_dir).startswith("gemm"):
            continue

        gemm_dir_count += 1

        for filename in filenames:
            if not (filename.endswith(".csv") or filename == "xrt.run_summary"):
                continue

            file_path = os.path.join(current_dir, filename)

            if args.dry_run:
                print(f"[DRY RUN] Would remove: {file_path}")
                removed_count += 1
                continue

            try:
                os.remove(file_path)
                print(f"[REMOVED] {file_path}")
                removed_count += 1
            except OSError as e:
                print(f"[ERROR] Could not remove '{file_path}': {e}")
                error_count += 1

    print()
    print(f"GEMM directories found: {gemm_dir_count}")
    print(f"{'Files matched' if args.dry_run else 'Files removed'}: {removed_count}")
    print(f"Errors:                 {error_count}")

    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
