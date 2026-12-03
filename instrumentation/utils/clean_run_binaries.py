#!/usr/bin/env python3
import os
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Clean up executables and xclbin files from experiment directories to save space."
    )
    parser.add_argument(
        '--runs-dir',
        required=True,
        help="Path to the directory containing the experiment runs."
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Show files that would be deleted without removing them."
    )
    args = parser.parse_args()

    # Validate target directory
    if not os.path.isdir(args.runs_dir):
        print(f"[Error] Runs directory '{args.runs_dir}' does not exist.")
        return

    print(f"Scanning directory for cleanup: {args.runs_dir}\n")

    processed_count = 0
    deleted_files_count = 0

    # Iterate over all items in the runs directory
    for exp in sorted(os.listdir(args.runs_dir)):
        exp_dir = os.path.join(args.runs_dir, exp)

        # We only care about directories
        if not os.path.isdir(exp_dir):
            continue

        # Define target files to delete
        target_exe = os.path.join(exp_dir, 'kernel_nlp_host.exe')
        target_xclbin = os.path.join(exp_dir, 'kernel_nlp.xclbin')

        # If neither file exists, it's already clean, so skip quietly
        if not os.path.exists(target_exe) and not os.path.exists(target_xclbin):
            continue

        print(f"Cleaning: {exp}")

        # 1. Delete the host executable
        if os.path.exists(target_exe):
            if args.dry_run:
                print("  -> [DRY RUN] Would delete kernel_nlp_host.exe")
                deleted_files_count += 1
            else:
                try:
                    os.remove(target_exe)
                    print("  -> [OK] Deleted kernel_nlp_host.exe")
                    deleted_files_count += 1
                except Exception as e:
                    print(f"  -> [ERROR] Failed to delete kernel_nlp_host.exe: {e}")
        else:
            print("  -> [MISSING] Executable not found (already deleted?): kernel_nlp_host.exe")

        # 2. Delete the xclbin file
        if os.path.exists(target_xclbin):
            if args.dry_run:
                print("  -> [DRY RUN] Would delete kernel_nlp.xclbin")
                deleted_files_count += 1
            else:
                try:
                    os.remove(target_xclbin)
                    print("  -> [OK] Deleted kernel_nlp.xclbin")
                    deleted_files_count += 1
                except Exception as e:
                    print(f"  -> [ERROR] Failed to delete kernel_nlp.xclbin: {e}")
        else:
            print("  -> [MISSING] xclbin not found (already deleted?): kernel_nlp.xclbin")

        processed_count += 1
        print("-" * 60)

    action_verb = "Matched" if args.dry_run else "Deleted"
    print(
        f"\nDone! Processed {processed_count} experiments and {action_verb.lower()} "
        f"{deleted_files_count} large files in '{args.runs_dir}'."
    )


if __name__ == "__main__":
    main()
