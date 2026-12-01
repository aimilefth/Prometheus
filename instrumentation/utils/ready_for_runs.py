#!/usr/bin/env python3
import os
import sys
import shutil
import argparse
from pathlib import Path

PROMETHEUS_ROOT = Path(__file__).resolve().parents[2]
if str(PROMETHEUS_ROOT) not in sys.path:
    sys.path.insert(0, str(PROMETHEUS_ROOT))

from dse.hw_info import (
    DEFAULT_DEVICE,
    discover_device_hw_info_paths,
    load_hw_info,
    resolve_hw_info_path,
    resolve_platform_xsa,
)

DEVICE_CHOICES = sorted(discover_device_hw_info_paths().keys())


def main():
    parser = argparse.ArgumentParser(
        description="Extract executables, xclbin files, and xrt.ini files to prepare for board runs."
    )
    parser.add_argument(
        '--hw-designs-dir',
        required=True,
        help="Path to the hardware designs directory."
    )
    parser.add_argument(
        '--output-dir',
        required=True,
        help="Path to the output directory (can already exist)."
    )
    parser.add_argument(
        '--device',
        choices=DEVICE_CHOICES,
        default=DEFAULT_DEVICE,
        help=f"Target device (default: {DEFAULT_DEVICE})."
    )
    parser.add_argument(
        '--hw-info-json',
        '--hw-info',
        dest='hw_info_json',
        type=Path,
        default=None,
        help="Optional explicit hw_info.json path; overrides --device."
    )
    args = parser.parse_args()

    try:
        hw_info_path = resolve_hw_info_path(
            hw_info_json=args.hw_info_json,
            device=args.device,
        )
        hw_info = load_hw_info(hw_info_path)
        platform_xsa = resolve_platform_xsa(hw_info, hw_info_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[Error] {exc}")
        return

    # Validate source directory
    if not os.path.isdir(args.hw_designs_dir):
        print(f"[Error] Hardware designs directory '{args.hw_designs_dir}' does not exist.")
        return

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory ready: {args.output_dir}\n")

    processed_count = 0

    # Iterate over all items in the hardware designs directory
    for exp in os.listdir(args.hw_designs_dir):
        exp_dir = os.path.join(args.hw_designs_dir, exp)

        # We only care about directories
        if not os.path.isdir(exp_dir):
            continue

        # Define source paths
        src_exe = os.path.join(exp_dir, 'kernel_nlp_host.exe')
        src_xclbin = os.path.join(
            exp_dir,
            f'build_dir.hw.{platform_xsa}',
            'kernel_nlp.xclbin'
        )
        src_xrt = os.path.join(exp_dir, 'xrt.ini')

        # If none of the files exists, skip quietly
        if (
            not os.path.exists(src_exe)
            and not os.path.exists(src_xclbin)
            and not os.path.exists(src_xrt)
        ):
            continue

        print(f"Preparing: {exp}")

        # Create the specific output subdirectory for this experiment
        dest_dir = os.path.join(args.output_dir, exp)
        os.makedirs(dest_dir, exist_ok=True)

        dest_exe = os.path.join(dest_dir, 'kernel_nlp_host.exe')
        dest_xclbin = os.path.join(dest_dir, 'kernel_nlp.xclbin')
        dest_xrt = os.path.join(dest_dir, 'xrt.ini')

        # 1. Copy the host executable
        if os.path.exists(src_exe):
            try:
                shutil.copy2(src_exe, dest_exe)
                print("  -> [OK] Copied kernel_nlp_host.exe")
            except Exception as e:
                print(f"  -> [ERROR] Failed to copy kernel_nlp_host.exe: {e}")
        else:
            print(f"  -> [MISSING] Source executable not found: {src_exe}")

        # 2. Copy the xclbin file
        if os.path.exists(src_xclbin):
            try:
                shutil.copy2(src_xclbin, dest_xclbin)
                print("  -> [OK] Copied kernel_nlp.xclbin")
            except Exception as e:
                print(f"  -> [ERROR] Failed to copy kernel_nlp.xclbin: {e}")
        else:
            print(f"  -> [MISSING] Source xclbin not found: {src_xclbin}")

        # 3. Copy xrt.ini
        if os.path.exists(src_xrt):
            try:
                shutil.copy2(src_xrt, dest_xrt)
                print("  -> [OK] Copied xrt.ini")
            except Exception as e:
                print(f"  -> [ERROR] Failed to copy xrt.ini: {e}")
        else:
            print(f"  -> [MISSING] Source xrt.ini not found: {src_xrt}")

        processed_count += 1
        print("-" * 60)

    print(
        f"\nDone! Processed {processed_count} experiments "
        f"and stored them in '{args.output_dir}'."
    )


if __name__ == "__main__":
    main()
