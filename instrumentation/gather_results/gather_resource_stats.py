#!/usr/bin/env python3
import os
import re
import sys
import argparse
from pathlib import Path
import pandas as pd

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

try:
    import ascii_to_markdown
except ImportError:
    print("[Error] ascii_to_markdown.py not found in the same directory.")
    print("Please ensure it is placed alongside this script.")
    exit(1)


DEVICE_CHOICES = sorted(discover_device_hw_info_paths().keys())


# ==========================================
# Utility Functions
# ==========================================

def clean_number(val, dtype=float):
    """
    Safely converts strings with approximate symbols (~0),
    percentages, or dashes into numerical formats.
    """
    if isinstance(val, str):
        val = val.replace('~', '').replace('%', '').strip()
        if not val or val == '-':
            return 0 if dtype == int else 0.0
    try:
        return dtype(val)
    except ValueError:
        return 0 if dtype == int else 0.0


def extract_md_table_row(content, header):
    """
    Finds a specific markdown header, skips the table header text and the
    formatting separator (|---|---|), and returns the columns of the first data row.
    """
    idx = content.find(header)
    if idx == -1:
        return None

    lines = content[idx:].splitlines()
    found_separator = False

    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('### '):
            break

        if stripped.startswith('|'):
            chars = set(stripped)
            if chars <= set('|- '):
                found_separator = True
                continue

            if found_separator:
                return [c.strip() for c in stripped.strip('|').split('|')]

    return None


def get_hw_experiments(hw_designs_dir):
    """Returns hardware experiment directories found directly under hw_designs_dir."""
    return sorted(
        exp for exp in os.listdir(hw_designs_dir)
        if (exp.startswith('kernel_nlp_') or exp.startswith('gemm_'))
        and os.path.isdir(os.path.join(hw_designs_dir, exp))
    )


# ==========================================
# Parsing Functions
# ==========================================

def parse_hls_report(md_filepath):
    """
    Parses the Markdown-converted HLS report (kernel_nlp_csynth.rpt).
    Extracts Timing, Latency, and Utilization estimates.
    """
    stats = {}
    with open(md_filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    # a) Timing
    timing_cols = extract_md_table_row(
        content,
        '### Performance Estimates > Timing > Summary'
    )
    if timing_cols and len(timing_cols) >= 3:
        stats['hls_target_clock_ns'] = clean_number(
            re.sub(r'[^\d\.\~]', '', timing_cols[1]),
            float
        )
        stats['hls_estimated_clock_ns'] = clean_number(
            re.sub(r'[^\d\.\~]', '', timing_cols[2]),
            float
        )

    # b) Latency
    latency_cols = extract_md_table_row(
        content,
        '### Performance Estimates > Latency > Summary'
    )
    if latency_cols and len(latency_cols) >= 2:
        stats['hls_latency_min_cycles'] = clean_number(
            re.sub(r'[^\d\~]', '', latency_cols[0]),
            int
        )
        stats['hls_latency_max_cycles'] = clean_number(
            re.sub(r'[^\d\~]', '', latency_cols[1]),
            int
        )

    # c) Utilization
    util_block = re.search(
        r'### Utilization Estimates > Summary(.*?)(?:###|\Z)',
        content,
        re.DOTALL
    )
    if util_block:
        for line in util_block.group(1).splitlines():
            if line.lstrip().startswith('| Total |'):
                cols = [c.strip() for c in line.split('|')][1:-1]
                if len(cols) >= 6:
                    stats['hls_BRAM_total'] = clean_number(cols[1], int)
                    stats['hls_DSP_total'] = clean_number(cols[2], int)
                    stats['hls_FF_total'] = clean_number(cols[3], int)
                    stats['hls_LUT_total'] = clean_number(cols[4], int)
                    stats['hls_URAM_total'] = clean_number(cols[5], int)
            elif line.lstrip().startswith('| Utilization (%) |'):
                cols = [c.strip() for c in line.split('|')][1:-1]
                if len(cols) >= 6:
                    stats['hls_BRAM_pct'] = clean_number(cols[1], float)
                    stats['hls_DSP_pct'] = clean_number(cols[2], float)
                    stats['hls_FF_pct'] = clean_number(cols[3], float)
                    stats['hls_LUT_pct'] = clean_number(cols[4], float)
                    stats['hls_URAM_pct'] = clean_number(cols[5], float)

    return stats


def parse_system_estimate(xtxt_filepath):
    """
    Parses the system_estimate_kernel_nlp.xtxt file.
    Extracts the sys_est_freq_MHz.
    """
    stats = {}
    with open(xtxt_filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.strip().split()
            # Expected kernel_nlp row, for example:
            # kernel_nlp_1 kernel_nlp kernel_nlp 250 342.465759
            if (
                len(parts) >= 5
                and parts[1] == 'kernel_nlp'
                and parts[2] == 'kernel_nlp'
            ):
                stats['sys_est_freq_MHz'] = clean_number(parts[4], float)
                break
    return stats


def parse_impl_report(rpt_filepath, prefix):
    """
    Generic parser for implementation reports (routed, placed).
    Extracts CLB, BLOCKRAM, and ARITHMETIC statistics with a customized prefix.
    Groups _abs columns consecutively, followed by _pct columns.
    """
    stats_abs = {}
    stats_pct = {}
    with open(rpt_filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    current_section = None
    for line in lines:
        stripped = line.strip()

        if stripped.startswith('2. CLB Distribution'):
            current_section = 'CLB'
        elif stripped.startswith('3. BLOCKRAM'):
            current_section = 'BRAM'
        elif stripped.startswith('4. ARITHMETIC'):
            current_section = 'ARITH'

        if not stripped.startswith('|'):
            continue

        cols = [c.strip() for c in stripped.split('|')][1:-1]
        if not cols or len(cols) < 6:
            continue

        name = cols[0]

        if current_section == 'CLB':
            if name == 'CLB LUTs':
                stats_abs[f'{prefix}_LUT_abs'] = clean_number(cols[1], int)
                stats_pct[f'{prefix}_LUT_pct'] = clean_number(cols[5], float)
            elif name == 'CLB Registers':
                stats_abs[f'{prefix}_FF_abs'] = clean_number(cols[1], int)
                stats_pct[f'{prefix}_FF_pct'] = clean_number(cols[5], float)

        elif current_section == 'BRAM':
            if name == 'Block RAM Tile':
                # Preserve the original script's convention.
                stats_abs[f'{prefix}_BRAM_abs'] = int(clean_number(cols[1], float) * 2)
                stats_pct[f'{prefix}_BRAM_pct'] = clean_number(cols[5], float)
            elif name == 'URAM':
                stats_abs[f'{prefix}_URAM_abs'] = clean_number(cols[1], int)
                stats_pct[f'{prefix}_URAM_pct'] = clean_number(cols[5], float)

        elif current_section == 'ARITH':
            if name == 'DSP Slices':
                stats_abs[f'{prefix}_DSP_abs'] = clean_number(cols[1], int)
                stats_pct[f'{prefix}_DSP_pct'] = clean_number(cols[5], float)

    return {**stats_abs, **stats_pct}


# ==========================================
# Main Orchestration
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Gather resource & performance stats from kernel_nlp builds."
    )
    parser.add_argument(
        '--hw-designs-dir',
        required=True,
        help="Path to the hardware designs directory."
    )
    parser.add_argument(
        '--output',
        default='resources_stats.csv',
        help="Output CSV filename."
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

    if not os.path.isdir(args.hw_designs_dir):
        print(f"[Error] Directory '{args.hw_designs_dir}' does not exist.")
        return

    hw_experiments = get_hw_experiments(args.hw_designs_dir)

    if not hw_experiments:
        print("No hardware experiments were found.")
        return

    results = []

    # Iterate over all hardware experiments found in hw_designs_dir.
    for exp in hw_experiments:
        exp_dir = os.path.join(args.hw_designs_dir, exp)

        base_vitis_dir = os.path.join(
            exp_dir,
            f'_x.hw.{platform_xsa}'
        )

        if not os.path.exists(base_vitis_dir):
            print(f"  -> [MISSING] Vitis directory not found for: {exp}")
            results.append({'Experiment': exp})
            continue

        print(f"Processing resources for: {exp}")
        exp_stats = {'Experiment': exp}

        # kernel_nlp report paths
        hls_rpt = os.path.join(
            base_vitis_dir,
            'reports',
            'kernel_nlp',
            'hls_reports',
            'kernel_nlp_csynth.rpt'
        )

        # The tree contains this report under reports/link. Some Vitis runs
        # also place a copy under reports/kernel_nlp, so use that as fallback.
        sys_est_candidates = [
            os.path.join(
                base_vitis_dir,
                'reports',
                'link',
                'system_estimate_kernel_nlp.xtxt'
            ),
            os.path.join(
                base_vitis_dir,
                'reports',
                'kernel_nlp',
                'system_estimate_kernel_nlp.xtxt'
            ),
        ]
        sys_est_rpt = next(
            (path for path in sys_est_candidates if os.path.exists(path)),
            sys_est_candidates[0]
        )

        imp_dir = os.path.join(
            base_vitis_dir,
            'reports',
            'link',
            'imp'
        )
        impl_routed_rpt = os.path.join(
            imp_dir,
            'impl_1_full_util_routed.rpt'
        )
        impl_placed_rpt = os.path.join(
            imp_dir,
            'impl_1_full_util_placed.rpt'
        )

        # 1. HLS csynth report
        if os.path.exists(hls_rpt):
            try:
                md_path = ascii_to_markdown.convert_file(hls_rpt)
                exp_stats.update(parse_hls_report(md_path))
            except Exception as e:
                print(f"  -> [WARNING] Error converting or parsing HLS report: {e}")
        else:
            print(f"  -> [MISSING] HLS report not found: {hls_rpt}")

        # 2. System estimate report
        if os.path.exists(sys_est_rpt):
            try:
                exp_stats.update(parse_system_estimate(sys_est_rpt))
            except Exception as e:
                print(f"  -> [WARNING] Error parsing system estimate report: {e}")
        else:
            print(f"  -> [MISSING] System estimate report not found: {sys_est_rpt}")

        # 3. Implementation Reports
        for rpt_path, prefix in [
            (impl_routed_rpt, 'impl_full_routed'),
            (impl_placed_rpt, 'impl_full_placed'),
        ]:
            if os.path.exists(rpt_path):
                try:
                    exp_stats.update(parse_impl_report(rpt_path, prefix))
                except Exception as e:
                    print(f"  -> [WARNING] Error parsing {prefix} report: {e}")
            else:
                print(f"  -> [MISSING] {prefix} report not found: {rpt_path}")

        results.append(exp_stats)

    df_final = pd.DataFrame(results)
    df_final.to_csv(args.output, index=False)

    print(
        f"\nDone! Gathered resource stats for {len(results)} experiments "
        f"and saved to '{args.output}'."
    )


if __name__ == "__main__":
    main()
