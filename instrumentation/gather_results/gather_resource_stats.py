#!/usr/bin/env python3
import os
import re
import csv
import sys
import argparse
from collections import defaultdict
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
VALID_VIVADO_CONFIGS = ('default', 'congestion', 'timing')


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


def print_missing_base_warning(missing_experiments, base_csv):
    """Print a comprehensive warning for hardware designs absent from the base CSV."""
    if not missing_experiments:
        return

    print("\n" + "=" * 80)
    print(
        f"[WARNING] {len(missing_experiments)} GEMM experiment(s) exist in the "
        f"hardware-designs directory but are missing from base CSV '{base_csv}'."
    )
    print("[WARNING] These experiments will not be included in the output:")
    for exp in missing_experiments:
        print(f"  - {exp}")
    print("=" * 80 + "\n")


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
            if name == 'SLICE':
                stats_abs[f'{prefix}_SLICE_abs'] = clean_number(cols[1], int)
                stats_pct[f'{prefix}_SLICE_pct'] = clean_number(cols[5], float)
            elif name == 'CLB LUTs':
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


def parse_vivado_config(runs_csv_filepath):
    """
    Parses runs.csv produced by tools/all_retiming.py and extracts the
    winning Vivado link configuration ('default', 'congestion', or 'timing').
    """
    winning_strategy = None
    with open(runs_csv_filepath, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'strategy' not in reader.fieldnames:
            raise ValueError("runs.csv is missing required 'strategy' column")
        for row in reader:
            status = (row.get('status') or '').strip().lower()
            strategy = (row.get('strategy') or '').strip().lower()
            if status == 'succeeded':
                if strategy not in VALID_VIVADO_CONFIGS:
                    raise ValueError(
                        f"Unexpected vivado_config strategy '{strategy}' in runs.csv; "
                        f"expected one of {', '.join(VALID_VIVADO_CONFIGS)}"
                    )
                winning_strategy = strategy

    if winning_strategy is None:
        return {}
    return {'vivado_config': winning_strategy}


def parse_timing_summary(rpt_filepath):
    """Parses the Design Timing Summary table from post_impl/timing_setup_summary.rpt."""
    with open(rpt_filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    block = content.split('| Design Timing Summary', 1)
    if len(block) < 2:
        return {}

    columns = (
        ('post_impl_WNS_ns', float),
        ('post_impl_TNS_ns', float),
        ('post_impl_TNS_failing_endpoints', int),
        ('post_impl_TNS_total_endpoints', int),
        ('post_impl_WPWS_ns', float),
        ('post_impl_TPWS_ns', float),
        ('post_impl_TPWS_failing_endpoints', int),
        ('post_impl_TPWS_total_endpoints', int),
    )
    lines = block[1].splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith('WNS(ns)') and i + 2 < len(lines):
            values = lines[i + 2].split()
            if len(values) == len(columns):
                try:
                    return {
                        name: dtype(value)
                        for (name, dtype), value in zip(columns, values)
                    }
                except ValueError:
                    break
    return {}


# ==========================================
# Post-implementation hierarchical utilization
# ==========================================

# Values in the Vivado report are inclusive of each instance's descendants.
# Consequently, never add parent and child rows to obtain a component total.
# Use non-parenthesized instance rows: "(..._U0)" is an internal child,
# not another physical instance.
POST_IMPL_METRICS = ('LUT', 'FF', 'BRAM', 'URAM', 'DSP')

POST_IMPL_SINGLE_COMPONENTS = (
    'kernel_nlp',
    'load_vA_for_task1',
    'load_vB_for_task1',
    'store_vC_for_task1',
    'FT0_level0',
    'FT0_level1',
    'compute_FT0_level1',
    'task0_intra',
    'task1_intra',
    'read_A_FT0',
    'read_B_FT0',
    'write_C_FT0',
    'kernel_vA_for_task1_m_axi',
    'kernel_vB_for_task1_m_axi',
    'kernel_vC_for_task1_m_axi',
    'gmem0_m_axi',
    'gmem1_m_axi',
    'gmem2_m_axi',
)

# Repeated FIFO classes. Their columns describe PER-INSTANCE MEANS, rather than totals.
POST_IMPL_AVERAGE_COMPONENTS = (
    'fifo_A_from_off_chip_to_S1',
    'fifo_B_from_off_chip_to_S1',
    'fifo_C_to_off_chip',
)


def _matches_hls_instance(instance, component):
    """Match an HLS dataflow (_U0) or non-dataflow (grp_..._fu_N) instance without matching inner loops."""
    if re.fullmatch(rf'{re.escape(component)}(?:_\d+)*(?:_U\d*)?', instance):
        return True
    if re.fullmatch(rf'grp_{re.escape(component)}(?:_\d+)*_fu_\d+', instance):
        return True
    return False


def _component_from_instance(instance):
    """Map an HLS/Vivado hierarchical INSTANCE name to a stable CSV key."""
    if instance == 'kernel_nlp' or re.fullmatch(r'kernel_nlp_\d+', instance):
        return 'kernel_nlp'

    for component in POST_IMPL_AVERAGE_COMPONENTS:
        if not instance.startswith('grp_') and (
            instance == component or instance.startswith(component + '_')
        ):
            return component

    for component in POST_IMPL_SINGLE_COMPONENTS:
        if component == 'kernel_nlp':
            continue
        if _matches_hls_instance(instance, component):
            return component

    return None


def _hierarchy_rows(rpt_filepath):
    """Yield (depth, instance, resource values) from Vivado hierarchy table.

    Match column names, not character offsets. This remains correct if
    Vivado changes the width of the ASCII-formatted table.
    """
    header = None
    required = ('Instance', 'Total LUTs', 'FFs', 'RAMB36', 'RAMB18',
                'URAM', 'DSP Blocks')
    with open(rpt_filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.lstrip().startswith('|'):
                continue
            cells = line.strip().strip('|').split('|')
            if header is None:
                names = [c.strip() for c in cells]
                if all(name in names for name in required):
                    header = {name: names.index(name) for name in required}
                continue
            if len(cells) <= max(header.values()):
                continue
            raw_instance = cells[header['Instance']]
            instance = raw_instance.strip()
            if not instance or instance.startswith('('):
                continue
            try:
                values = {
                    key: int(cells[header[column]].strip().replace(',', ''))
                    for key, column in (
                        ('LUT', 'Total LUTs'), ('FF', 'FFs'),
                        ('RAMB36', 'RAMB36'), ('RAMB18', 'RAMB18'),
                        ('URAM', 'URAM'), ('DSP', 'DSP Blocks'),
                    )
                }
            except ValueError:
                continue  # Header, divider, or a non-numeric summary row.
            values['BRAM'] = values.pop('RAMB18') + 2 * values.pop('RAMB36')
            depth = len(raw_instance) - len(raw_instance.lstrip())
            yield depth, instance, values


def parse_post_impl_hierarchy(rpt_filepath):
    """Parse post_impl/utilization.rpt into per-component resource columns.

    Single components get ``post_impl_<name>_<metric>_abs``. Repeated
    FIFO instances get ``post_impl_<name>_<metric>_avg`` plus a ``_count``
    column. BRAM uses RAMB18-equivalent units (RAMB18 + 2*RAMB36).
    Missing components are left blank in the output CSV, not reported as zero.
    """
    totals = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    row_count = 0
    for _depth, instance, values in _hierarchy_rows(rpt_filepath):
        row_count += 1
        component = _component_from_instance(instance)
        if component is None:
            continue
        counts[component] += 1
        for metric in POST_IMPL_METRICS:
            totals[component][metric] += values[metric]

    if not row_count:
        raise ValueError('No hierarchical utilization rows found in report')

    stats = {}
    for component in (*POST_IMPL_SINGLE_COMPONENTS, *POST_IMPL_AVERAGE_COMPONENTS):
        count = counts[component]
        stats[f'post_impl_{component}_count'] = count
        for metric in POST_IMPL_METRICS:
            suffix = 'avg' if component in POST_IMPL_AVERAGE_COMPONENTS else 'abs'
            col = f'post_impl_{component}_{metric}_{suffix}'
            if not count:
                stats[col] = float('nan')
            elif component in POST_IMPL_AVERAGE_COMPONENTS:
                stats[col] = totals[component][metric] / count
            else:
                stats[col] = int(totals[component][metric])
    return stats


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
        '--base-csv',
        default=None,
        help="Optional analytical-model CSV containing an Experiment column."
    )
    parser.add_argument(
        '--save-missing',
        action='store_true',
        help="Keep base-CSV experiments and existing stats not updated by this run."
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Also extract per-component resource usage from post_impl/utilization.rpt; average repeated FIFO instances.'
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
    df_base = None
    if args.base_csv is not None:
        if not os.path.isfile(args.base_csv):
            print(f"[Error] Base CSV '{args.base_csv}' does not exist.")
            return

        df_base = pd.read_csv(args.base_csv)
        if 'Experiment' not in df_base.columns:
            print(f"[Error] Base CSV '{args.base_csv}' does not contain an 'Experiment' column.")
            return

        base_experiments = set(df_base['Experiment'].astype(str))
        missing_experiments = [
            exp for exp in hw_experiments if exp not in base_experiments
        ]
        print_missing_base_warning(missing_experiments, args.base_csv)

        matched_experiments = [
            exp for exp in hw_experiments if exp in base_experiments
        ]

        if not matched_experiments:
            if args.save_missing:
                df_base.to_csv(args.output, index=False)
                print(f"Saved base CSV unchanged to '{args.output}'.")
                return
            print("No hardware experiments were found in the base CSV.")
            return
    else:
        matched_experiments = hw_experiments
        if not matched_experiments:
            print("No hardware experiments were found.")
            return

    results = []

    # Iterate over hardware experiments
    for exp in matched_experiments:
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
        timing_rpt = os.path.join(
            base_vitis_dir, 'reports', 'link', 'post_impl', 'timing_setup_summary.rpt'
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

        # 4. Post-implementation timing summary
        if os.path.exists(timing_rpt):
            try:
                exp_stats.update(parse_timing_summary(timing_rpt))
            except Exception as e:
                print(f"  -> [WARNING] Error parsing timing summary report: {e}")
        else:
            print(f"  -> [MISSING] Timing summary report not found: {timing_rpt}")

        # 5. Vivado link configuration from runs.csv
        runs_csv = os.path.join(exp_dir, 'runs.csv')
        if os.path.isfile(runs_csv):
            try:
                vivado_stats = parse_vivado_config(runs_csv)
                if vivado_stats:
                    exp_stats.update(vivado_stats)
                else:
                    print(f"  -> [WARNING] No succeeded run in runs.csv: {runs_csv}")
            except Exception as e:
                print(f"  -> [WARNING] Error parsing runs.csv: {e}")
        else:
            print(f"  -> [MISSING] runs.csv not found: {runs_csv}")

        # 6. Optional post-route hierarchical utilization
        if args.verbose:
            hierarchy_rpt = os.path.join(
                base_vitis_dir, 'reports', 'link', 'post_impl', 'utilization.rpt'
            )
            if os.path.isfile(hierarchy_rpt):
                try:
                    exp_stats.update(parse_post_impl_hierarchy(hierarchy_rpt))
                except (OSError, ValueError) as e:
                    print(f'  -> [WARNING] Could not parse hierarchical utilization: {e}')
            else:
                print(f'  -> [MISSING] Hierarchical utilization report not found: {hierarchy_rpt}')

        results.append(exp_stats)

    df_new = pd.DataFrame(results)

    if df_base is None:
        df_final = df_new
    elif args.save_missing:
        # Keep the complete base CSV and update only freshly gathered values.
        df_final = df_base.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        for col in df_new.columns:
            if col not in df_final.columns:
                df_final[col] = pd.Series(pd.NA, index=df_final.index, dtype='object')
            elif (
                df_final[col].isna().all()
                and df_final[col].dtype != df_new[col].dtype
            ):
                df_final[col] = df_final[col].astype('object')

        df_final.update(df_new)
        df_final.reset_index(inplace=True)
    else:
        # Keep only experiments represented in hw_designs_dir.
        df_base_filtered = df_base[
            df_base['Experiment'].astype(str).isin(matched_experiments)
        ].copy()

        df_final = df_base_filtered.merge(
            df_new,
            on='Experiment',
            how='left',
            sort=False
        )

    df_final.to_csv(args.output, index=False)

    print(
        f"\nDone! Gathered resource stats for {len(results)} experiments "
        f"and saved to '{args.output}'."
    )


if __name__ == "__main__":
    main()
