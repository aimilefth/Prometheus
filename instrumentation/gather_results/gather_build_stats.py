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

DEVICE_CHOICES = sorted(discover_device_hw_info_paths().keys())

# ==========================================
# Utility Functions
# ==========================================

def time_to_seconds(time_str):
    """Converts a time string like '2h 58m 52s' or '45m 12s' to total seconds."""
    total = 0
    h_match = re.search(r'(\d+)h', time_str)
    m_match = re.search(r'(\d+)m', time_str)
    s_match = re.search(r'(\d+)s', time_str)

    if h_match:
        total += int(h_match.group(1)) * 3600
    if m_match:
        total += int(m_match.group(1)) * 60
    if s_match:
        total += int(s_match.group(1))

    return total



# ==========================================
# Standalone Parsing Functions
# ==========================================

def get_completion_code(csv_path):
    """
    Reads the memory CSV specifically to find the completion status.
    Returns 0 if 'COMPLETED code 0' is found.
    Returns 2 if 'COMPLETED code 2' is found (and no code 0).
    Returns None if no COMPLETED marker is found.
    """
    completed_codes = []
    with open(csv_path, 'r') as f:
        for line in f:
            match = re.search(r'COMPLETED code (\d+)', line)
            if match:
                completed_codes.append(int(match.group(1)))

    if not completed_codes:
        return None

    if 0 in completed_codes:
        return 0
    elif 2 in completed_codes:
        return 2
    else:
        return completed_codes[-1]


def get_max_runtime_and_memory(csv_path):
    """
    Reads the memory CSV specifically to compute the maximum runtime and memory.
    Returns a tuple: (max_runtime_sec, max_memory_mb)
    """
    max_t, max_m = 0.0, 0.0
    with open(csv_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 2:
                try:
                    t = float(parts[0])
                    m_val = float(parts[1])
                    max_t = max(max_t, t)
                    max_m = max(max_m, m_val)
                except ValueError:
                    pass  # Skip headers or marker lines like '---,RESTARTED'
    return max_t, max_m


def check_xclbin_exists(build_dir):
    """
    Checks if the kernel_nlp.xclbin file exists.
    Returns 0 if it exists, 2 if it does not.
    """
    xclbin_path = os.path.join(build_dir, 'kernel_nlp.xclbin')
    return 0 if os.path.exists(xclbin_path) else 2



def get_vivado_peak_memory(vivado_log_path):
    """
    Parses vivado.log and returns the highest reported peak memory in MB.
    """
    if not os.path.exists(vivado_log_path):
        print(f"  -> [MISSING] Vivado log file does not exist: {vivado_log_path}")
        return None

    max_vivado_mem = 0.0
    with open(vivado_log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.search(r"Memory\s*\(MB\):\s*peak\s*=\s*([\d\.]+)", line)
            if m:
                max_vivado_mem = max(max_vivado_mem, float(m.group(1)))

    if max_vivado_mem > 0:
        return max_vivado_mem

    print(f"  -> [MISSING] Could not find any Vivado Memory peak lines in {vivado_log_path}")
    return None


def get_vpp_total_time(vpp_log_path, stage_name="v++"):
    """
    Parses a v++.log file to extract INFO: [v++ 60-791] Total elapsed time.
    Returns the elapsed time in seconds.
    """
    if not os.path.exists(vpp_log_path):
        print(f"  -> [MISSING] {stage_name} log file does not exist: {vpp_log_path}")
        return None

    with open(vpp_log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if "INFO: [v++ 60-791]" in line:
                m = re.search(r"Total elapsed time:\s*(.*)", line)
                if m:
                    return time_to_seconds(m.group(1).strip())

    print(
        f"  -> [MISSING] Could not find v++ 60-791 total elapsed time "
        f"in {vpp_log_path}"
    )
    return None



def get_hw_experiments(hw_designs_dir):
    """Returns GEMM experiment directories found directly under hw_designs_dir."""
    return sorted(
        exp for exp in os.listdir(hw_designs_dir)
        if exp.startswith('gemm_')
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
# Main Orchestration
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Gather GEMM FPGA compile stats.")
    parser.add_argument('--server', required=True, help="Name of the server where this ran.")
    parser.add_argument('--output', default='build_stats.csv', help="Output CSV filename.")
    parser.add_argument('--mem-logs-dir', default=None, help="Path to the memory logs directory. Default: <parent of hw-designs-dir>/gemm_mem_logs.")
    parser.add_argument('--hw-designs-dir', required=True, help="Path to the hardware designs directory.")
    parser.add_argument(
        '--base-csv',
        required=True,
        help="Analytical-model CSV containing an Experiment column."
    )
    parser.add_argument(
        '--save-missing',
        action='store_true',
        help="Keep base-CSV experiments and existing stats not updated by this run."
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
        print(f"[Error] Hardware designs directory '{args.hw_designs_dir}' not found.")
        return

    if not os.path.isfile(args.base_csv):
        print(f"[Error] Base CSV '{args.base_csv}' not found.")
        return

    # By default, gemm_mem_logs is beside hw_designs_code_0 / hw_designs_code_2.
    if args.mem_logs_dir is None:
        args.mem_logs_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.hw_designs_dir)),
            'gemm_mem_logs'
        )

    if not os.path.isdir(args.mem_logs_dir):
        print(f"[WARNING] Memory logs directory '{args.mem_logs_dir}' not found.")
        print("[WARNING] Orchestrator time and memory columns will be empty.")

    df_base = pd.read_csv(args.base_csv)
    if 'Experiment' not in df_base.columns:
        print(f"[Error] Base CSV '{args.base_csv}' does not contain an 'Experiment' column.")
        return

    hw_experiments = get_hw_experiments(args.hw_designs_dir)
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

    results = []

    # Iterate over hardware experiments that also exist in the analytical-model CSV
    for exp in matched_experiments:
        exp_hw_dir = os.path.join(args.hw_designs_dir, exp)
        print(f"Processing experiment: {exp}")

        mem_log_path = os.path.join(
            args.mem_logs_dir,
            f'{exp}_orchestrator_mem.csv'
        )

        orch_code = None
        max_t, max_m = 0.0, 0.0
        if os.path.exists(mem_log_path):
            orch_code = get_completion_code(mem_log_path)
            max_t, max_m = get_max_runtime_and_memory(mem_log_path)
        else:
            print(f"  -> [MISSING] Orchestrator memory log not found: {mem_log_path}")

        # New project directory paths derived from hw_info DEVICE_PATH
        vitis_dir = os.path.join(
            exp_hw_dir,
            f'_x.hw.{platform_xsa}'
        )
        build_dir = os.path.join(
            exp_hw_dir,
            f'build_dir.hw.{platform_xsa}'
        )

        # Validate completion code against kernel_nlp.xclbin presence
        actual_code = check_xclbin_exists(build_dir)
        if orch_code is not None and actual_code != orch_code:
            print(
                f"  -> [WARNING] Code mismatch! CSV says {orch_code}, "
                f"but kernel_nlp.xclbin presence infers {actual_code}."
            )

        # If no completion marker is available, retain the xclbin-based result.
        final_code = orch_code if orch_code is not None else actual_code

        # New Vitis 2025.2 logs report total compile/link time using
        # INFO: [v++ 60-791] Total elapsed time.
        hls_log = os.path.join(vitis_dir, 'logs', 'kernel_nlp', 'v++.log')
        vpp_log = os.path.join(vitis_dir, 'logs', 'link', 'v++.log')
        vivado_log = os.path.join(vitis_dir, 'logs', 'link', 'vivado.log')

        # HLS compile time is reported by v++ 60-791 in logs/kernel_nlp/v++.log.
        hls_time = get_vpp_total_time(hls_log, stage_name="kernel_nlp compile")
        vivado_mem = get_vivado_peak_memory(vivado_log)

        vpp_time = None
        if final_code == 0:
            vpp_time = get_vpp_total_time(vpp_log, stage_name="Vitis link")

        row_data = {
            'Experiment': exp,
            'server': args.server,
            'code': final_code,
            'hls_total_time_(s)': hls_time,
            'vivado_total_time_(s)': vpp_time,
            'vivado_peak_memory_(MB)': vivado_mem,
            'orch_total_time_(s)': max_t if max_t > 0 else None,
            'orch_peak_memory_(MB)': max_m if max_m > 0 else None
        }

        results.append(row_data)

    df_new = pd.DataFrame(results)

    if args.save_missing:
        # Keep the complete base CSV and update only freshly gathered values.
        df_final = df_base.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        for col in df_new.columns:
            if col not in df_final.columns:
                df_final[col] = pd.NA

        df_final.update(df_new)
        df_final.reset_index(inplace=True)
    else:
        # Existing behavior: keep only experiments represented in hw_designs_dir.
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
        f"\nDone! Gathered build stats for {len(results)} experiments "
        f"and saved to '{args.output}'."
    )


if __name__ == "__main__":
    main()