#!/usr/bin/env python3
import os
import csv
import argparse
import math
import pandas as pd


# ==========================================
# Parsing Functions
# ==========================================

def parse_benchmark_csv(csv_path):
    """
    Parses benchmark_runs.csv.

    Each row is one benchmark run:
      0=RunIndex, 1=CopyIn, 2=Kernel, 3=CopyOut, 4=Total

    Returns the number of runs and the average latency of each stage.
    """
    try:
        df = pd.read_csv(csv_path, header=None)
        if df.empty:
            return None

        if df.shape[1] < 5:
            print(
                f"  -> [WARNING] Expected at least 5 columns in {csv_path}, "
                f"found {df.shape[1]}"
            )
            return None

        # Convert the relevant columns to numbers. Any accidental header or
        # malformed row becomes NaN and is removed.
        numeric = df.iloc[:, 0:5].apply(pd.to_numeric, errors='coerce')
        numeric = numeric.dropna(subset=[1, 2, 3, 4])

        if numeric.empty:
            print(f"  -> [WARNING] No valid benchmark rows found in {csv_path}")
            return None

        return {
            'run_iterations': len(numeric),
            'lat_input_us': float(numeric[1].mean()),
            'lat_kernel_us': float(numeric[2].mean()),
            'lat_output_us': float(numeric[3].mean()),
            'lat_total_us': float(numeric[4].mean())
        }

    except Exception as e:
        print(f"  -> [WARNING] Error parsing {csv_path}: {e}")
        return None


def _read_csv_row(line):
    """Parse one comma-separated line, including quoted fields."""
    return next(csv.reader([line]))


def _to_float(value):
    """Convert a CSV value to float after stripping whitespace."""
    return float(value.strip())


def _to_int_if_whole(value):
    """Return an int when a numeric result is integral, otherwise a float."""
    value = float(value)
    return int(value) if value.is_integer() else value


def _valid_latencies(values):
    return (
        values is not None
        and len(values) == 3
        and all(v is not None and math.isfinite(v) and v > 0 for v in values)
        and values[0] <= values[1] <= values[2]
    )


def _resolve_transfer_arg(kernel_arg, port_name):
    """Map Prometheus XRT Kernel Arguments or VEK280 AXI port names to A/B/C."""
    arg_map = {
        'vA_for_task1': 'A',
        'vB_for_task1': 'B',
        'vC_for_task1': 'C',
        'inA': 'A',
        'inB': 'B',
        'outC': 'C',
    }
    if kernel_arg in arg_map:
        return arg_map[kernel_arg]

    # VEK280 summaries leave Kernel Arguments empty; identify the buffers
    # from the AXI port name instead.
    if port_name:
        port_suffix = port_name.split('/')[-1]
        port_map = {
            'm_axi_kernel_vA_for_task1': 'A',
            'm_axi_kernel_vB_for_task1': 'B',
            'm_axi_kernel_vC_for_task1': 'C',
            'm_axi_gmem0': 'A',
            'm_axi_gmem1': 'B',
            'm_axi_gmem2': 'C',
        }
        if port_suffix in port_map:
            return port_map[port_suffix]

    return ''


def parse_summary_csv(csv_path, expected_number_of_calls=None,
                      benchmark_kernel_us=None):
    """
    Parses summary.csv and extracts:

      Compute Unit Utilization:
        - Number Of Calls
        - Minimum Time (ms)
        - Average Time (ms)
        - Maximum Time (ms)

      Data Transfer: Kernels to Global Memory:
        - A (vA_for_task1), B (vB_for_task1), and C (vC_for_task1) transfer statistics

    Compute-unit latency values are converted from milliseconds to microseconds.
    Per-port transfer counts are divided by the selected Number Of Calls.
    """
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"  -> [WARNING] Error reading {csv_path}: {e}")
        return None

    stats = {}
    number_of_calls = None
    transfer_rows = {}

    # ------------------------------------------
    # Compute Unit Utilization
    # ------------------------------------------
    try:
        section_idx = next(
            i for i, line in enumerate(lines)
            if line.strip() == 'Compute Unit Utilization'
        )

        header_idx = section_idx + 1
        while header_idx < len(lines) and not lines[header_idx].strip():
            header_idx += 1

        headers = [h.strip() for h in _read_csv_row(lines[header_idx])]

        row_idx = header_idx + 1
        while row_idx < len(lines):
            stripped = lines[row_idx].strip()

            if not stripped:
                row_idx += 1
                continue

            values = [v.strip() for v in _read_csv_row(lines[row_idx])]
            row = dict(zip(headers, values))

            kernel_name = row.get('Kernel', '')
            compute_unit = row.get('Compute Unit', '')
            if kernel_name == 'kernel_nlp' or compute_unit.startswith('kernel_nlp'):
                number_of_calls = int(float(row['Number Of Calls']))

                stats.update({
                    'profile_runs': number_of_calls,
                    'profile_minimum_latency_(us)':
                        _to_float(row['Minimum Time (ms)']) * 1000.0,
                    'profile_average_latency_(us)':
                        _to_float(row['Average Time (ms)']) * 1000.0,
                    'profile_maximum_latency_(us)':
                        _to_float(row['Maximum Time (ms)']) * 1000.0,
                })
                break

            row_idx += 1

    except (StopIteration, IndexError, KeyError, ValueError) as e:
        print(
            f"  -> [WARNING] Could not parse Compute Unit Utilization "
            f"from {csv_path}: {e}"
        )

    latency_keys = (
        'profile_minimum_latency_(us)',
        'profile_average_latency_(us)',
        'profile_maximum_latency_(us)',
    )
    calls_mismatch = (
        expected_number_of_calls is not None
        and number_of_calls != expected_number_of_calls
    )

    if calls_mismatch or not _valid_latencies([stats.get(k) for k in latency_keys]):
        if calls_mismatch:
            print(
                f"  -> [WARNING] Compute Unit Number Of Calls "
                f"({number_of_calls}) != expected ({expected_number_of_calls})"
            )

        try:
            wait_line = next(
                line for line in lines
                if line.startswith('ENTRY:xrt::run::wait,')
            )
            wait_values = _read_csv_row(wait_line.strip()[6:])
            wait_calls = int(float(wait_values[1]))
            wait_latencies = [_to_float(v) * 1000.0 for v in wait_values[3:6]]
        except (StopIteration, IndexError, ValueError) as e:
            print(
                f"  -> [WARNING] Could not parse xrt::run::wait "
                f"from {csv_path}: {e}"
            )
            wait_calls = None
            wait_latencies = None

        if calls_mismatch or number_of_calls is None:
            number_of_calls = (
                wait_calls if wait_calls is not None and wait_calls > 0 else None
            )
            if number_of_calls is not None:
                stats['profile_runs'] = number_of_calls
            else:
                stats.pop('profile_runs', None)

        if _valid_latencies(wait_latencies):
            stats.update(dict(zip(latency_keys, wait_latencies)))
            print("  -> [SANITIZED] Using xrt::run::wait latencies")
        elif (benchmark_kernel_us is not None
              and math.isfinite(benchmark_kernel_us) and benchmark_kernel_us > 0):
            stats.update({k: benchmark_kernel_us for k in latency_keys})
            print("  -> [SANITIZED] Using lat_kernel_us for min/average/max")
        else:
            for k in latency_keys:
                stats.pop(k, None)
            print("  -> [WARNING] No valid profile latency fallback available")

        stats['_latency_adjusted'] = _valid_latencies([stats.get(k) for k in latency_keys])

    # ------------------------------------------
    # Data Transfer: Kernels to Global Memory
    # ------------------------------------------
    try:
        section_idx = next(
            i for i, line in enumerate(lines)
            if line.strip() == 'Data Transfer: Kernels to Global Memory'
        )

        header_idx = section_idx + 1
        while header_idx < len(lines) and not lines[header_idx].strip():
            header_idx += 1

        headers = [h.strip() for h in _read_csv_row(lines[header_idx])]

        row_idx = header_idx + 1
        while row_idx < len(lines):
            stripped = lines[row_idx].strip()

            # The first blank line after data rows ends this table.
            if not stripped:
                if transfer_rows:
                    break
                row_idx += 1
                continue

            values = [v.strip() for v in _read_csv_row(lines[row_idx])]
            row = dict(zip(headers, values))

            matrix_name = _resolve_transfer_arg(
                row.get('Kernel Arguments', ''),
                row.get('Compute Unit/Port Name', ''),
            )
            if matrix_name:
                transfer_rows[matrix_name] = row

            row_idx += 1

    except (StopIteration, IndexError) as e:
        print(
            f"  -> [WARNING] Could not find Data Transfer section "
            f"in {csv_path}: {e}"
        )

    if number_of_calls is None or number_of_calls <= 0:
        if transfer_rows:
            print(
                f"  -> [WARNING] Transfer rows were found in {csv_path}, "
                "but Number Of Calls is unavailable; transfer counts "
                "cannot be normalized."
            )
    else:
        for matrix_name in ('A', 'B', 'C'):
            row = transfer_rows.get(matrix_name)

            if row is None:
                print(
                    f"  -> [WARNING] Transfer row for {matrix_name} "
                    f"was not found in {csv_path}"
                )
                continue

            try:
                transfers_per_call = (
                    _to_float(row['Number Of Transfers']) / number_of_calls
                )

                stats.update({
                    f'profile_{matrix_name}_num_transfers':
                        _to_int_if_whole(transfers_per_call),
                    f'profile_{matrix_name}_transfer_rate_(MB/s)':
                        _to_float(row['Transfer Rate (MB/s)']),
                    f'profile_{matrix_name}_average_size_(KB)':
                        _to_float(row['Average Size (KB)']),
                    f'profile_{matrix_name}_average_latency_(ns)':
                        _to_float(row['Average Latency (ns)']),
                })

            except (KeyError, ValueError) as e:
                print(
                    f"  -> [WARNING] Could not parse transfer row for "
                    f"{matrix_name} in {csv_path}: {e}"
                )

    return stats if stats else None


def get_run_experiments(runs_dir):
    """Return GEMM run directories directly inside runs_dir."""
    return sorted(
        exp for exp in os.listdir(runs_dir)
        if exp.startswith('gemm_')
        and os.path.isdir(os.path.join(runs_dir, exp))
    )


def print_missing_base_warning(missing_experiments, base_csv):
    """Print GEMM run directories that do not exist in the base CSV."""
    if not missing_experiments:
        return

    print("\n" + "=" * 80)
    print(
        f"[WARNING] {len(missing_experiments)} GEMM experiment(s) exist in "
        f"the runs directory but are missing from base CSV '{base_csv}'."
    )
    print("[WARNING] These experiments will not be included in the output:")
    for exp in missing_experiments:
        print(f"  - {exp}")
    print("=" * 80 + "\n")


# ==========================================
# Main Orchestration
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Gather latency statistics from GEMM board runs."
    )
    parser.add_argument(
        '--runs-dir',
        required=True,
        help="Path to the directory containing the GEMM run directories."
    )
    parser.add_argument(
        '--base-csv',
        required=True,
        help="Path to the analytical-model CSV containing an Experiment column."
    )
    parser.add_argument(
        '--output',
        default='latency_stats.csv',
        help="Output CSV filename."
    )
    parser.add_argument(
        '--save-missing',
        action='store_true',
        help="Keep base-CSV experiments and existing stats not updated by this run."
    )
    parser.add_argument(
        '--number-of-calls',
        type=int,
        help="Expected Number Of Calls in Compute Unit Utilization."
    )
    args = parser.parse_args()

    if args.number_of_calls is not None and args.number_of_calls <= 0:
        parser.error("--number-of-calls must be positive")

    if not os.path.isdir(args.runs_dir):
        print(f"[Error] Directory '{args.runs_dir}' does not exist.")
        return

    if not os.path.isfile(args.base_csv):
        print(f"[Error] Base CSV '{args.base_csv}' does not exist.")
        return

    df_base = pd.read_csv(args.base_csv)

    if 'Experiment' not in df_base.columns:
        print(
            f"[Error] Base CSV '{args.base_csv}' does not contain "
            "an 'Experiment' column."
        )
        return

    run_experiments = get_run_experiments(args.runs_dir)
    base_experiments = set(df_base['Experiment'].astype(str))

    missing_experiments = [
        exp for exp in run_experiments
        if exp not in base_experiments
    ]
    print_missing_base_warning(missing_experiments, args.base_csv)

    matched_experiments = [
        exp for exp in run_experiments
        if exp in base_experiments
    ]

    results = []
    latency_adjustments = 0

    # Iterate only over run directories represented in the base CSV.
    for exp in matched_experiments:
        exp_dir = os.path.join(args.runs_dir, exp)
        benchmark_path = os.path.join(exp_dir, 'benchmark_runs.csv')
        summary_path = os.path.join(exp_dir, 'summary.csv')

        if not os.path.exists(benchmark_path):
            print(f"Skipping {exp}: benchmark_runs.csv not found")
            continue

        print(f"Processing latencies for: {exp}")
        exp_stats = {'Experiment': exp}

        benchmark_data = parse_benchmark_csv(benchmark_path)
        if benchmark_data:
            exp_stats.update(benchmark_data)

        if os.path.exists(summary_path):
            profile_data = parse_summary_csv(
                summary_path, args.number_of_calls, exp_stats.get('lat_kernel_us')
            )
            if profile_data:
                latency_adjustments += int(
                    profile_data.pop('_latency_adjusted', False)
                )
                exp_stats.update(profile_data)
        else:
            print(f"  -> [MISSING] summary.csv not found: {summary_path}")

        # Retain the experiment whenever at least benchmark or profile data
        # was parsed successfully.
        if len(exp_stats) > 1:
            results.append(exp_stats)

    if not results:
        if args.save_missing:
            df_base.to_csv(args.output, index=False)
            print(f"Saved base CSV unchanged to '{args.output}'.")
            return
        print("\nNo valid experiment data found to process.")
        return

    df_new = pd.DataFrame(results)

    # Round only the newly gathered latency/profile columns.
    latency_columns = [
        col for col in df_new.columns
        if col.startswith('lat_') or col.startswith('profile_')
    ]
    df_new[latency_columns] = df_new[latency_columns].round(3)

    if args.save_missing:
        # Keep the complete base CSV and update only freshly gathered values.
        df_final = df_base.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        for col in df_new.columns:
            if col not in df_final.columns:
                df_final[col] = pd.NA

        df_final.update(df_new)
    else:
        # Existing behavior: keep only experiments represented by valid run data.
        parsed_experiments = set(df_new['Experiment'].astype(str))
        df_base_filtered = df_base[
            df_base['Experiment'].astype(str).isin(parsed_experiments)
        ].copy()

        # Replace existing latency/profile columns and append only genuinely new ones.
        # Index alignment preserves the base CSV row order and avoids _x/_y suffixes.
        df_final = df_base_filtered.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        for col in df_new.columns:
            df_final[col] = df_new[col]

    df_final.reset_index(inplace=True)
    df_final.to_csv(args.output, index=False)

    print(
        f"\nDone! Gathered latency stats for {len(results)} experiments "
        f"and saved to '{args.output}'."
    )
    print(f"Total latency adjustments made: {latency_adjustments}")


if __name__ == "__main__":
    main()
