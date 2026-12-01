#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROMETHEUS_ROOT = Path(__file__).resolve().parents[2]
if str(PROMETHEUS_ROOT) not in sys.path:
    sys.path.insert(0, str(PROMETHEUS_ROOT))

from dse.hw_info import (
    DEFAULT_DEVICE,
    discover_device_hw_info_paths,
    load_hw_info,
    resolve_device_name,
    resolve_hw_info_path,
    validate_hw_info,
)


# ---------------------------------------------------------------------------
# Global metric / device parameters
# ---------------------------------------------------------------------------

FREQ_MHZ = 250.0
BYTES_PER_ELEMENT = 4  # FP32

BRAM_KBIT = 18.0
URAM_KBIT = 288.0
KBIT_PER_MBIT = 1024.0

DEVICE_CONFIGS = {
    name: {"hw_info_file": path}
    for name, path in discover_device_hw_info_paths().items()
}

EXPERIMENT_RE = r"gemm_I(?P<GEMM_I>\d+)_J(?P<GEMM_J>\d+)_K(?P<GEMM_K>\d+)"

GENERATED_COLUMNS = [
    "GEMM_I",
    "GEMM_J",
    "GEMM_K",
    "GFLOP",
    "est_latency_us",
    "est_GFLOPs",
    "ideal_bytes",
    "optimal_arithmetic_intensity",
    "optimal_arithmetic_intensity_flop_per_byte",
    "roofline_optimal_GFLOPs",
    "est_BRAM_and_URAM",
    "est_SRAM_util_Mb",
    "SRAM_capacity_Mb",
    "est_SRAM_util_pct",
]


def load_device_parameters(device: str, hw_info_file: Path | None = None) -> dict:
    """Load device resources from hw_info.json or the configured device file."""
    hw_info_path = resolve_hw_info_path(hw_info_json=hw_info_file, device=device)
    try:
        hw_info = load_hw_info(hw_info_path)
        validate_hw_info(
            hw_info,
            hw_info_path,
            ("BRAM18K", "URAM", "DSP", "ddr_bw_GBs"),
        )
        resolved_device = resolve_device_name(hw_info, hw_info_path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    bram_count = float(hw_info["BRAM18K"])
    uram_count = float(hw_info["URAM"])
    dsp_count = float(hw_info["DSP"])
    memory_bandwidth_gbps = float(hw_info["ddr_bw_GBs"])

    sram_capacity_mbit = (
        bram_count * BRAM_KBIT
        + uram_count * URAM_KBIT
    ) / KBIT_PER_MBIT

    pl_peak_gflops = dsp_count * FREQ_MHZ * 2.0 / 1000.0

    return {
        "device": resolved_device,
        "hw_info_path": hw_info_path,
        "memory_bandwidth_gbps": memory_bandwidth_gbps,
        "pl_peak_gflops": pl_peak_gflops,
        "sram_capacity_mbit": sram_capacity_mbit,
    }


def numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    """Return one column as numeric, or all-NaN if the column is missing."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce")


def first_numeric_column(df: pd.DataFrame, *columns: str) -> pd.Series:
    """Return the first available numeric column from a list of alternatives."""
    for column in columns:
        if column in df.columns:
            return numeric_column(df, column)

    return pd.Series(np.nan, index=df.index, dtype="float64")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide only rows with finite values and a positive denominator."""
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")

    valid = (
        numerator.notna()
        & denominator.notna()
        & np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator > 0)
    )

    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return result


def roofline_performance(
    arithmetic_intensity: pd.Series,
    memory_bandwidth_gbps: float,
    pl_peak_gflops: float,
) -> pd.Series:
    """Return the roofline ceiling in GFLOP/s for an AI in FLOP/byte."""
    result = pd.Series(np.nan, index=arithmetic_intensity.index, dtype="float64")

    valid = (
        arithmetic_intensity.notna()
        & np.isfinite(arithmetic_intensity)
        & (arithmetic_intensity >= 0)
    )

    memory_roof = memory_bandwidth_gbps * arithmetic_intensity.loc[valid]
    result.loc[valid] = np.minimum(memory_roof, pl_peak_gflops)
    return result


def add_gemm_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """Fill GEMM_I/J/K from Experiment names such as gemm_I196_J256_K2304."""
    df = df.copy()

    if "Experiment" in df.columns:
        parsed = df["Experiment"].astype("string").str.extract(EXPERIMENT_RE)
    else:
        parsed = pd.DataFrame(index=df.index, columns=["GEMM_I", "GEMM_J", "GEMM_K"])

    for column in ("GEMM_I", "GEMM_J", "GEMM_K"):
        existing = numeric_column(df, column)
        parsed_values = pd.to_numeric(parsed[column], errors="coerce")
        df[column] = existing.fillna(parsed_values)

    return df


def add_estimation_stats(
    df: pd.DataFrame,
    device_params: dict,
) -> pd.DataFrame:
    """Add the estimation statistics supported by the Prometheus CSV."""
    df = add_gemm_dimensions(df)

    gemm_i = numeric_column(df, "GEMM_I")
    gemm_j = numeric_column(df, "GEMM_J")
    gemm_k = numeric_column(df, "GEMM_K")

    # HLS latency estimate. Prefer an existing est_latency_us if present;
    # otherwise derive it from max HLS cycles and the HLS estimated clock.
    hls_latency_us = (
        numeric_column(df, "hls_latency_max_cycles")
        * numeric_column(df, "hls_estimated_clock_ns")
        / 1000.0
    )
    df["est_latency_us"] = numeric_column(df, "est_latency_us").fillna(hls_latency_us)

    # GEMM work and estimated performance.
    total_flops = 2.0 * gemm_i * gemm_j * gemm_k
    df["GFLOP"] = total_flops / 1e9
    df["est_GFLOPs"] = safe_divide(df["GFLOP"], df["est_latency_us"]) * 1e6

    # Ideal GEMM traffic. The Prometheus CSV has no measured/analytical transfer
    # counts, so only the ideal arithmetic intensity can be calculated.
    ideal_elements_transferred = (
        gemm_i * gemm_k
        + gemm_k * gemm_j
        + gemm_i * gemm_j
    )
    df["ideal_bytes"] = ideal_elements_transferred * BYTES_PER_ELEMENT

    # FLOP / element, kept for compatibility with the original script.
    df["optimal_arithmetic_intensity"] = safe_divide(
        total_flops,
        ideal_elements_transferred,
    )

    # FLOP / byte.
    df["optimal_arithmetic_intensity_flop_per_byte"] = safe_divide(
        total_flops,
        df["ideal_bytes"],
    )

    df["roofline_optimal_GFLOPs"] = roofline_performance(
        df["optimal_arithmetic_intensity_flop_per_byte"],
        device_params["memory_bandwidth_gbps"],
        device_params["pl_peak_gflops"],
    )

    # HLS-estimated resources. Fall back to the old column names so the script
    # still works with the original project as well.
    est_bram = first_numeric_column(df, "hls_BRAM_total", "est_BRAM")
    est_uram = first_numeric_column(df, "hls_URAM_total", "est_URAM")

    df["est_BRAM_and_URAM"] = est_bram + est_uram
    df["est_SRAM_util_Mb"] = (
        est_bram * BRAM_KBIT
        + est_uram * URAM_KBIT
    ) / KBIT_PER_MBIT

    df["SRAM_capacity_Mb"] = device_params["sram_capacity_mbit"]
    df["est_SRAM_util_pct"] = safe_divide(
        df["est_SRAM_util_Mb"],
        df["SRAM_capacity_Mb"],
    ) * 100.0

    return df


def print_missing_input_warning(df: pd.DataFrame) -> None:
    """Report only inputs that this reduced-data version actually needs."""
    missing = []

    if not all(column in df.columns for column in ("GEMM_I", "GEMM_J", "GEMM_K")):
        if "Experiment" not in df.columns:
            missing.append("Experiment (or GEMM_I/GEMM_J/GEMM_K)")

    if "est_latency_us" not in df.columns:
        for column in ("hls_latency_max_cycles", "hls_estimated_clock_ns"):
            if column not in df.columns:
                missing.append(column)

    if "hls_BRAM_total" not in df.columns and "est_BRAM" not in df.columns:
        missing.append("hls_BRAM_total")

    if "hls_URAM_total" not in df.columns and "est_URAM" not in df.columns:
        missing.append("hls_URAM_total")

    if missing:
        print(
            "[WARNING] Missing source columns: "
            + ", ".join(missing)
            + ". Dependent generated values will be empty."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GEMM estimation statistics from the reduced Prometheus "
            "power/profile CSV."
        )
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="Input GEMM CSV file",
    )
    parser.add_argument(
        "--device",
        choices=sorted(DEVICE_CONFIGS.keys()),
        default=DEFAULT_DEVICE,
        help=f"Target device (default: {DEFAULT_DEVICE})",
    )
    parser.add_argument(
        "--hw-info-json",
        "--hw-info",
        dest="hw_info_json",
        type=Path,
        default=None,
        help="Optional explicit hw_info.json path; overrides --device",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV (default: <input>_estimation_stats.csv)",
    )
    args = parser.parse_args()

    if not args.input_csv.is_file():
        raise SystemExit(f"Input CSV does not exist: {args.input_csv}")

    if args.output is None:
        args.output = args.input_csv.with_name(
            f"{args.input_csv.stem}_estimation_stats{args.input_csv.suffix}"
        )

    device_params = load_device_parameters(args.device, args.hw_info_json)

    print(
        f"Using device '{device_params['device']}' from "
        f"'{device_params['hw_info_path']}'"
    )
    print(
        f"  DDR bandwidth: "
        f"{device_params['memory_bandwidth_gbps']:.3f} GB/s"
    )
    print(
        f"  PL peak: "
        f"{device_params['pl_peak_gflops']:.3f} GFLOP/s"
    )
    print(
        f"  SRAM capacity: "
        f"{device_params['sram_capacity_mbit']:.3f} Mb"
    )

    df = pd.read_csv(args.input_csv)
    print(f"Loaded {len(df):,} implementations from '{args.input_csv}'")

    print_missing_input_warning(df)
    df = add_estimation_stats(df, device_params)

    unparsable = df[["GEMM_I", "GEMM_J", "GEMM_K"]].isna().any(axis=1).sum()
    if unparsable:
        print(
            f"[WARNING] Could not determine GEMM I/J/K for {unparsable} row(s)."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    generated = [column for column in GENERATED_COLUMNS if column in df.columns]
    print(f"Generated {len(generated)} estimation statistics columns:")
    for column in generated:
        print(f"  - {column}")

    print(f"Wrote enriched CSV: '{args.output}'")


if __name__ == "__main__":
    main()
