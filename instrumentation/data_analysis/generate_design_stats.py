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

DEFAULT_FLOATING_FREQ_MHZ = 250.0
DEFAULT_INTEGER_FREQ_MHZ = 350.0
FREQ_MHZ = DEFAULT_FLOATING_FREQ_MHZ

BRAM_KBIT = 18.0
URAM_KBIT = 288.0
KBIT_PER_MBIT = 1024.0

DEVICE_CONFIGS = {
    name: {"hw_info_file": path}
    for name, path in discover_device_hw_info_paths().items()
}

EXPERIMENT_RE = r"gemm_I(?P<GEMM_I>\d+)_J(?P<GEMM_J>\d+)_K(?P<GEMM_K>\d+)"

# profile_average_latency_(us) * profile_energy_mj has units us*mJ.
# 1 us * 1 mJ = 1e-9 s*J.
US_MJ_TO_S_J = 1e-9

GENERATED_COLUMNS = [
    "GEMM_I",
    "GEMM_J",
    "GEMM_K",
    "GFLOP",
    "est_latency_us",
    "ideal_bytes",
    "padded_ideal_bytes",
    "optimal_arithmetic_intensity_flop_per_byte",
    "pl_peak_gflops",
    "clock_pl_peak_gflops",
    "roofline_optimal_GFLOPs",
    "clock_roofline_optimal_GFLOPs",
    "profile_GFLOPs",
    "latency_error_pct",
    "profile_GFLOPs/Watt",
    "profile_energy_mj",
    "energy_per_FLOP_pJ",
    "profile_EDP",
    "impl_full_routed_BRAM_and_URAM_abs",
    "SRAM_capacity_Mb",
    "SRAM_util_Mb",
    "SRAM_util_pct",
    "profile_GFLOPs_per_DSP",
    "profile_GFLOPs_per_BRAM",
    "profile_GFLOPs_per_URAM",
    "profile_GFLOPs_per_1k_LUT",
    "profile_GFLOPs_per_SRAM_Mb",
    "profile_GFLOPs_per_W_per_DSP",
    "profile_GFLOPs_per_W_per_BRAM",
    "profile_GFLOPs_per_W_per_URAM",
    "profile_GFLOPs_per_W_per_1k_LUT",
    "profile_GFLOPs_per_W_per_SRAM_Mb",
]


def load_device_parameters_from_hw_info(hw_info_path: Path) -> dict:
    """Load device resources from an explicit hw_info JSON file path."""
    hw_info_path = Path(hw_info_path).resolve()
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
    default_floating_clock_mhz = float(
        hw_info.get("default_floating_clock_MHz", DEFAULT_FLOATING_FREQ_MHZ)
    )
    default_integer_clock_mhz = float(
        hw_info.get("default_integer_clock_MHz", DEFAULT_INTEGER_FREQ_MHZ)
    )

    sram_capacity_mbit = (
        bram_count * BRAM_KBIT
        + uram_count * URAM_KBIT
    ) / KBIT_PER_MBIT

    pl_peak_gflops_floating = dsp_count * default_floating_clock_mhz * 2.0 / 1000.0
    pl_peak_gflops_integer = dsp_count * default_integer_clock_mhz * 2.0 / 1000.0

    return {
        "device": resolved_device,
        "hw_info_path": hw_info_path,
        "dsp_count": dsp_count,
        "memory_bandwidth_gbps": memory_bandwidth_gbps,
        "default_floating_clock_mhz": default_floating_clock_mhz,
        "default_integer_clock_mhz": default_integer_clock_mhz,
        "pl_peak_gflops": pl_peak_gflops_floating,
        "pl_peak_gflops_floating": pl_peak_gflops_floating,
        "pl_peak_gflops_integer": pl_peak_gflops_integer,
        "reference_clock_mhz": default_floating_clock_mhz,
        "sram_capacity_mbit": sram_capacity_mbit,
    }


def load_device_parameters(device: str, hw_info_file: Path | None = None) -> dict:
    """Load device resources from hw_info.json or the configured device file."""
    hw_info_path = resolve_hw_info_path(hw_info_json=hw_info_file, device=device)
    return load_device_parameters_from_hw_info(hw_info_path)


def numeric_column(
    df: pd.DataFrame,
    column: str,
    fallback: float | pd.Series | None = None,
) -> pd.Series:
    """Return one column as numeric, optionally filling missing values from fallback."""
    if column in df.columns:
        series = pd.to_numeric(df[column], errors="coerce")
    else:
        series = pd.Series(np.nan, index=df.index, dtype="float64")
    if fallback is not None:
        series = series.fillna(fallback)
    return series


def padded_word_bitwidth_series(payload_bits: pd.Series) -> pd.Series:
    """Round positive integer payload bitwidths up to power-of-two AXI word width (>= 8 bits)."""
    values = payload_bits.to_numpy(dtype="float64", na_value=np.nan, copy=False)
    valid = np.isfinite(values) & (values > 0) & (values % 1 == 0)
    result = np.full(len(values), np.nan, dtype="float64")
    if valid.any():
        ints = values[valid].astype(np.int64)
        _, exponents = np.frexp(ints - 1)
        shifts = np.maximum(3, exponents)
        result[valid] = np.ldexp(1.0, shifts)
    return pd.Series(result, index=payload_bits.index, dtype="float64")


def roofline_performance(
    arithmetic_intensity: pd.Series,
    memory_bandwidth_gbps: float,
    pl_peak_gflops: float | pd.Series,
) -> pd.Series:
    """Return the roofline ceiling in GFLOP/s for an AI in FLOP/byte."""
    result = pd.Series(np.nan, index=arithmetic_intensity.index, dtype="float64")
    if isinstance(pl_peak_gflops, pd.Series):
        peak = pd.to_numeric(pl_peak_gflops, errors="coerce").reindex(arithmetic_intensity.index)
        valid = (
            arithmetic_intensity.notna()
            & np.isfinite(arithmetic_intensity)
            & (arithmetic_intensity >= 0)
            & peak.notna()
            & np.isfinite(peak)
            & (peak >= 0)
        )
        memory_roof = memory_bandwidth_gbps * arithmetic_intensity.loc[valid]
        result.loc[valid] = np.minimum(memory_roof, peak.loc[valid])
    else:
        valid = (
            arithmetic_intensity.notna()
            & np.isfinite(arithmetic_intensity)
            & (arithmetic_intensity >= 0)
        )
        memory_roof = memory_bandwidth_gbps * arithmetic_intensity.loc[valid]
        result.loc[valid] = np.minimum(memory_roof, pl_peak_gflops)
    return result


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


def add_design_stats(
    df: pd.DataFrame,
    device_params: dict,
) -> pd.DataFrame:
    """Add design/profile statistics supported by the Prometheus CSV."""
    df = add_gemm_dimensions(df)

    gemm_i = numeric_column(df, "GEMM_I")
    gemm_j = numeric_column(df, "GEMM_J")
    gemm_k = numeric_column(df, "GEMM_K")

    total_flops = 2.0 * gemm_i * gemm_j * gemm_k
    df["GFLOP"] = total_flops / 1e9

    # Datatype-aware ideal/AXI-padded traffic and clock-aware roofline ceilings.
    if "datatype_type" in df.columns:
        is_integer = (
            df["datatype_type"]
            .fillna("")
            .astype("string")
            .str.strip()
            .str.lower()
            .eq("integer")
        )
    elif "precision" in df.columns:
        is_integer = (
            df["precision"]
            .fillna("float32")
            .astype("string")
            .str.strip()
            .str.lower()
            .ne("float32")
        )
    else:
        is_integer = pd.Series(False, index=df.index, dtype="bool")

    a_bits = numeric_column(df, "datatype_input_a_bits", fallback=32.0)
    b_bits = numeric_column(df, "datatype_input_b_bits", fallback=32.0)
    c_bits = numeric_column(df, "datatype_output_bits", fallback=32.0)

    a_bytes = a_bits / 8.0
    b_bytes = b_bits / 8.0
    c_bytes = c_bits / 8.0
    a_axi_bytes = pd.Series(
        np.where(is_integer, padded_word_bitwidth_series(a_bits) / 8.0, a_bytes),
        index=df.index,
        dtype="float64",
    )
    b_axi_bytes = pd.Series(
        np.where(is_integer, padded_word_bitwidth_series(b_bits) / 8.0, b_bytes),
        index=df.index,
        dtype="float64",
    )
    c_axi_bytes = pd.Series(
        np.where(is_integer, padded_word_bitwidth_series(c_bits) / 8.0, c_bytes),
        index=df.index,
        dtype="float64",
    )

    df["ideal_bytes"] = (
        gemm_i * gemm_k * a_bytes
        + gemm_k * gemm_j * b_bytes
        + gemm_i * gemm_j * c_bytes
    )
    df["padded_ideal_bytes"] = (
        gemm_i * gemm_k * a_axi_bytes
        + gemm_k * gemm_j * b_axi_bytes
        + gemm_i * gemm_j * c_axi_bytes
    )
    df["optimal_arithmetic_intensity_flop_per_byte"] = safe_divide(
        total_flops,
        df["ideal_bytes"],
    )

    default_floating_clock = float(
        device_params.get("default_floating_clock_mhz", DEFAULT_FLOATING_FREQ_MHZ)
    )
    default_integer_clock = float(
        device_params.get("default_integer_clock_mhz", DEFAULT_INTEGER_FREQ_MHZ)
    )
    default_clock_mhz = pd.Series(
        np.where(is_integer, default_integer_clock, default_floating_clock),
        index=df.index,
        dtype="float64",
    )
    peak_floating = float(
        device_params.get("pl_peak_gflops_floating", device_params["pl_peak_gflops"])
    )
    peak_integer = float(
        device_params.get(
            "pl_peak_gflops_integer",
            peak_floating * default_integer_clock / default_floating_clock,
        )
    )
    pl_peak_gflops = pd.Series(
        np.where(is_integer, peak_integer, peak_floating),
        index=df.index,
        dtype="float64",
    )
    row_clock_mhz = numeric_column(df, "clock", fallback=default_clock_mhz)
    clock_pl_peak_gflops = pl_peak_gflops * safe_divide(
        row_clock_mhz,
        default_clock_mhz,
    )

    df["pl_peak_gflops"] = pl_peak_gflops
    df["clock_pl_peak_gflops"] = clock_pl_peak_gflops
    df["roofline_optimal_GFLOPs"] = roofline_performance(
        df["optimal_arithmetic_intensity_flop_per_byte"],
        device_params["memory_bandwidth_gbps"],
        pl_peak_gflops,
    )
    df["clock_roofline_optimal_GFLOPs"] = roofline_performance(
        df["optimal_arithmetic_intensity_flop_per_byte"],
        device_params["memory_bandwidth_gbps"],
        clock_pl_peak_gflops,
    )

    # Keep the design script standalone. If generate_estimation_stats.py was not
    # run first, derive the HLS latency estimate directly from the available CSV.
    hls_latency_us = (
        numeric_column(df, "hls_latency_max_cycles")
        * numeric_column(df, "hls_estimated_clock_ns")
        / 1000.0
    )
    df["est_latency_us"] = numeric_column(df, "est_latency_us").fillna(hls_latency_us)

    profile_latency_us = numeric_column(df, "profile_average_latency_(us)")

    # -----------------------------------------------------------------------
    # Profiled performance
    # -----------------------------------------------------------------------

    # GFLOP / us * 1e6 = GFLOP/s.
    df["profile_GFLOPs"] = safe_divide(
        df["GFLOP"],
        profile_latency_us,
    ) * 1e6

    # HLS latency prediction error relative to measured/profiled latency.
    df["latency_error_pct"] = safe_divide(
        profile_latency_us - df["est_latency_us"],
        profile_latency_us,
    ) * 100.0

    # -----------------------------------------------------------------------
    # Profiled power, energy, and EDP
    # -----------------------------------------------------------------------

    if "average_power_W" in df.columns:
        average_power_w = numeric_column(df, "average_power_W")
    else:
        average_power_w = numeric_column(df, "average_power_w")

    df["profile_GFLOPs/Watt"] = safe_divide(
        df["profile_GFLOPs"],
        average_power_w,
    )

    # W * us = 1e-6 J = 1e-3 mJ.
    df["profile_energy_mj"] = average_power_w * profile_latency_us * 1e-3

    # mJ -> pJ is * 1e9.
    df["energy_per_FLOP_pJ"] = safe_divide(
        df["profile_energy_mj"] * 1e9,
        total_flops,
    )

    # Energy-delay product in J*s.
    df["profile_EDP"] = (
        profile_latency_us
        * df["profile_energy_mj"]
        * US_MJ_TO_S_J
    )

    # -----------------------------------------------------------------------
    # Implemented on-chip SRAM utilization
    # -----------------------------------------------------------------------

    bram_abs = numeric_column(df, "impl_full_routed_BRAM_abs")
    uram_abs = numeric_column(df, "impl_full_routed_URAM_abs")

    df["impl_full_routed_BRAM_and_URAM_abs"] = bram_abs + uram_abs
    df["SRAM_capacity_Mb"] = device_params["sram_capacity_mbit"]
    df["SRAM_util_Mb"] = (
        bram_abs * BRAM_KBIT
        + uram_abs * URAM_KBIT
    ) / KBIT_PER_MBIT
    df["SRAM_util_pct"] = safe_divide(
        df["SRAM_util_Mb"],
        df["SRAM_capacity_Mb"],
    ) * 100.0

    # -----------------------------------------------------------------------
    # Performance per implementation resource
    # -----------------------------------------------------------------------

    dsp_abs = numeric_column(df, "impl_full_routed_DSP_abs")
    lut_abs = numeric_column(df, "impl_full_routed_LUT_abs")

    df["profile_GFLOPs_per_DSP"] = safe_divide(df["profile_GFLOPs"], dsp_abs)
    df["profile_GFLOPs_per_BRAM"] = safe_divide(df["profile_GFLOPs"], bram_abs)
    df["profile_GFLOPs_per_URAM"] = safe_divide(df["profile_GFLOPs"], uram_abs)
    df["profile_GFLOPs_per_1k_LUT"] = safe_divide(
        df["profile_GFLOPs"],
        lut_abs / 1000.0,
    )
    df["profile_GFLOPs_per_SRAM_Mb"] = safe_divide(
        df["profile_GFLOPs"],
        df["SRAM_util_Mb"],
    )

    # -----------------------------------------------------------------------
    # Performance-per-Watt per implementation resource
    # -----------------------------------------------------------------------

    profile_gflops_per_w = df["profile_GFLOPs/Watt"]

    df["profile_GFLOPs_per_W_per_DSP"] = safe_divide(
        profile_gflops_per_w,
        dsp_abs,
    )
    df["profile_GFLOPs_per_W_per_BRAM"] = safe_divide(
        profile_gflops_per_w,
        bram_abs,
    )
    df["profile_GFLOPs_per_W_per_URAM"] = safe_divide(
        profile_gflops_per_w,
        uram_abs,
    )
    df["profile_GFLOPs_per_W_per_1k_LUT"] = safe_divide(
        profile_gflops_per_w,
        lut_abs / 1000.0,
    )
    df["profile_GFLOPs_per_W_per_SRAM_Mb"] = safe_divide(
        profile_gflops_per_w,
        df["SRAM_util_Mb"],
    )

    return df


def write_stats_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Write the enriched CSV, formatting profile_EDP in scientific notation."""
    output_df = df.copy()

    output_df["profile_EDP"] = output_df["profile_EDP"].map(
        lambda value: "" if pd.isna(value) else f"{value:.17e}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)


def print_missing_input_warning(df: pd.DataFrame) -> None:
    """Report only inputs that this reduced-data version actually needs."""
    missing = []

    if not all(column in df.columns for column in ("GEMM_I", "GEMM_J", "GEMM_K")):
        if "Experiment" not in df.columns:
            missing.append("Experiment (or GEMM_I/GEMM_J/GEMM_K)")

    for column in (
        "profile_average_latency_(us)",
        "impl_full_routed_LUT_abs",
        "impl_full_routed_BRAM_abs",
        "impl_full_routed_URAM_abs",
        "impl_full_routed_DSP_abs",
    ):
        if column not in df.columns:
            missing.append(column)

    if "average_power_W" not in df.columns and "average_power_w" not in df.columns:
        missing.append("average_power_W")

    if "est_latency_us" not in df.columns:
        for column in ("hls_latency_max_cycles", "hls_estimated_clock_ns"):
            if column not in df.columns:
                missing.append(column)

    if missing:
        print(
            "[WARNING] Missing source columns: "
            + ", ".join(missing)
            + ". Dependent generated values will be empty."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GEMM design/profile statistics from the reduced "
            "Prometheus power/profile CSV."
        )
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="Input built/profiled GEMM CSV file",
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
        help="Output CSV (default: <input>_design_stats.csv)",
    )
    args = parser.parse_args()

    if not args.input_csv.is_file():
        raise SystemExit(f"Input CSV does not exist: {args.input_csv}")

    if args.output is None:
        args.output = args.input_csv.with_name(
            f"{args.input_csv.stem}_design_stats{args.input_csv.suffix}"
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
        f"  PL peak (floating @ {device_params['default_floating_clock_mhz']:g} MHz): "
        f"{device_params['pl_peak_gflops_floating']:.3f} GFLOP/s"
    )
    print(
        f"  PL peak (integer @ {device_params['default_integer_clock_mhz']:g} MHz): "
        f"{device_params['pl_peak_gflops_integer']:.3f} GFLOP/s"
    )
    print(
        f"  SRAM capacity: "
        f"{device_params['sram_capacity_mbit']:.3f} Mb"
    )

    df = pd.read_csv(args.input_csv)
    print(f"Loaded {len(df):,} implementations from '{args.input_csv}'")

    print_missing_input_warning(df)
    df = add_design_stats(df, device_params)

    unparsable = df[["GEMM_I", "GEMM_J", "GEMM_K"]].isna().any(axis=1).sum()
    if unparsable:
        print(
            f"[WARNING] Could not determine GEMM I/J/K for {unparsable} row(s)."
        )

    write_stats_csv(df, args.output)

    generated = [column for column in GENERATED_COLUMNS if column in df.columns]
    print(f"Generated {len(generated)} design/profile statistics columns:")
    for column in generated:
        print(f"  - {column}")

    print(f"Wrote enriched CSV: '{args.output}'")


if __name__ == "__main__":
    main()
