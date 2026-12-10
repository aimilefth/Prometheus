#!/usr/bin/env python3
"""Sync retimed Prometheus GEMM hardware design clocks and update design.json/CSVs.

For each Prometheus GEMM hardware design directory under ``--hw-designs-dir``:
  1. Read ``design.json``.
  2. Determine the achieved/configured clock (MHz):
     - Primary: last ``succeeded`` row in ``runs.csv`` (from ``make all_retiming`` /
       ``make all_strategies``).
     - Fallback (when ``runs.csv`` is absent): ``[clock]`` ``freqHz`` from
       ``system*.cfg`` if all present configs agree.
     - Otherwise: keep the clock already recorded in ``design.json`` (or default
       from ``hw_info.json.*``).
  3. Update ``design.json`` with the resolved clock and ``vivado_config`` strategy
     (and rename directories/mem-logs/run-dirs if the directory embeds ``_clk<MHz>``).
  4. Create a new CSV or merge updated clock/vivado_config rows into ``--base-csv``.
  5. Optionally run ``generate_design_stats.add_design_stats`` when
     ``--design-metrics`` is passed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import uuid

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ANALYSIS_DIR = REPO_ROOT / "instrumentation" / "data_analysis"
for p in (REPO_ROOT, DATA_ANALYSIS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dse.hw_info import (  # noqa: E402
    DEFAULT_DEVICE,
    discover_device_hw_info_paths,
    load_hw_info,
    resolve_default_clock_mhz,
    resolve_device_name,
    resolve_hw_info_path,
    validate_ddr_fields,
)

MEM_LOG_SUFFIX = "_orchestrator_mem.csv"
HZ_PER_MHZ = Decimal(1_000_000)
SYSTEM_CONFIG_NAMES = ("system.cfg", "system_congestion.cfg", "system_timing.cfg")
CONFIG_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
FREQ_HZ_RE = re.compile(r"^\s*freqhz\s*=\s*(\d+)\s*:\s*[^\s#;]+", re.IGNORECASE)
CLK_TOKEN_RE = re.compile(r"(_clk)([0-9]+(?:\.[0-9]+)?)(?=_|$)")
VALID_STRATEGIES = ("default", "congestion", "timing")
DEVICE_CHOICES = sorted(discover_device_hw_info_paths().keys())


def format_clock_token(clock_mhz: float) -> str:
    val = float(clock_mhz)
    if val.is_integer():
        return str(int(val))
    return f"{val:g}"


def replace_clock_in_name(name: str, new_clock_mhz: float) -> str:
    token = format_clock_token(new_clock_mhz)
    if not CLK_TOKEN_RE.search(name):
        return name
    return CLK_TOKEN_RE.sub(rf"\g<1>{token}", name, count=1)


@dataclass
class DesignPlan:
    exp_dir: Path
    design_json_path: Path
    raw_metadata: dict[str, Any]
    original_clock: float
    resolved_clock: float
    clock_source: str
    succeeded: bool | None
    strategy: str | None

    @property
    def old_name(self) -> str:
        return self.exp_dir.name

    @property
    def metadata_name(self) -> str:
        return str(self.raw_metadata.get("Experiment") or self.exp_dir.name)

    @property
    def new_name(self) -> str:
        return replace_clock_in_name(self.old_name, self.resolved_clock)

    @property
    def new_dir(self) -> Path:
        return self.exp_dir.with_name(self.new_name)

    @property
    def clock_changed(self) -> bool:
        return not math.isclose(
            float(self.original_clock),
            float(self.resolved_clock),
            rel_tol=0.0,
            abs_tol=1e-9,
        )

    @property
    def name_changed(self) -> bool:
        return self.old_name != self.new_name


def parse_positive_decimal(value: str) -> Decimal:
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric value: {value!r}") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise ValueError(f"Expected a positive finite number, got {value!r}")
    return parsed


def read_clock_from_runs_csv(
    runs_csv: Path,
) -> tuple[float | None, str | None, bool]:
    """Return ``(frequency_mhz, strategy, has_succeeded)`` from ``runs.csv``."""
    winning_freq: float | None = None
    winning_strategy: str | None = None

    with runs_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"strategy", "frequency_mhz"} <= set(
            reader.fieldnames
        ):
            raise ValueError(
                f"{runs_csv}: expected 'strategy' and 'frequency_mhz' columns"
            )
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            if status != "succeeded":
                continue
            freq_raw = (row.get("frequency_mhz") or "").strip()
            freq_mhz = float(parse_positive_decimal(freq_raw))
            strategy = (row.get("strategy") or "").strip().lower()
            if strategy and strategy not in VALID_STRATEGIES:
                raise ValueError(
                    f"{runs_csv}: unexpected strategy {strategy!r}; "
                    f"expected one of {', '.join(VALID_STRATEGIES)}"
                )
            winning_freq = freq_mhz
            winning_strategy = strategy or None

    return winning_freq, winning_strategy, winning_freq is not None


def read_freq_hz_from_system_cfg(cfg_path: Path) -> int | None:
    """Extract the ``freqHz`` setting under ``[clock]`` in a Vitis link config."""
    section = ""
    matches: list[int] = []

    for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        section_match = CONFIG_SECTION_RE.match(line)
        if section_match:
            section = section_match.group(1).strip().lower()
            continue
        if section == "clock":
            freq_match = FREQ_HZ_RE.match(line)
            if freq_match:
                matches.append(int(freq_match.group(1)))

    if len(matches) == 1 and matches[0] > 0:
        return matches[0]
    return None


def resolve_design_clock(
    exp_dir: Path,
    original_clock: float,
) -> tuple[float, str, bool | None, str | None]:
    """Determine the achieved/configured clock (MHz) for one Prometheus build."""
    runs_csv = exp_dir / "runs.csv"
    if runs_csv.is_file():
        freq_mhz, strategy, has_succeeded = read_clock_from_runs_csv(runs_csv)
        if has_succeeded and freq_mhz is not None:
            label = f"runs.csv (succeeded, {strategy})" if strategy else "runs.csv (succeeded)"
            return freq_mhz, label, True, strategy
        return (
            float(original_clock),
            "design.json (no succeeded run in runs.csv)",
            False,
            None,
        )

    cfg_freqs: set[int] = set()
    cfg_names: list[str] = []
    for name in SYSTEM_CONFIG_NAMES:
        cfg_path = exp_dir / name
        if cfg_path.is_file():
            freq_hz = read_freq_hz_from_system_cfg(cfg_path)
            if freq_hz is not None:
                cfg_freqs.add(freq_hz)
                cfg_names.append(name)

    if len(cfg_freqs) == 1:
        freq_hz = next(iter(cfg_freqs))
        freq_mhz = float(Decimal(freq_hz) / HZ_PER_MHZ)
        return freq_mhz, "/".join(cfg_names), None, None

    if len(cfg_freqs) > 1:
        print(
            f"[WARNING] {exp_dir.name}: system configs disagree on freqHz without "
            "runs.csv; keeping design.json clock."
        )

    return float(original_clock), "design.json", None, None


def discover_design_dirs(hw_designs_dir: Path) -> list[Path]:
    """Find Prometheus hardware design directories containing design.json."""
    if (hw_designs_dir / "design.json").is_file():
        return [hw_designs_dir]

    dirs: list[Path] = []
    for entry in sorted(hw_designs_dir.iterdir()):
        if not entry.is_dir() or not (
            entry.name.startswith("gemm_") or entry.name.startswith("kernel_nlp_")
        ):
            continue
        if not (entry / "design.json").is_file():
            print(f"[WARNING] Skipping '{entry.name}': missing design.json")
            continue
        dirs.append(entry)
    return dirs


def infer_mem_logs_dir(hw_designs_dir: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"--mem-logs-dir does not exist: {explicit}")
        return explicit.resolve()
    candidate = hw_designs_dir.resolve().parent / "gemm_mem_logs"
    return candidate if candidate.is_dir() else None


def validate_renames(renames: list[tuple[Path, Path]]) -> None:
    """Reject duplicate targets or collisions with unrelated existing paths."""
    sources = {src.resolve() for src, _ in renames}
    seen_targets: dict[Path, Path] = {}

    for src, dst in renames:
        dst_resolved = dst.resolve()
        if dst_resolved in seen_targets:
            raise ValueError(
                f"Rename collision: both '{seen_targets[dst_resolved]}' and "
                f"'{src}' map to '{dst}'"
            )
        seen_targets[dst_resolved] = src
        if dst.exists() and dst_resolved not in sources:
            raise FileExistsError(
                f"Target path already exists and is not part of this rename batch: '{dst}'"
            )


def apply_renames(renames: list[tuple[Path, Path]]) -> None:
    """Apply renames atomically in two phases with rollback on error."""
    if not renames:
        return

    validate_renames(renames)
    token = uuid.uuid4().hex[:8]
    staged: list[tuple[Path, Path, Path]] = []
    committed: list[tuple[Path, Path]] = []

    try:
        for idx, (src, dst) in enumerate(renames):
            tmp = src.with_name(f".__rename_tmp_{token}_{idx}")
            src.rename(tmp)
            staged.append((src, tmp, dst))

        for src, tmp, dst in staged:
            tmp.rename(dst)
            committed.append((src, dst))
    except Exception:
        for src, dst in reversed(committed):
            if dst.exists() and not src.exists():
                dst.rename(src)
        for src, tmp, _ in reversed(staged):
            if tmp.exists() and not src.exists():
                tmp.rename(src)
        raise


def write_updated_design_json(plan: DesignPlan, target_exp_dir: Path) -> None:
    target_json = target_exp_dir / "design.json"
    updated = dict(plan.raw_metadata)
    clock_val: int | float = (
        int(plan.resolved_clock)
        if float(plan.resolved_clock).is_integer()
        else float(plan.resolved_clock)
    )
    updated["Experiment"] = plan.new_name
    updated["clock"] = clock_val
    if plan.strategy is not None:
        updated["vivado_config"] = plan.strategy
    target_json.write_text(json.dumps(updated, indent=4) + "\n", encoding="utf-8")


def build_summary_row(plan: DesignPlan) -> dict[str, Any]:
    row = dict(plan.raw_metadata)
    clock_val: int | float = (
        int(plan.resolved_clock)
        if float(plan.resolved_clock).is_integer()
        else float(plan.resolved_clock)
    )
    row["Experiment"] = plan.new_name
    row["clock"] = clock_val
    if plan.strategy is not None:
        row["vivado_config"] = plan.strategy
    return row


def merge_into_base_csv(
    df_base: pd.DataFrame,
    plans: list[DesignPlan],
) -> tuple[pd.DataFrame, int, int]:
    """Update matched rows with retimed Experiment/clock/vivado_config or append new rows."""
    if "Experiment" not in df_base.columns:
        raise ValueError("Base CSV does not contain an 'Experiment' column.")

    df_out = df_base.copy()
    df_out["Experiment"] = df_out["Experiment"].astype(str)
    if "clock" not in df_out.columns:
        df_out["clock"] = pd.NA
    has_strategy = any(p.strategy is not None for p in plans)
    if has_strategy and "vivado_config" not in df_out.columns:
        df_out["vivado_config"] = pd.Series(pd.NA, index=df_out.index, dtype="object")
    elif has_strategy and df_out["vivado_config"].isna().all():
        df_out["vivado_config"] = df_out["vivado_config"].astype("object")

    updated_count = 0
    added_rows: list[dict[str, Any]] = []

    for plan in plans:
        candidate_keys = list(
            dict.fromkeys((plan.new_name, plan.old_name, plan.metadata_name))
        )
        mask = df_out["Experiment"].isin(candidate_keys)
        if mask.any():
            df_out.loc[mask, "Experiment"] = plan.new_name
            df_out.loc[mask, "clock"] = plan.resolved_clock
            if plan.strategy is not None:
                df_out.loc[mask, "vivado_config"] = plan.strategy
            updated_count += int(mask.sum())
        else:
            added_rows.append(build_summary_row(plan))

    if added_rows:
        df_added = pd.DataFrame(added_rows)
        df_out = pd.concat([df_out, df_added], ignore_index=True, sort=False)

    return df_out, updated_count, len(added_rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Sync retimed Prometheus hardware design clocks from runs.csv/system*.cfg, "
            "update design.json, and update or build the summary CSV."
        )
    )
    parser.add_argument(
        "--hw-designs-dir",
        type=Path,
        required=True,
        help="Directory containing Prometheus GEMM build directories (or one build dir).",
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        default=None,
        help="Optional existing CSV to update with retimed clocks and vivado_config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <base-csv> in place, or clock_adjusted_designs.csv).",
    )
    parser.add_argument(
        "--mem-logs-dir",
        type=Path,
        default=None,
        help="Optional gemm_mem_logs directory (used if directory names embed _clk<MHz>).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional board runs directory (used if directory names embed _clk<MHz>).",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default=None,
        help=f"Target device (fallback: design.json or {DEFAULT_DEVICE}).",
    )
    parser.add_argument(
        "--hw-info-json",
        "--hw-info",
        dest="hw_info_json",
        type=Path,
        default=None,
        help="Optional explicit hw_info.json path; overrides --device.",
    )
    parser.add_argument(
        "--only-succeeded",
        action="store_true",
        help="Skip designs whose runs.csv is missing or has no succeeded row.",
    )
    parser.add_argument(
        "--no-rename",
        action="store_true",
        help="Do not rename directories/logs or rewrite design.json; only produce the CSV.",
    )
    parser.add_argument(
        "--design-metrics",
        action="store_true",
        help="Recompute Prometheus design statistics via generate_design_stats.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned updates without modifying files.",
    )
    args = parser.parse_args()

    hw_designs_dir = args.hw_designs_dir.resolve()
    if not hw_designs_dir.is_dir():
        raise SystemExit(f"[Error] Directory does not exist: {hw_designs_dir}")

    if args.base_csv is not None and not args.base_csv.is_file():
        raise SystemExit(f"[Error] Base CSV does not exist: {args.base_csv}")

    output_path = args.output or args.base_csv or Path("clock_adjusted_designs.csv")
    mem_logs_dir = infer_mem_logs_dir(hw_designs_dir, args.mem_logs_dir)
    runs_dir: Path | None = None
    if args.runs_dir is not None:
        if not args.runs_dir.is_dir():
            raise SystemExit(f"[Error] --runs-dir does not exist: {args.runs_dir}")
        runs_dir = args.runs_dir.resolve()

    design_dirs = discover_design_dirs(hw_designs_dir)
    if not design_dirs:
        print(f"No Prometheus GEMM build directories found under '{hw_designs_dir}'.")
        return 0

    plans: list[DesignPlan] = []
    skipped_not_succeeded = 0

    for exp_dir in design_dirs:
        design_json_path = exp_dir / "design.json"
        raw_metadata = json.loads(design_json_path.read_text(encoding="utf-8"))
        if raw_metadata.get("clock") is not None:
            original_clock = float(raw_metadata["clock"])
        else:
            dev = args.device or str(raw_metadata.get("device") or DEFAULT_DEVICE)
            hp = resolve_hw_info_path(hw_info_json=args.hw_info_json, device=dev)
            hi = load_hw_info(hp)
            dt = str(raw_metadata.get("datatype_type") or "floating")
            original_clock = resolve_default_clock_mhz(hi, dt)

        resolved_clock, clock_source, succeeded, strategy = resolve_design_clock(
            exp_dir, original_clock
        )

        if succeeded is False:
            print(
                f"[WARNING] {exp_dir.name}: runs.csv has no succeeded run; "
                + ("skipping (--only-succeeded)." if args.only_succeeded else "keeping design.json clock.")
            )
            if args.only_succeeded:
                skipped_not_succeeded += 1
                continue
        elif args.only_succeeded and succeeded is not True:
            print(f"[WARNING] {exp_dir.name}: no runs.csv found; skipping (--only-succeeded).")
            skipped_not_succeeded += 1
            continue

        plans.append(
            DesignPlan(
                exp_dir=exp_dir,
                design_json_path=design_json_path,
                raw_metadata=raw_metadata,
                original_clock=original_clock,
                resolved_clock=resolved_clock,
                clock_source=clock_source,
                succeeded=succeeded,
                strategy=strategy,
            )
        )

    if not plans:
        print("No designs selected for processing.")
        return 0

    dir_renames: list[tuple[Path, Path]] = []
    mem_log_renames: list[tuple[Path, Path]] = []
    runs_dir_renames: list[tuple[Path, Path]] = []

    for plan in plans:
        status_note = (
            f"{plan.original_clock:g} -> {plan.resolved_clock:g} MHz"
            if plan.clock_changed
            else f"{plan.resolved_clock:g} MHz (unchanged)"
        )
        print(f"[{plan.old_name}] clock: {status_note} [{plan.clock_source}]")

        if plan.name_changed:
            print(f"  rename dir: {plan.old_name} -> {plan.new_name}")
            dir_renames.append((plan.exp_dir, plan.new_dir))

        candidate_old_names = [
            name
            for name in dict.fromkeys((plan.old_name, plan.metadata_name))
            if name != plan.new_name
        ]
        if candidate_old_names:
            if mem_logs_dir is not None:
                new_log = mem_logs_dir / f"{plan.new_name}{MEM_LOG_SUFFIX}"
                for old_name in candidate_old_names:
                    old_log = mem_logs_dir / f"{old_name}{MEM_LOG_SUFFIX}"
                    if old_log.is_file():
                        print(f"  rename mem log: {old_log.name} -> {new_log.name}")
                        mem_log_renames.append((old_log, new_log))
                        break

            if runs_dir is not None:
                new_run = runs_dir / plan.new_name
                for old_name in candidate_old_names:
                    old_run = runs_dir / old_name
                    if old_run.is_dir():
                        print(f"  rename run dir: {old_run.name} -> {new_run.name}")
                        runs_dir_renames.append((old_run, new_run))
                        break

    if not args.no_rename:
        all_renames = dir_renames + mem_log_renames + runs_dir_renames
        validate_renames(all_renames)
        if not args.dry_run:
            apply_renames(all_renames)
            for plan in plans:
                target_dir = plan.new_dir if plan.name_changed else plan.exp_dir
                if plan.clock_changed or plan.name_changed or plan.strategy is not None:
                    write_updated_design_json(plan, target_dir)

    if args.base_csv is not None:
        df_base = pd.read_csv(args.base_csv)
        df_final, updated_count, added_count = merge_into_base_csv(df_base, plans)
        print(
            f"\nMerged into base CSV '{args.base_csv}': "
            f"{updated_count} updated, {added_count} added (total: {len(df_final)} rows)."
        )
    else:
        df_final = pd.DataFrame([build_summary_row(plan) for plan in plans])
        print(f"\nPrepared {len(df_final)} design row(s).")

    if args.design_metrics:
        import generate_design_stats

        inferred_device = args.device or str(plans[0].raw_metadata.get("device") or DEFAULT_DEVICE)
        hw_info_path = resolve_hw_info_path(
            hw_info_json=args.hw_info_json,
            device=inferred_device,
        )
        hw_info = load_hw_info(hw_info_path)
        validate_ddr_fields(hw_info, hw_info_path)
        _ = resolve_device_name(hw_info, hw_info_path)
        device_params = generate_design_stats.load_device_parameters_from_hw_info(
            hw_info_path
        )
        df_final = generate_design_stats.add_design_stats(df_final, device_params)
        print("Computed design metrics via generate_design_stats.")

    if args.dry_run:
        print(
            f"\n[DRY RUN] Would rename {len(dir_renames)} design dir(s), "
            f"{len(mem_log_renames)} mem log(s), {len(runs_dir_renames)} run dir(s), "
            f"and write {len(df_final)} row(s) to '{output_path}'."
        )
        if skipped_not_succeeded:
            print(f"[DRY RUN] Skipped {skipped_not_succeeded} non-succeeded design(s).")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)
    print(
        f"Done! Renamed {len(dir_renames)} design dir(s), "
        f"{len(mem_log_renames)} mem log(s), {len(runs_dir_renames)} run dir(s); "
        f"wrote {len(df_final)} row(s) to '{output_path}'."
    )
    if skipped_not_succeeded:
        print(f"Skipped {skipped_not_succeeded} non-succeeded design(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
