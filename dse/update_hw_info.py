#!/usr/bin/env python3
"""Update an analytical_model hw_info.json.* file from a ddr_bw_profile.json.

Populates:
  - steady_state_port_A_bw_GBs  (largest-point gmem0_read_GBs from mode '1r')
  - steady_state_port_B_bw_GBs  (largest-point gmem0_read_GBs from mode '1r')
  - steady_state_port_C_bw_GBs  (largest-point gmem2_write_GBs from mode '1w')
  - steady_state_2r_bw_GBs      (largest-point device_avg_agg_bw_GBs from mode '2r')
  - steady_state_1r1w_bw_GBs    (largest-point device_avg_agg_bw_GBs from mode '1r1w')
  - steady_state_2r1w_bw_GBs    (largest-point device_avg_agg_bw_GBs from mode '2r1w')
  - MiB_aware                   (per-MiB sweep tables for 2r1w / 1r1w)

All other hardware fields (including nominal ddr_bw_GBs, ddr_latency, FPGA
resource capacities, and default clocks) are preserved unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

LEGACY_BW_KEYS = (
    "ddr_A_port_bw_GBs",
    "ddr_B_port_bw_GBs",
    "ddr_C_port_bw_GBs",
)

MANAGED_BW_KEYS = (
    "steady_state_port_A_bw_GBs",
    "steady_state_port_B_bw_GBs",
    "steady_state_port_C_bw_GBs",
    "steady_state_2r_bw_GBs",
    "steady_state_1r1w_bw_GBs",
    "steady_state_2r1w_bw_GBs",
    "MiB_aware",
)

MIB_POINT_FIELDS = (
    "mb_per_port",
    "total_bytes",
    "cu_avg_ms",
    "device_avg_agg_bw_GBs",
    "gmem0_read_GBs",
    "gmem1_read_GBs",
    "gmem2_write_GBs",
)


def _largest_point(modes: dict[str, Any], mode: str) -> dict[str, Any] | None:
    points = modes.get(mode)
    if not isinstance(points, list) or not points:
        return None
    return max(points, key=lambda p: float(p.get("total_bytes", 0.0)))


def _positive_float(point: dict[str, Any] | None, *keys: str) -> float | None:
    if point is None:
        return None
    for key in keys:
        val = point.get(key)
        if val is not None and float(val) > 0.0:
            return float(val)
    return None


def _compact_curve(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(points, key=lambda p: float(p["total_bytes"]))
    return [
        {field: point[field] for field in MIB_POINT_FIELDS if field in point}
        for point in ordered
    ]


def _relative_profile_path(profile_path: Path) -> str:
    resolved = profile_path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(profile_path)


def build_updated_hw_info(
    hw_info: dict[str, Any],
    profile: dict[str, Any],
    profile_path: Path,
    *,
    default_mode: str = "2r1w",
    mib_modes: tuple[str, ...] = ("2r1w", "1r1w"),
    include_mib_aware: bool = True,
) -> dict[str, Any]:
    """Return a new hw_info dict updated with steady-state and MiB-aware metrics."""
    modes = profile.get("modes")
    if not isinstance(modes, dict) or not modes:
        raise ValueError(f"Profile JSON has no 'modes' table: {profile_path}")

    p_1r = _largest_point(modes, "1r")
    p_1w = _largest_point(modes, "1w")
    p_2r = _largest_point(modes, "2r")
    p_1r1w = _largest_point(modes, "1r1w")
    p_2r1w = _largest_point(modes, "2r1w")

    steady_port_r = _positive_float(p_1r, "gmem0_read_GBs", "device_avg_agg_bw_GBs")
    steady_port_w = _positive_float(p_1w, "gmem2_write_GBs", "device_avg_agg_bw_GBs")
    steady_2r = _positive_float(p_2r, "device_avg_agg_bw_GBs")
    steady_1r1w = _positive_float(p_1r1w, "device_avg_agg_bw_GBs")
    steady_2r1w = _positive_float(p_2r1w, "device_avg_agg_bw_GBs")

    bw_updates: dict[str, Any] = {}
    if steady_port_r is not None:
        bw_updates["steady_state_port_A_bw_GBs"] = steady_port_r
        bw_updates["steady_state_port_B_bw_GBs"] = steady_port_r
    if steady_port_w is not None:
        bw_updates["steady_state_port_C_bw_GBs"] = steady_port_w
    if steady_2r is not None:
        bw_updates["steady_state_2r_bw_GBs"] = steady_2r
    if steady_1r1w is not None:
        bw_updates["steady_state_1r1w_bw_GBs"] = steady_1r1w
    if steady_2r1w is not None:
        bw_updates["steady_state_2r1w_bw_GBs"] = steady_2r1w

    if include_mib_aware:
        mib_aware: dict[str, Any] = {
            "source_profile": _relative_profile_path(profile_path),
        }
        if "clock_MHz" in profile:
            mib_aware["clock_MHz"] = profile["clock_MHz"]
        if "word_bits" in profile:
            mib_aware["word_bits"] = profile["word_bits"]
        mib_aware["default_mode"] = default_mode
        for mode in mib_modes:
            pts = modes.get(mode)
            if isinstance(pts, list) and pts:
                mib_aware[mode] = _compact_curve(pts)
        bw_updates["MiB_aware"] = mib_aware

    # Preserve existing key ordering, placing updated DDR BW fields right after
    # ddr_bw_GBs (or at the end if ddr_bw_GBs is absent) and dropping legacy keys.
    skip_keys = set(LEGACY_BW_KEYS) | set(MANAGED_BW_KEYS)
    updated: dict[str, Any] = {}
    inserted = False
    for key, value in hw_info.items():
        if key in skip_keys:
            continue
        updated[key] = value
        if key == "ddr_bw_GBs":
            updated.update(bw_updates)
            inserted = True

    if not inserted:
        updated.update(bw_updates)

    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update a DSE hw_info.json.* file from a ddr_bw_profile.json sweep."
    )
    parser.add_argument(
        "--hw-info",
        type=Path,
        required=True,
        help="Path to the target hw_info.json.* file to update.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="Path to the ddr_bw_profile*.json generated by post_process_results.py.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path (defaults to updating --hw-info in place).",
    )
    parser.add_argument(
        "--default-mode",
        default="2r1w",
        choices=("2r1w", "1r1w"),
        help="Default MiB_aware ceiling mode to record (default: 2r1w).",
    )
    parser.add_argument(
        "--no-mib-aware",
        action="store_true",
        help="Update only steady_state_* fields and omit the MiB_aware sub-object.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the extracted bandwidth summary without writing any file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.hw_info.is_file():
        raise FileNotFoundError(f"hw_info JSON does not exist: {args.hw_info}")
    if not args.profile.is_file():
        raise FileNotFoundError(f"ddr_bw_profile JSON does not exist: {args.profile}")

    hw_info = json.loads(args.hw_info.read_text(encoding="utf-8"))
    profile = json.loads(args.profile.read_text(encoding="utf-8"))

    updated = build_updated_hw_info(
        hw_info,
        profile,
        args.profile,
        default_mode=args.default_mode,
        include_mib_aware=not args.no_mib_aware,
    )

    print(f"Profile: {args.profile}")
    for key in MANAGED_BW_KEYS:
        if key == "MiB_aware":
            mib = updated.get("MiB_aware")
            if isinstance(mib, dict):
                counts = {
                    m: len(mib[m]) for m in ("2r1w", "1r1w") if isinstance(mib.get(m), list)
                }
                print(
                    f"  MiB_aware: default_mode={mib.get('default_mode')}, "
                    f"clock_MHz={mib.get('clock_MHz')}, word_bits={mib.get('word_bits')}, "
                    f"points={counts}"
                )
        elif key in updated:
            print(f"  {key}: {updated[key]}")

    if args.dry_run:
        print("(dry-run: no file written)")
        return

    out_path = args.output or args.hw_info
    out_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {out_path}")


if __name__ == "__main__":
    main()
