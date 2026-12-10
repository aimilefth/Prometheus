"""Shared hw_info.json loader and build-configuration helpers for Prometheus.

Matches the canonical GEMM_SA/analytical_model/dse/hw_info.json.<device> schema:
  - architecture: "versal" or "ultrascale"
  - device: board identifier (fallback: suffix after "hw_info.json.")
  - DEVICE_PATH: Vitis platform (.xpfm) path
  - MEMORY_TARGETS: port-to-memory mappings ({"inA", "inB", "outC"} or native port names)
  - BRAM18K, DSP, FF, LUT, URAM: FPGA resource capacities
  - ddr_latency, ddr_bw_GBs, steady_state_port_{A,B,C}_bw_GBs
  - Optional: steady_state_{2r,1r1w,2r1w}_bw_GBs, MiB_aware,
    default_floating_clock_MHz, default_integer_clock_MHz
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DSE_DIR = Path(__file__).resolve().parent
HW_INFO_PREFIX = "hw_info.json."
DEFAULT_DEVICE = "vck190"
DEFAULT_HW_INFO_PATH = DSE_DIR / f"{HW_INFO_PREFIX}{DEFAULT_DEVICE}"
VALID_ARCHITECTURES = ("versal", "ultrascale")

# Canonical GEMM_SA MEMORY_TARGETS keys -> Prometheus kernel_nlp AXI port names.
PROMETHEUS_PORT_MAP = {
    "inA": "vA_for_task1",
    "inB": "vB_for_task1",
    "outC": "vC_for_task1",
    "A": "vA_for_task1",
    "B": "vB_for_task1",
    "C": "vC_for_task1",
    "vA_for_task1": "vA_for_task1",
    "vB_for_task1": "vB_for_task1",
    "vC_for_task1": "vC_for_task1",
}


def discover_device_hw_info_paths(dse_dir: Path = DSE_DIR) -> dict[str, Path]:
    """Return mapping of device name -> hw_info.json.<device> path under dse_dir."""
    devices: dict[str, Path] = {}
    if not dse_dir.is_dir():
        return devices
    for path in sorted(dse_dir.glob(f"{HW_INFO_PREFIX}*")):
        if not path.is_file():
            continue
        suffix = path.name[len(HW_INFO_PREFIX) :]
        if suffix:
            devices[suffix] = path
    return devices


def resolve_hw_info_path(
    *,
    hw_info_json: str | Path | None = None,
    device: str | None = None,
    dse_dir: Path = DSE_DIR,
) -> Path:
    """Resolve a hw_info JSON path from an explicit path, a device name, or the default."""
    candidate = hw_info_json if hw_info_json is not None else device
    if candidate is None:
        return (dse_dir / f"{HW_INFO_PREFIX}{DEFAULT_DEVICE}").resolve()

    candidate_path = Path(candidate).expanduser()
    if candidate_path.is_file():
        return candidate_path.resolve()

    # Allow passing a bare device name (e.g. "vck190", "vek280", "u55c_1")
    # or a filename relative to dse_dir.
    candidate_str = str(candidate).strip()
    by_device = dse_dir / f"{HW_INFO_PREFIX}{candidate_str}"
    if by_device.is_file():
        return by_device.resolve()

    by_rel = dse_dir / candidate_path
    if by_rel.is_file():
        return by_rel.resolve()

    return candidate_path.resolve()


def load_hw_info(hw_info_path: str | Path) -> dict[str, Any]:
    """Load and parse a hw_info JSON file."""
    path = Path(hw_info_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hardware info JSON does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in hardware info file '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Hardware info JSON must be an object: {path}")
    return data


def resolve_device_name(hw_info: dict[str, Any], hw_info_path: Path) -> str:
    """Resolve and validate device identifier matching GEMM_SA/analytical_model/dse/runner.py."""
    filename = hw_info_path.name
    device = str(
        hw_info.get("device")
        or (filename[len(HW_INFO_PREFIX) :] if filename.startswith(HW_INFO_PREFIX) else "")
    ).strip()
    if not device or not all(c.isalnum() or c in "-_" for c in device):
        raise ValueError(
            f"Hardware device from '{hw_info_path}' must contain letters, digits, '-' or '_'"
        )
    return device


def resolve_architecture(
    hw_info: dict[str, Any],
    explicit: str | None = None,
) -> str:
    """Resolve and validate FPGA architecture matching GEMM_SA create_hw_design.py."""
    hw_arch = hw_info.get("architecture")
    if explicit is not None and explicit not in VALID_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {explicit!r}; expected one of {VALID_ARCHITECTURES}"
        )
    if hw_arch is not None and hw_arch not in VALID_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {hw_arch!r} in hw_info; expected one of {VALID_ARCHITECTURES}"
        )
    if explicit is not None and hw_arch is not None and explicit != hw_arch:
        raise ValueError(
            f"Architecture mismatch between explicit setting and hw_info JSON: "
            f"{explicit} != {hw_arch}"
        )
    return str(explicit or hw_arch or "versal")


def validate_hw_info(
    hw_info: dict[str, Any],
    hw_info_path: Path,
    required_keys: Iterable[str],
) -> None:
    """Ensure required keys are present in hw_info."""
    missing = [key for key in required_keys if key not in hw_info]
    if missing:
        raise ValueError(
            f"Hardware info file '{hw_info_path}' is missing required keys: "
            + ", ".join(sorted(missing))
        )


DEFAULT_FLOATING_CLOCK_MHZ = 250.0
DEFAULT_INTEGER_CLOCK_MHZ = 350.0


def optional_positive_float(hw_info: dict[str, Any], key: str) -> float | None:
    """Return a validated positive finite float from hw_info, or None if omitted."""
    raw = hw_info.get(key)
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive")
    return value


def resolve_default_clock_mhz(
    hw_info: dict[str, Any],
    datatype_type: str = "floating",
) -> float:
    """Resolve default clock frequency in MHz from hw_info for floating or integer."""
    if datatype_type == "integer":
        val = optional_positive_float(hw_info, "default_integer_clock_MHz")
        return val if val is not None else DEFAULT_INTEGER_CLOCK_MHZ
    val = optional_positive_float(hw_info, "default_floating_clock_MHz")
    return val if val is not None else DEFAULT_FLOATING_CLOCK_MHZ


def validate_ddr_fields(hw_info: dict[str, Any], hw_info_path: Path) -> None:
    """Validate DDR latency and bandwidth fields matching GEMM_SA runner.py."""
    required = (
        "ddr_latency",
        "steady_state_port_A_bw_GBs",
        "steady_state_port_B_bw_GBs",
        "steady_state_port_C_bw_GBs",
        "ddr_bw_GBs",
    )
    validate_hw_info(hw_info, hw_info_path, required)
    ddr_latency = int(hw_info["ddr_latency"])
    ddr_bw = float(hw_info["ddr_bw_GBs"])
    if ddr_latency < 0 or not math.isfinite(ddr_bw) or ddr_bw <= 0:
        raise ValueError(
            f"DDR latency must be nonnegative and bandwidth finite/positive in '{hw_info_path}'"
        )
    for axis in "ABC":
        key = f"steady_state_port_{axis}_bw_GBs"
        val = float(hw_info[key])
        if not math.isfinite(val) or val <= 0:
            raise ValueError(
                f"{key} must be finite and positive in '{hw_info_path}'"
            )
    for key in (
        "steady_state_2r_bw_GBs",
        "steady_state_1r1w_bw_GBs",
        "steady_state_2r1w_bw_GBs",
        "default_floating_clock_MHz",
        "default_integer_clock_MHz",
    ):
        try:
            optional_positive_float(hw_info, key)
        except ValueError as exc:
            raise ValueError(f"{exc} in '{hw_info_path}'") from exc


def resolve_platform_xsa(hw_info: dict[str, Any], hw_info_path: Path) -> str:
    """Derive the Vitis platform XSA directory stem from DEVICE_PATH."""
    device_path = hw_info.get("DEVICE_PATH")
    if not device_path:
        raise ValueError(
            f"Hardware info file '{hw_info_path}' is missing 'DEVICE_PATH'"
        )
    xsa = Path(str(device_path)).stem
    if not xsa:
        raise ValueError(
            f"Could not derive platform XSA name from DEVICE_PATH={device_path!r}"
        )
    return xsa


def system_configs(project_dir: Path) -> list[Path]:
    """Return existing link configuration files under project_dir."""
    candidates = (
        project_dir / "system.cfg",
        project_dir / "system_timing.cfg",
        project_dir / "system_congestion.cfg",
    )
    configs = [cfg for cfg in candidates if cfg.is_file()]
    if not configs:
        raise FileNotFoundError(
            f"No system configuration files found under {project_dir}"
        )
    return configs


def patch_run_settings_device(run_settings_path: Path, device_path: str) -> None:
    """Patch `export DEVICE=...` in run_settings.sh."""
    text = run_settings_path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(r"^(\s*export\s+DEVICE\s*=\s*).*$", re.MULTILINE)
    new_text, count = pattern.subn(
        lambda match: f"{match.group(1)}{device_path}",
        text,
        count=1,
    )
    if count == 0:
        raise ValueError(f"Could not find `export DEVICE=...` in {run_settings_path}")
    run_settings_path.write_text(new_text, encoding="utf-8")


def patch_makefile_device(
    makefile_path: Path,
    device_path: str,
    architecture: str | None = None,
    device: str | None = None,
) -> None:
    """Patch `DEVICE ?= ...` (and optionally `HOST_ARCH ?= ...`) in Makefile."""
    text = makefile_path.read_text(encoding="utf-8", errors="replace")
    new_text, count = re.subn(
        r"^(\s*DEVICE\s*\?=\s*).*$",
        lambda match: f"{match.group(1)}{device_path}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count == 0:
        raise ValueError(f"Could not find `DEVICE ?= ...` in {makefile_path}")

    if architecture is not None or device is not None:
        dev_lower = (device or "").lower()
        is_x86_card = (
            dev_lower.startswith(("u55c", "u200", "u250", "u280", "u50"))
            or (architecture == "ultrascale" and not dev_lower.startswith("zcu"))
        )
        host_arch = "x86" if is_x86_card else "aarch64"
        new_text, _ = re.subn(
            r"^(\s*HOST_ARCH\s*\?=\s*).*$",
            lambda match: f"{match.group(1)}{host_arch}",
            new_text,
            count=1,
            flags=re.MULTILINE,
        )

    makefile_path.write_text(new_text, encoding="utf-8")


def patch_frequency_assignment(path: Path, key: str, frequency_hz: int) -> None:
    """Patch `clock=<Hz>:...` or `freqHz=<Hz>:...`, preserving the suffix after ':'."""
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        rf"(^\s*{re.escape(key)}\s*=\s*)\d+(\s*(?::[^\n#]*)?)([ \t]*(?:#.*)?$)",
        re.MULTILINE,
    )
    new_text, count = pattern.subn(
        rf"\g<1>{frequency_hz}\g<2>\g<3>",
        text,
        count=1,
    )
    if count == 0:
        raise ValueError(f"Could not find `{key}=...` assignment in {path}")
    path.write_text(new_text, encoding="utf-8")


def patch_system_cfg_memory(
    system_cfg_path: Path,
    memory_targets: dict[str, str],
    *,
    kernel_instance: str = "kernel_nlp",
    port_map: dict[str, str] = PROMETHEUS_PORT_MAP,
) -> None:
    """Patch `sp=<kernel_instance>.<port>:<target>` entries in system.cfg."""
    text = system_cfg_path.read_text(encoding="utf-8", errors="replace")
    for raw_port, target in memory_targets.items():
        port = port_map.get(raw_port, raw_port)
        pattern = re.compile(
            rf"^(\s*sp\s*=\s*{re.escape(kernel_instance)}\.{re.escape(port)}\s*:)[^\s#]+",
            re.MULTILINE,
        )
        text, count = pattern.subn(
            lambda match: f"{match.group(1)}{target}",
            text,
            count=1,
        )
        if count == 0:
            raise ValueError(
                f"Could not find memory connection for {kernel_instance}.{port} "
                f"(from MEMORY_TARGETS key {raw_port!r}) in {system_cfg_path}"
            )
    system_cfg_path.write_text(text, encoding="utf-8")
