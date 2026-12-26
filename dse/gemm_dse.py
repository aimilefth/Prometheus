#!/usr/bin/env python3
"""Generate Prometheus GEMM builds from an already-fixed Vitis template.

One-time template assumptions:
  * HLS top: kernel_nlp
  * HLS files: src/kernel_nlp.cpp and src/output_2.h
  * kernel argument order: C, A, B
  * Makefile, hls.cfg, system.cfg, Tcl, and XRT code already use that interface

Configure GEMM_TRIPLETS and the resource-budget globals near the top of this
file. The only per-design template edits made here are:
  * GEMM_I, GEMM_J, GEMM_K in both host_visible.h files
  * data packing/tiling and result unpacking in host/tb_gemm.cpp

Add these marker blocks to template_build/host/tb_gemm.cpp:

  // PROMETHEUS_DSE_BEGIN_DATA_LAYOUT
  // PROMETHEUS_DSE_END_DATA_LAYOUT

  // PROMETHEUS_DSE_BEGIN_RESULT_LAYOUT
  // PROMETHEUS_DSE_END_RESULT_LAYOUT

The first block goes before XRT buffer creation. The second goes after the
kernel result has been copied back into C_new_0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

try:
    from hw_info import (
        DEFAULT_HW_INFO_PATH,
        load_hw_info,
        patch_frequency_assignment,
        patch_makefile_device,
        patch_run_settings_device,
        patch_system_cfg_memory,
        resolve_architecture,
        resolve_default_clock_mhz,
        resolve_device_name,
        resolve_hw_info_path,
        system_configs,
        validate_ddr_fields,
        validate_hw_info,
    )
    from transform_compute_ii1 import (
        ComputeII1Error,
        transform_kernel_file_ii1,
    )
    from transform_to_int import (
        MAX_AB_BITWIDTH,
        MAX_C_BITWIDTH,
        MIN_BITWIDTH,
        PrecisionRequest,
        TransformError,
        make_precision_request,
        transform_build_dir,
    )
except ImportError:
    from dse.hw_info import (
        DEFAULT_HW_INFO_PATH,
        load_hw_info,
        patch_frequency_assignment,
        patch_makefile_device,
        patch_run_settings_device,
        patch_system_cfg_memory,
        resolve_architecture,
        resolve_default_clock_mhz,
        resolve_device_name,
        resolve_hw_info_path,
        system_configs,
        validate_ddr_fields,
        validate_hw_info,
    )
    from dse.transform_compute_ii1 import (
        ComputeII1Error,
        transform_kernel_file_ii1,
    )
    from dse.transform_to_int import (
        MAX_AB_BITWIDTH,
        MAX_C_BITWIDTH,
        MIN_BITWIDTH,
        PrecisionRequest,
        TransformError,
        make_precision_request,
        transform_build_dir,
    )


DSE_DIR = Path(__file__).resolve().parent
PROMETHEUS_ROOT = DSE_DIR.parent
TEMPLATE_DIR = DSE_DIR / "template_build"
INPUT_DIR = DSE_DIR / "inputs"
PROMETHEUS_OUTPUT_DIR = DSE_DIR / "generated"
BUILD_DIR = DSE_DIR / "builds"
DEFAULT_PRECISION = "float32"

# Host ownership permissions passed via docker_run.sh
HOST_UID = os.environ.get("HOST_UID")
HOST_GID = os.environ.get("HOST_GID")


def fix_permissions(path: Path) -> None:
    """Change ownership of target path/directory recursively back to the host user."""
    if not path.exists() or not HOST_UID or not HOST_GID:
        return
    try:
        subprocess.run(
            ["chown", "-R", f"{HOST_UID}:{HOST_GID}", str(path)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"[gemm-dse] Warning: permissions fix failed for {path}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# DSE configuration
# ---------------------------------------------------------------------------
# GEMM dimensions are (I, J, K), where A is I x K, B is K x J, and C is I x J.
GEMM_TRIPLETS: list[tuple[int, int, int]] = [
    (64, 64, 64),  # 512
    # (512, 64, 512),  # 1024
    # (512, 512, 64),  # 1024
    # (2816, 3072, 8192),  # 1536
    # (3072, 64, 32),  # 512
    (3072, 128, 64),  # 1536
    # (3072, 256, 128),  # 1536
    # (3072, 512, 256),  # 1536
    # (3072, 1024, 512),  # 1536
    (3072, 1024, 1024),  # 1536
    # (3072, 1024, 3072),  # 1536
    # (3072, 1024, 4096),  # 1536
    # (3072, 2048, 1024),  # 1536
    # (3072, 2048, 4096),  # 1536
    # (3072, 3072, 1024),  # 1536
    # (3072, 4096, 1024),  # 1536
    # (3072, 4096, 2048),  # 1536
    (3072, 4096, 4096),  # 1536
    # Extra from SNECKO
    # (224, 96, 96),  # 1792
    (224, 224, 64),  # 1792
    # (512, 512, 96),  # 1024
    # (512, 128, 896),  # 1024
    (512, 192, 512),  # 1536
    (224, 768, 768),  # 1792
    # (512, 512, 2048),  # 1024
    (512, 1536, 6144),  # 1536
    # (512, 2048, 8192),  # 1024
    # (512, 8192, 2048),  # 1024
    # Other Extra
    (784, 128, 1152),  # 1792
    (196, 256, 2304),  # 1792
    (3136, 64, 576),  # 1792
    # (784, 128, 1152),    # 1792
    # (196, 256, 2304),    # 1792
    (49, 512, 4608),  # 1792
    (784, 768, 192),  # 1792
]
# Prometheus/FPGA resource budgets. Set an optional budget to None to omit the
# corresponding command-line option and let Prometheus use its default.
SLR = 1
DSP = 1312
BRAM: int | None = None
FF: int | None = None
LUT: int | None = None
ON_CHIP_MEM_SIZE_RAW: int | None = 614400
# Number of 32-bit elements (words) that fit in on-chip memory:
#   "bram"      -> 512 * BRAM18K
#   "bram_uram" -> 512 * BRAM18K + 8192 * URAM
ON_CHIP_MEM_SOURCE: str = "bram"
ON_CHIP_MEM_SIZE_PERCENTAGE: float = 0.9

# Safely yields None if ON_CHIP_MEM_SIZE_RAW is None
ON_CHIP_MEM_SIZE: int | None = (
    int(ON_CHIP_MEM_SIZE_RAW * ON_CHIP_MEM_SIZE_PERCENTAGE)
    if ON_CHIP_MEM_SIZE_RAW is not None
    else None
)

DATA_BEGIN = "// PROMETHEUS_DSE_BEGIN_DATA_LAYOUT"
DATA_END = "// PROMETHEUS_DSE_END_DATA_LAYOUT"
RESULT_BEGIN = "// PROMETHEUS_DSE_BEGIN_RESULT_LAYOUT"
RESULT_END = "// PROMETHEUS_DSE_END_RESULT_LAYOUT"


class DseError(RuntimeError):
    pass


def load_hw_context(
    hw_info_arg: str | Path | None,
    *,
    mem_source: str = ON_CHIP_MEM_SOURCE,
) -> tuple[Path, dict[str, object], str, str, int, int]:
    """Load and validate a GEMM_SA-format hw_info.json file for Prometheus DSE."""
    hw_info_path = resolve_hw_info_path(hw_info_json=hw_info_arg)
    try:
        hw_info = load_hw_info(hw_info_path)
        validate_hw_info(
            hw_info,
            hw_info_path,
            ("architecture", "DSP", "DEVICE_PATH", "MEMORY_TARGETS"),
        )
        validate_ddr_fields(hw_info, hw_info_path)
        architecture = resolve_architecture(hw_info)
        device_name = resolve_device_name(hw_info, hw_info_path)
    except (FileNotFoundError, ValueError) as exc:
        raise DseError(str(exc)) from exc

    bram_max = hw_info.get("BRAM18K", hw_info.get("BRAM"))
    if bram_max is None:
        raise DseError(f"Missing 'BRAM18K' key in {hw_info_path}")

    if mem_source == "bram":
        on_chip_mem_raw = 512 * int(bram_max)
    elif mem_source == "bram_uram":
        uram_max = hw_info.get("URAM")
        if uram_max is None:
            raise DseError(f"Missing 'URAM' key in {hw_info_path}")
        on_chip_mem_raw = 512 * int(bram_max) + 8192 * int(uram_max)
    else:
        raise DseError(
            f"Unsupported on-chip memory source {mem_source!r}; "
            "expected 'bram' or 'bram_uram'"
        )

    memory_targets = hw_info.get("MEMORY_TARGETS")
    if not isinstance(memory_targets, dict) or not memory_targets:
        raise DseError(f"'MEMORY_TARGETS' must be a non-empty object in {hw_info_path}")

    return (
        hw_info_path,
        hw_info,
        architecture,
        device_name,
        int(hw_info["DSP"]),
        on_chip_mem_raw,
    )


def format_mem_dir_suffix(
    on_chip_mem_size: int | None,
    on_chip_mem_size_percentage: float,
) -> str:
    """Format a filesystem-safe suffix encoding on-chip memory size and percentage."""
    if on_chip_mem_size is None:
        return ""
    pct_str = f"{on_chip_mem_size_percentage * 100.0:g}".replace(".", "p")
    return f"_mem{on_chip_mem_size}_pct{pct_str}"


def point_name(point: tuple[int, int, int]) -> str:
    i, j, k = point
    return f"gemm_I{i}_J{j}_K{k}"


def point_dir_name(
    point: tuple[int, int, int],
    precision_request: PrecisionRequest | None = None,
    *,
    from_float: bool = False,
    compute_ii1: bool = False,
    on_chip_mem_size: int | None = None,
    on_chip_mem_size_percentage: float = ON_CHIP_MEM_SIZE_PERCENTAGE,
) -> str:
    base = point_name(point)
    mem_suffix = format_mem_dir_suffix(on_chip_mem_size, on_chip_mem_size_percentage)
    ii1_suffix = "_ii1" if compute_ii1 else ""
    if precision_request is None:
        return f"{base}{mem_suffix}{ii1_suffix}"
    spec = precision_request.resolve(gemm_k=point[2])
    from_float_suffix = "_from_float" if from_float else ""
    return (
        f"{base}_a{spec.a_bits}_b{spec.b_bits}_c{spec.c_bits}"
        f"{mem_suffix}{from_float_suffix}{ii1_suffix}"
    )


def make_input_kernel(point: tuple[int, int, int]) -> str:
    i_size, j_size, k_size = point
    return textwrap.dedent(
        f"""\
        void kernel_gemm(float A[{i_size}][{k_size}], float B[{k_size}][{j_size}], float C[{i_size}][{j_size}]) {{
          int i, j, k;

          for (i = 0; i < {i_size}; ++i) {{
            for (j = 0; j < {j_size}; ++j) {{
              C[i][j] = 0.0;
            }}
          }}

          for (i = 0; i < {i_size}; ++i) {{
            for (k = 0; k < {k_size}; ++k) {{
              for (j = 0; j < {j_size}; ++j) {{
                C[i][j] += A[i][k] * B[k][j];
              }}
            }}
          }}
        }}
        """
    )


def run_prometheus(
    point: tuple[int, int, int],
    force: bool,
    reuse: bool,
    *,
    prometheus_root: Path = PROMETHEUS_OUTPUT_DIR,
    precision_request: PrecisionRequest | None = None,
    on_chip_mem_size: int | None = None,
    on_chip_mem_size_percentage: float = ON_CHIP_MEM_SIZE_PERCENTAGE,
) -> Path:
    base_name = point_name(point)
    dir_name = point_dir_name(
        point,
        precision_request,
        on_chip_mem_size=on_chip_mem_size,
        on_chip_mem_size_percentage=on_chip_mem_size_percentage,
    )
    input_file = INPUT_DIR / f"{base_name}.c"
    output_dir = prometheus_root / dir_name

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    prometheus_root.mkdir(parents=True, exist_ok=True)
    input_file.write_text(make_input_kernel(point), encoding="utf-8")

    required = [
        output_dir / "src" / "output.cpp",
        output_dir / "src" / "output_2.h",
        output_dir / "src" / "host.cpp",
    ]
    if reuse and all(path.is_file() for path in required):
        print(f"[gemm-dse] reusing {output_dir}")
        return output_dir

    if output_dir.exists():
        if not force:
            raise DseError(
                f"{output_dir} already exists; use --force or --reuse-prometheus"
            )
        shutil.rmtree(output_dir)

    command = [
        sys.executable,
        str(PROMETHEUS_ROOT / "main.py"),
        "--file",
        str(input_file),
        "--SLR",
        str(SLR),
        "--DSP",
        str(DSP),
        "--code_generation",
        "--folder",
        str(output_dir),
        "--ap_multiple_burst",
        "--allow_multiple_transfer",
    ]

    if precision_request is not None:
        resolved_spec = precision_request.resolve(gemm_k=point[2])
        command.extend(
            [
                "--dtype",
                "int",
                "--a_bits",
                str(resolved_spec.a_bits),
                "--b_bits",
                str(resolved_spec.b_bits),
                "--c_bits",
                str(resolved_spec.c_bits),
            ]
        )

    optional_budgets = {
        "--BRAM": BRAM,
        "--FF": FF,
        "--LUT": LUT,
        "--ON_CHIP_MEM_SIZE": ON_CHIP_MEM_SIZE,
    }
    for option, value in optional_budgets.items():
        if value is not None:
            command.extend([option, str(value)])

    print("[gemm-dse] " + shlex.join(command), flush=True)
    subprocess.run(command, cwd=PROMETHEUS_ROOT, check=True)

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DseError("Prometheus did not generate:\n  " + "\n  ".join(missing))
    return output_dir


def replace_define(text: str, name: str, value: int) -> str:
    pattern = re.compile(rf"(?m)^\s*#\s*define\s+{name}\b.*$")
    replacement = f"#define {name} {value}"
    if pattern.search(text):
        return pattern.sub(replacement, text, count=1)
    return replacement + "\n" + text


def update_host_visible(path: Path, point: tuple[int, int, int]) -> None:
    if not path.is_file():
        raise DseError(f"Missing template file: {path}")

    i_size, j_size, k_size = point
    text = path.read_text(encoding="utf-8")
    text = replace_define(text, "GEMM_I", i_size)
    text = replace_define(text, "GEMM_J", j_size)
    text = replace_define(text, "GEMM_K", k_size)
    path.write_text(text, encoding="utf-8")


def extract_layout_blocks(host_cpp: str) -> tuple[str, str]:
    setup_start = re.search(r"(?m)^\s*float\s+A_ori\b", host_cpp)
    setup_end = re.search(r"(?m)^\s*cl_int\s+err\s*;", host_cpp)
    result_start = re.search(
        r"\bkernel_gemm\s*\(\s*A_ori\s*,\s*B_ori\s*,\s*C_ori\s*\)\s*;",
        host_cpp,
    )
    result_end = re.search(
        r'(?m)^\s*printf\s*\(\s*"C-simulation passed!\\n"\s*\)\s*;',
        host_cpp,
    )

    if not setup_start or not setup_end or setup_start.start() >= setup_end.start():
        raise DseError("Could not extract data layout from generated host.cpp")
    if not result_start or not result_end or result_start.start() >= result_end.start():
        raise DseError("Could not extract result layout from generated host.cpp")

    setup = textwrap.dedent(host_cpp[setup_start.start() : setup_end.start()]).strip()
    result = textwrap.dedent(host_cpp[result_start.start() : result_end.start()]).strip()
    return setup, result


def replace_marker_block(text: str, begin: str, end: str, body: str) -> str:
    pattern = re.compile(
        rf"(?ms)^(?P<indent>[ \t]*){re.escape(begin)}\s*$"
        rf".*?"
        rf"^(?P=indent){re.escape(end)}\s*$"
    )
    match = pattern.search(text)
    if not match:
        raise DseError(f"Missing marker block: {begin} ... {end}")

    indent = match.group("indent")
    replacement = (
        f"{indent}{begin}\n"
        f"{textwrap.indent(body, indent)}\n"
        f"{indent}{end}"
    )
    return text[: match.start()] + replacement + text[match.end() :]


def update_host_testbench(template_host: Path, generated_host: Path) -> None:
    if not template_host.is_file():
        raise DseError(f"Missing template file: {template_host}")

    host_text = template_host.read_text(encoding="utf-8")
    generated_text = generated_host.read_text(encoding="utf-8")
    setup, result = extract_layout_blocks(generated_text)

    host_text = replace_marker_block(host_text, DATA_BEGIN, DATA_END, setup)
    host_text = replace_marker_block(host_text, RESULT_BEGIN, RESULT_END, result)
    template_host.write_text(host_text, encoding="utf-8")


def resolve_precision(
    precision: str | None,
    bitwidth: int | None,
    a_bits: int | None,
    b_bits: int | None,
    c_bits: int | None,
) -> tuple[str, PrecisionRequest | None]:
    has_int_flags = any(x is not None for x in (bitwidth, a_bits, b_bits, c_bits))
    if precision is None and not has_int_flags:
        precision = DEFAULT_PRECISION
    if precision == "float32":
        if has_int_flags:
            raise TransformError(
                "Cannot combine --precision float32 with integer bitwidth flags"
            )
        return "float32", None
    if precision is None and bitwidth is None and a_bits is None and b_bits is None:
        raise TransformError(
            "Specify --a-bits and --b-bits, --bitwidth/-w, or --precision when setting --c-bits"
        )
    req = make_precision_request(
        precision=precision,
        bitwidth=bitwidth,
        a_bits=a_bits,
        b_bits=b_bits,
        c_bits=c_bits,
    )
    return req.label, req


def resolve_output_dir(
    precision_label: str,
    output_dir: Path | None,
    *,
    architecture: str,
    device: str,
    from_float: bool = False,
    compute_ii1: bool = False,
) -> Path:
    if output_dir is not None:
        return output_dir
    if precision_label == "float32":
        if compute_ii1:
            return DSE_DIR / "builds_ii1" / architecture / device
        return BUILD_DIR / architecture / device
    suffix = "_from_float" if from_float else ""
    if compute_ii1:
        suffix += "_ii1"
    return DSE_DIR / f"builds_{precision_label}{suffix}" / architecture / device


def patch_build_hw_config(
    build_dir: Path,
    *,
    hw_info: dict[str, object],
    architecture: str,
    device: str | None = None,
    clock_mhz: float | None = None,
    hls_clock_mhz: float | None = None,
) -> None:
    """Patch copied template build config files using hw_info (matching GEMM_SA)."""
    device_path = hw_info.get("DEVICE_PATH")
    if device_path:
        run_settings = build_dir / "run_settings.sh"
        if not run_settings.is_file():
            raise DseError(f"Missing required file: {run_settings}")
        patch_run_settings_device(run_settings, str(device_path))

        makefile = build_dir / "Makefile"
        if makefile.is_file():
            patch_makefile_device(
                makefile,
                str(device_path),
                architecture=architecture,
                device=device,
            )

    memory_targets = hw_info.get("MEMORY_TARGETS")
    if isinstance(memory_targets, dict) and memory_targets:
        for cfg in system_configs(build_dir):
            patch_system_cfg_memory(cfg, memory_targets, kernel_instance="kernel_nlp")

    if hls_clock_mhz is not None:
        hls_cfg = build_dir / "hls.cfg"
        if not hls_cfg.is_file():
            raise DseError(f"Missing required file: {hls_cfg}")
        patch_frequency_assignment(
            hls_cfg,
            "clock",
            int(round(float(hls_clock_mhz) * 1_000_000)),
        )

    if clock_mhz is not None:
        for cfg in system_configs(build_dir):
            patch_frequency_assignment(
                cfg,
                "freqHz",
                int(round(float(clock_mhz) * 1_000_000)),
            )


def resolve_template_dir(
    *,
    architecture: str = "versal",
    datatype_type: str = "floating",
) -> Path:
    """Resolve the architecture- and precision-specific template_build directory."""
    candidates = (
        TEMPLATE_DIR / datatype_type / architecture,
        TEMPLATE_DIR / architecture,
        TEMPLATE_DIR,
    )
    for candidate in candidates:
        if (candidate / "Makefile").is_file():
            return candidate
    raise DseError(
        f"Template build directory not found for datatype={datatype_type!r}, "
        f"architecture={architecture!r} under {TEMPLATE_DIR}"
    )


def create_build(
    point: tuple[int, int, int],
    prometheus_output: Path,
    force: bool,
    *,
    output_root: Path = BUILD_DIR,
    precision_request: PrecisionRequest | None = None,
    from_float: bool = False,
    compute_ii1: bool = False,
    hw_info: dict[str, object] | None = None,
    hw_info_path: Path | None = None,
    architecture: str = "versal",
    device: str = "vck190",
    clock_mhz: float | None = None,
    hls_clock_mhz: float | None = None,
    on_chip_mem_size: int | None = None,
    on_chip_mem_size_percentage: float = ON_CHIP_MEM_SIZE_PERCENTAGE,
) -> tuple[Path, str]:
    dir_name = point_dir_name(
        point,
        precision_request,
        from_float=from_float,
        compute_ii1=compute_ii1,
        on_chip_mem_size=on_chip_mem_size,
        on_chip_mem_size_percentage=on_chip_mem_size_percentage,
    )
    build_dir = output_root / dir_name
    datatype_type = "integer" if precision_request is not None else "floating"
    template_dir = resolve_template_dir(
        architecture=architecture,
        datatype_type=datatype_type,
    )

    if build_dir.exists():
        if not force:
            raise DseError(f"{build_dir} already exists; use --force")
        shutil.rmtree(build_dir)

    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(template_dir, build_dir)

    src_dir = build_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy output.cpp as kernel_nlp.cpp into build_dir
    shutil.copy2(prometheus_output / "src" / "output.cpp", src_dir / "kernel_nlp.cpp")
    shutil.copy2(prometheus_output / "src" / "output_2.h", src_dir / "output_2.h")

    update_host_visible(build_dir / "host" / "host_visible.h", point)
    update_host_visible(build_dir / "benchmark_host" / "host_visible.h", point)
    update_host_testbench(
        build_dir / "host" / "tb_gemm.cpp",
        prometheus_output / "src" / "host.cpp",
    )

    if hw_info is not None:
        effective_clock_mhz = (
            clock_mhz
            if clock_mhz is not None
            else resolve_default_clock_mhz(hw_info, datatype_type)
        )
        effective_hls_clock_mhz = (
            hls_clock_mhz
            if hls_clock_mhz is not None
            else resolve_default_clock_mhz(hw_info, datatype_type)
        )
        try:
            patch_build_hw_config(
                build_dir,
                hw_info=hw_info,
                architecture=architecture,
                device=device,
                clock_mhz=effective_clock_mhz,
                hls_clock_mhz=effective_hls_clock_mhz,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise DseError(str(exc)) from exc

    resolved_label = "float32"
    resolved_spec = None
    if precision_request is not None:
        resolved_spec = precision_request.resolve(gemm_k=point[2])
        transform_build_dir(
            build_dir,
            build_dir,
            spec=resolved_spec,
            compute_ii1=compute_ii1,
            force=force,
        )
        resolved_label = resolved_spec.name
    elif compute_ii1:
        transform_kernel_file_ii1(src_dir / "kernel_nlp.cpp")

    design_metadata: dict[str, object] = {
        "Experiment": dir_name,
        "architecture": architecture,
        "device": device,
        "GEMM_I": point[0],
        "GEMM_J": point[1],
        "GEMM_K": point[2],
        "datatype_type": "integer" if resolved_spec is not None else "floating",
        "precision": resolved_label,
        "SLR": SLR,
        "DSP_budget": DSP,
        "ON_CHIP_MEM_SOURCE": ON_CHIP_MEM_SOURCE,
        "ON_CHIP_MEM_SIZE_RAW": ON_CHIP_MEM_SIZE_RAW,
        "ON_CHIP_MEM_SIZE_PERCENTAGE": ON_CHIP_MEM_SIZE_PERCENTAGE,
        "ON_CHIP_MEM_SIZE": ON_CHIP_MEM_SIZE,
        "template_build": str(template_dir.resolve()),
    }
    if hw_info_path is not None:
        design_metadata["hw_info_json"] = str(hw_info_path)
    if resolved_spec is not None:
        design_metadata["datatype_input_a_bits"] = resolved_spec.a_bits
        design_metadata["datatype_input_b_bits"] = resolved_spec.b_bits
        design_metadata["datatype_output_bits"] = resolved_spec.c_bits
        design_metadata["datatype_accum_bits"] = resolved_spec.c_bits
        if from_float:
            design_metadata["from_float"] = True
    if compute_ii1:
        design_metadata["compute_ii1"] = True
    if clock_mhz is not None:
        design_metadata["clock"] = clock_mhz
    if hls_clock_mhz is not None:
        design_metadata["hls_clock"] = hls_clock_mhz

    (build_dir / "design.json").write_text(
        json.dumps(design_metadata, indent=4),
        encoding="utf-8",
    )

    return build_dir, resolved_label


def main() -> int:
    global DSP, ON_CHIP_MEM_SOURCE, ON_CHIP_MEM_SIZE_PERCENTAGE, ON_CHIP_MEM_SIZE_RAW, ON_CHIP_MEM_SIZE
    parser = argparse.ArgumentParser(
        description="Generate the GEMM points configured in GEMM_TRIPLETS."
    )
    parser.add_argument("--reuse-prometheus", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help=(
            "Target build precision: 'float32' (default) or signed HLS ap_int as "
            "'int<W>', 'ap_int<W>', 'a<Wa>_b<Wb>[_c<Wc>]', or "
            "'int<Wa>_int<Wb>[_int<Wc>]'. When C width is omitted, defaults per "
            "design to a_bits + b_bits + 1 + ceil(log2(K))."
        ),
    )
    parser.add_argument(
        "-w",
        "--bitwidth",
        type=int,
        default=None,
        help=(
            f"Shorthand setting both A and B to signed ap_int<W> "
            f"({MIN_BITWIDTH}..{MAX_AB_BITWIDTH})."
        ),
    )
    parser.add_argument(
        "--a-bits",
        type=int,
        default=None,
        help=f"Signed ap_int bitwidth for A ({MIN_BITWIDTH}..{MAX_AB_BITWIDTH}).",
    )
    parser.add_argument(
        "--b-bits",
        type=int,
        default=None,
        help=f"Signed ap_int bitwidth for B ({MIN_BITWIDTH}..{MAX_AB_BITWIDTH}).",
    )
    parser.add_argument(
        "--c-bits",
        type=int,
        default=None,
        help=(
            f"Signed ap_int bitwidth for C ({MIN_BITWIDTH}..{MAX_C_BITWIDTH}). "
            "Defaults per design to a_bits + b_bits + 1 + ceil(log2(K))."
        ),
    )
    parser.add_argument(
        "--from-float",
        action="store_true",
        help=(
            "When generating integer builds, run (or reuse) Prometheus in float32 "
            "mode (dse/generated/gemm_I_J_K) and apply transform_to_int afterward "
            "instead of invoking the integer-aware Prometheus compiler."
        ),
    )
    parser.add_argument(
        "--ii1",
        "--compute-ii1",
        dest="compute_ii1",
        action="store_true",
        help=(
            "Rewrite compute '#pragma HLS pipeline II = 2' pragmas to 'II = 1' "
            "inside compute functions (works for both float32 and integer builds)."
        ),
    )
    parser.add_argument(
        "--hw-info-json",
        "--device",
        dest="hw_info_json",
        type=str,
        default=str(DEFAULT_HW_INFO_PATH),
        help=(
            "Hardware profile JSON path or board name (e.g. dse/hw_info.json.vck190 "
            f"or vck190). Default: {DEFAULT_HW_INFO_PATH}. "
            "Sets DSP, ON_CHIP_MEM_SIZE, DEVICE_PATH, MEMORY_TARGETS, and architecture."
        ),
    )
    parser.add_argument(
        "--on-chip-mem-size-percentage",
        "--mem-percentage",
        dest="on_chip_mem_size_percentage",
        type=float,
        default=ON_CHIP_MEM_SIZE_PERCENTAGE,
        help=(
            "Fraction of raw on-chip memory capacity to budget for Prometheus "
            f"(default: {ON_CHIP_MEM_SIZE_PERCENTAGE:g})."
        ),
    )
    parser.add_argument(
        "--on-chip-mem-source",
        "--mem-source",
        dest="on_chip_mem_source",
        choices=("bram", "bram_uram"),
        default=ON_CHIP_MEM_SOURCE,
        help=(
            "How to compute raw ON_CHIP_MEM_SIZE (in 32-bit words) from hw_info.json: "
            "'bram' = 512 * BRAM18K (default), "
            "'bram_uram' = 512 * BRAM18K + 8192 * URAM."
        ),
    )
    parser.add_argument(
        "--clock",
        type=float,
        default=None,
        help="Optional kernel link clock frequency in MHz (patches freqHz in system*.cfg).",
    )
    parser.add_argument(
        "--hls-clock",
        type=float,
        default=None,
        help="Optional HLS compile clock frequency in MHz (patches clock in hls.cfg).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output root directory for generated builds "
            "(default: dse/builds[_<precision>[_from_float][_ii1]]/<architecture>/<device>)."
        ),
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately when one GEMM point fails. By default, continue.",
    )
    args = parser.parse_args()

    if not (PROMETHEUS_ROOT / "main.py").is_file():
        parser.error(f"Prometheus main.py not found in {PROMETHEUS_ROOT}")

    if not GEMM_TRIPLETS:
        parser.error("GEMM_TRIPLETS is empty")

    for point in GEMM_TRIPLETS:
        if len(point) != 3 or min(point) <= 0:
            parser.error(f"Invalid GEMM triplet: {point!r}")

    if args.on_chip_mem_size_percentage <= 0:
        parser.error("--on-chip-mem-size-percentage must be positive")
    if args.clock is not None and args.clock <= 0:
        parser.error("--clock must be positive")
    if args.hls_clock is not None and args.hls_clock <= 0:
        parser.error("--hls-clock must be positive")

    ON_CHIP_MEM_SOURCE = args.on_chip_mem_source
    ON_CHIP_MEM_SIZE_PERCENTAGE = args.on_chip_mem_size_percentage
    try:
        (
            hw_info_path,
            hw_info,
            architecture,
            device_name,
            DSP,
            ON_CHIP_MEM_SIZE_RAW,
        ) = load_hw_context(args.hw_info_json, mem_source=ON_CHIP_MEM_SOURCE)
    except DseError as exc:
        parser.error(str(exc))

    ON_CHIP_MEM_SIZE = int(ON_CHIP_MEM_SIZE_RAW * ON_CHIP_MEM_SIZE_PERCENTAGE)
    print(
        f"[gemm-dse] device={device_name} architecture={architecture} ({hw_info_path}): "
        f"DSP={DSP}, mem_source={ON_CHIP_MEM_SOURCE}, "
        f"ON_CHIP_MEM_SIZE_RAW={ON_CHIP_MEM_SIZE_RAW}, "
        f"ON_CHIP_MEM_SIZE_PERCENTAGE={ON_CHIP_MEM_SIZE_PERCENTAGE:g}, "
        f"ON_CHIP_MEM_SIZE={ON_CHIP_MEM_SIZE}",
        flush=True,
    )

    for name, value in {
        "SLR": SLR,
        "DSP": DSP,
        "BRAM": BRAM,
        "FF": FF,
        "LUT": LUT,
        "ON_CHIP_MEM_SIZE": ON_CHIP_MEM_SIZE,
    }.items():
        if value is not None and value <= 0:
            parser.error(f"{name} must be positive or None")

    try:
        precision_label, precision_request = resolve_precision(
            args.precision,
            args.bitwidth,
            args.a_bits,
            args.b_bits,
            args.c_bits,
        )
    except TransformError as exc:
        parser.error(str(exc))

    prometheus_root = PROMETHEUS_OUTPUT_DIR / architecture / device_name
    prometheus_precision = None if args.from_float else precision_request
    output_root = resolve_output_dir(
        precision_label,
        args.output_dir,
        architecture=architecture,
        device=device_name,
        from_float=args.from_float and precision_request is not None,
        compute_ii1=args.compute_ii1,
    )
    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    for point in dict.fromkeys(GEMM_TRIPLETS):
        base_name = point_name(point)
        prom_dir_name = point_dir_name(
            point,
            prometheus_precision,
            on_chip_mem_size=ON_CHIP_MEM_SIZE,
            on_chip_mem_size_percentage=ON_CHIP_MEM_SIZE_PERCENTAGE,
        )
        dir_name = point_dir_name(
            point,
            precision_request,
            from_float=args.from_float,
            compute_ii1=args.compute_ii1,
            on_chip_mem_size=ON_CHIP_MEM_SIZE,
            on_chip_mem_size_percentage=ON_CHIP_MEM_SIZE_PERCENTAGE,
        )
        mode_parts: list[str] = []
        if args.from_float and precision_request is not None:
            mode_parts.append("via float32 + transform_to_int")
        if args.compute_ii1:
            mode_parts.append("compute II=1")
        mode_note = (" " + ", ".join(mode_parts)) if mode_parts else ""
        print(f"[gemm-dse] generating {dir_name} ({precision_label}{mode_note})", flush=True)

        try:
            generated = run_prometheus(
                point,
                args.force,
                args.reuse_prometheus,
                prometheus_root=prometheus_root,
                precision_request=prometheus_precision,
                on_chip_mem_size=ON_CHIP_MEM_SIZE,
                on_chip_mem_size_percentage=ON_CHIP_MEM_SIZE_PERCENTAGE,
            )
            build, resolved_label = create_build(
                point,
                generated,
                args.force,
                output_root=output_root,
                precision_request=precision_request,
                from_float=args.from_float,
                compute_ii1=args.compute_ii1,
                hw_info=hw_info,
                hw_info_path=hw_info_path,
                architecture=architecture,
                device=device_name,
                clock_mhz=args.clock,
                hls_clock_mhz=args.hls_clock,
                on_chip_mem_size=ON_CHIP_MEM_SIZE,
                on_chip_mem_size_percentage=ON_CHIP_MEM_SIZE_PERCENTAGE,
            )
        except (DseError, TransformError, ComputeII1Error, OSError, subprocess.CalledProcessError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            failed.append((dir_name, message))
            print(
                f"[gemm-dse] FAILED {dir_name}: {message}",
                file=sys.stderr,
                flush=True,
            )

            if args.stop_on_error:
                break

            continue
        except Exception as exc:
            # Catch unexpected per-design failures without swallowing
            # KeyboardInterrupt or SystemExit.
            message = f"{type(exc).__name__}: {exc}"
            failed.append((dir_name, message))
            print(
                f"[gemm-dse] FAILED {dir_name}: {message}",
                file=sys.stderr,
                flush=True,
            )

            if args.stop_on_error:
                break

            continue
        finally:
            # Fix permissions for all created paths for this matrix point
            fix_permissions(INPUT_DIR / f"{base_name}.c")
            fix_permissions(prometheus_root / prom_dir_name)
            fix_permissions(output_root / dir_name)
            fix_permissions(INPUT_DIR)
            fix_permissions(prometheus_root)
            fix_permissions(output_root)

        succeeded.append(dir_name)
        print(f"[gemm-dse] created {build} ({resolved_label})", flush=True)

    print(
        f"[gemm-dse] complete: "
        f"{len(succeeded)} succeeded, {len(failed)} failed",
        flush=True,
    )

    if failed:
        print("[gemm-dse] failed designs:", file=sys.stderr)
        for name, message in failed:
            print(f"  - {name}: {message}", file=sys.stderr)

    # All designs are attempted, but return non-zero if any point failed.
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())