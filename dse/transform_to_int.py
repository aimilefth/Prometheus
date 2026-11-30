#!/usr/bin/env python3
"""Transform Prometheus float32 GEMM HLS builds into arbitrary-bitwidth ap_int builds.

Uses Vitis HLS `<ap_int.h>` signed arbitrary-precision integers:
  * A and B on-chip (FIFOs, BRAM/URAM buffers, compute): ap_int<W>  (1 <= W <= 32)
  * C on-chip and off-chip: ap_int<32>
  * Off-chip m_axi bus ports (vA, vB) and host buffers:
      smallest byte-aligned power-of-2 container >= W:
        1..8  bits -> ap_int<8>  on m_axi, int8_t  on host
        9..16 bits -> ap_int<16> on m_axi, int16_t on host
       17..32 bits -> ap_int<32> on m_axi, int32_t on host
    When W < bus width, load_vA/load_vB narrow each lane from ap_int<BUS_W> to
    ap_int<W> in a fully unrolled loop (zero-cost wire slicing in RTL, II=1).
    This guarantees legal power-of-2 m_axi port widths (8..512 bits) and exact
    byte-for-byte layout agreement with XRT host buffers for every W in 1..32.

Can be imported and called from gemm_dse.py or run standalone from the CLI:
  python3 dse/transform_to_int.py --bitwidth 4 <input_build_dir> <output_build_dir>
  python3 dse/transform_to_int.py --precision int6 <input_build_dir> <output_build_dir>
  python3 dse/transform_to_int.py --bitwidth 12 --in-place <build_dir>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys


MIN_BITWIDTH = 1
MAX_BITWIDTH = 32
ACCUM_BITWIDTH = 32
DEFAULT_BITWIDTH = 8
DEFAULT_PRECISION = f"int{DEFAULT_BITWIDTH}"

_PRECISION_RE = re.compile(r"^(?:ap_)?int(?:<(\d+)>|(\d+))$")


class TransformError(RuntimeError):
    """Raised when a build cannot be cleanly transformed to integer types."""


def _bus_bitwidth_for(bits: int) -> int:
    if bits <= 8:
        return 8
    if bits <= 16:
        return 16
    if bits <= 32:
        return 32
    raise TransformError(f"Unsupported bitwidth {bits}; maximum supported is {MAX_BITWIDTH}")


def _host_cstdint_for(bus_bits: int) -> str:
    return {8: "int8_t", 16: "int16_t", 32: "int32_t"}[bus_bits]


@dataclass(frozen=True)
class IntPrecisionSpec:
    """Target signed ap_int data types for GEMM operands A, B and accumulator C."""

    ab_bits: int
    c_bits: int = ACCUM_BITWIDTH

    def __post_init__(self) -> None:
        if not (MIN_BITWIDTH <= self.ab_bits <= MAX_BITWIDTH):
            raise TransformError(
                f"Bitwidth for A/B must be in [{MIN_BITWIDTH}, {MAX_BITWIDTH}], "
                f"got {self.ab_bits}"
            )
        if self.c_bits != ACCUM_BITWIDTH:
            raise TransformError(
                f"Output C bitwidth is fixed at {ACCUM_BITWIDTH}, got {self.c_bits}"
            )

    @property
    def name(self) -> str:
        return f"int{self.ab_bits}"

    @property
    def ab_bus_bits(self) -> int:
        return _bus_bitwidth_for(self.ab_bits)

    @property
    def c_bus_bits(self) -> int:
        return _bus_bitwidth_for(self.c_bits)

    @property
    def needs_ab_narrowing(self) -> bool:
        return self.ab_bits != self.ab_bus_bits

    # Kernel (HLS) scalar types using ap_int<W>
    @property
    def a_kernel_scalar(self) -> str:
        return f"ap_int<{self.ab_bits}>"

    @property
    def b_kernel_scalar(self) -> str:
        return f"ap_int<{self.ab_bits}>"

    @property
    def c_kernel_scalar(self) -> str:
        return f"ap_int<{self.c_bits}>"

    # Host (standard C++ <cstdint>) storage types matching m_axi bus container width
    @property
    def a_host_scalar(self) -> str:
        return _host_cstdint_for(self.ab_bus_bits)

    @property
    def b_host_scalar(self) -> str:
        return _host_cstdint_for(self.ab_bus_bits)

    @property
    def c_host_scalar(self) -> str:
        return _host_cstdint_for(self.c_bus_bits)

    @property
    def ab_min(self) -> int:
        return -(1 << (self.ab_bits - 1))

    @property
    def ab_max(self) -> int:
        return (1 << (self.ab_bits - 1)) - 1

    def kernel_scalar_for(self, matrix: str) -> str:
        if matrix in ("A", "B"):
            return f"ap_int<{self.ab_bits}>"
        if matrix == "C":
            return f"ap_int<{self.c_bits}>"
        raise TransformError(f"Unknown matrix identifier: {matrix!r}")

    def host_scalar_for(self, matrix: str) -> str:
        if matrix in ("A", "B"):
            return self.a_host_scalar
        if matrix == "C":
            return self.c_host_scalar
        raise TransformError(f"Unknown matrix identifier: {matrix!r}")

    def stream_vec_for(self, matrix: str, width: str | int) -> str:
        """Vector typedef name for on-chip HLS streams / tmp_fifo."""
        bits = self.ab_bits if matrix in ("A", "B") else self.c_bits
        if matrix not in ("A", "B", "C"):
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")
        return f"ap_int{bits}_{width}"

    def bus_vec_for(self, matrix: str, width: str | int) -> str:
        """Vector typedef name for off-chip m_axi array ports (vA, vB, vC)."""
        bits = self.ab_bus_bits if matrix in ("A", "B") else self.c_bus_bits
        if matrix not in ("A", "B", "C"):
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")
        return f"ap_int{bits}_{width}"

    def rand_expr_for(self, matrix: str, *, std_prefix: bool = False) -> str:
        """C++ expression yielding a random signed integer in [ab_min, ab_max]."""
        if matrix not in ("A", "B", "C"):
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")
        rand_fn = "std::rand()" if std_prefix else "rand()"
        bits = self.ab_bits
        if bits <= 15:
            span = 1 << bits
            half = 1 << (bits - 1)
            return f"(({rand_fn} % {span}) - {half})"
        mask = (1 << bits) - 1
        half = 1 << (bits - 1)
        return (
            f"(static_cast<int64_t>("
            f"((static_cast<uint64_t>({rand_fn}) << 31) ^ static_cast<uint64_t>({rand_fn}))"
            f" & 0x{mask:x}ULL) - {half}LL)"
        )


def parse_precision_bitwidth(precision: str) -> int:
    """Parse precision strings like 'int4', 'int8', 'ap_int6', 'ap_int<12>'."""
    match = _PRECISION_RE.match(precision.strip())
    if not match:
        raise TransformError(
            f"Unsupported integer precision {precision!r}; "
            f"expected 'int<W>' or 'ap_int<W>' with {MIN_BITWIDTH} <= W <= {MAX_BITWIDTH} "
            f"(e.g. int4, int6, int8, int12, int16)"
        )
    bits = int(match.group(1) or match.group(2))
    if not (MIN_BITWIDTH <= bits <= MAX_BITWIDTH):
        raise TransformError(
            f"Bitwidth {bits} out of supported range [{MIN_BITWIDTH}, {MAX_BITWIDTH}]"
        )
    return bits


def make_precision_spec(
    *,
    precision: str | None = None,
    bitwidth: int | None = None,
) -> IntPrecisionSpec:
    """Construct an IntPrecisionSpec from a precision string and/or explicit bitwidth."""
    if precision is not None and bitwidth is not None:
        parsed = parse_precision_bitwidth(precision)
        if parsed != bitwidth:
            raise TransformError(
                f"Conflicting precision ({precision!r} -> {parsed}b) and "
                f"bitwidth ({bitwidth}b)"
            )
        return IntPrecisionSpec(ab_bits=bitwidth)
    if bitwidth is not None:
        return IntPrecisionSpec(ab_bits=bitwidth)
    if precision is not None:
        return IntPrecisionSpec(ab_bits=parse_precision_bitwidth(precision))
    return IntPrecisionSpec(ab_bits=DEFAULT_BITWIDTH)


INT8_SPEC = IntPrecisionSpec(ab_bits=DEFAULT_BITWIDTH)


def _strip_comments_and_strings(code: str) -> str:
    """Remove C/C++ comments and string literals for stray-type verification."""
    pattern = re.compile(
        r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
        re.DOTALL,
    )
    return pattern.sub(" ", code)


def _assert_no_stray_floats(code: str, filename: str) -> None:
    stripped = _strip_comments_and_strings(code)
    matches = sorted(set(re.findall(r"\bfloat\d*\b", stripped)))
    if matches:
        offending = [
            f"  line {idx}: {line.strip()}"
            for idx, line in enumerate(code.splitlines(), start=1)
            if re.search(r"\bfloat\d*\b", _strip_comments_and_strings(line))
        ]
        preview = "\n".join(offending[:10])
        raise TransformError(
            f"Stray float token(s) {matches} remain in {filename}:\n{preview}"
        )


def _ensure_include(text: str, header: str) -> str:
    include_line = f"#include <{header}>"
    if re.search(rf"(?m)^[ \t]*#\s*include\s*<{re.escape(header)}>[ \t]*$", text):
        return text

    include_matches = list(
        re.finditer(r"(?m)^[ \t]*#\s*include\s+[<\"][^>\"]+[>\"][ \t]*$", text)
    )
    if include_matches:
        insert_at = include_matches[-1].end()
        return text[:insert_at] + "\n" + include_line + text[insert_at:]
    return include_line + "\n" + text


def _build_vector_typedefs(widths: list[int], spec: IntPrecisionSpec) -> str:
    bitwidths: list[int] = []
    for bits in (spec.ab_bits, spec.ab_bus_bits, spec.c_bits):
        if bits not in bitwidths:
            bitwidths.append(bits)

    scalar_aliases = "\n".join(
        [
            f"typedef {spec.a_kernel_scalar} data_a_t;",
            f"typedef {spec.b_kernel_scalar} data_b_t;",
            f"typedef {spec.c_kernel_scalar} data_c_t;",
        ]
    )

    blocks: list[str] = [scalar_aliases]
    for bits in bitwidths:
        lines = [
            f"typedef hls::vector<ap_int<{bits}>, {width}> ap_int{bits}_{width};"
            for width in widths
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _replace_kernel_decl_types(text: str, spec: IntPrecisionSpec) -> str:
    """Replace stream, vector-port, and on-chip buffer float types in kernel code."""
    # 1. hls::stream<floatN> [&] fifo_{A|B|C}... -> exact ap_int<W> / ap_int<32> vector
    text = re.sub(
        r"\bhls::stream\s*<\s*float(\d+)\s*>(\s*&?\s*)(fifo_([ABC])\w*)",
        lambda m: (
            f"hls::stream<{spec.stream_vec_for(m.group(4), m.group(1))}>"
            f"{m.group(2)}{m.group(3)}"
        ),
        text,
    )

    # 2. Vector port arguments: floatN v{A|B|C}... -> byte-aligned ap_int<BUS_W> vector
    text = re.sub(
        r"\bfloat(\d+)(\s+(?:\*\s*)?)(v([ABC])\w*)(?=\s*(?:\[|[,;\)]))",
        lambda m: f"{spec.bus_vec_for(m.group(4), m.group(1))}{m.group(2)}{m.group(3)}",
        text,
    )

    # 3. Scalar on-chip buffer declarations and parameters: float {A|B|C}[_k][...]
    text = re.sub(
        r"\bfloat(\s+)(([ABC])(?:_\d+)?\s*\[)",
        lambda m: f"{spec.kernel_scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
        text,
    )

    return text


def _replace_tmp_fifo_decls(text: str, spec: IntPrecisionSpec) -> str:
    """Replace local tmp_fifo declarations inside read/write FIFO helper functions."""
    # Case 1: floatN var = fifo_{A|B|C}...read();
    text = re.sub(
        r"\bfloat(\d+)(\s+\w+\s*=\s*fifo_([ABC])\w*\s*\.\s*read\s*\()",
        lambda m: f"{spec.stream_vec_for(m.group(3), m.group(1))}{m.group(2)}",
        text,
    )

    # Case 2: floatN var; followed later by fifo_{A|B|C}...write(var);
    def _replace_uninit_tmp(match: re.Match[str]) -> str:
        width = match.group(1)
        ws = match.group(2)
        var_name = match.group(3)
        tail = text[match.end() :]
        func_end = tail.find("\n}\n")
        window = tail[:func_end] if func_end != -1 else tail
        write_match = re.search(
            rf"\bfifo_([ABC])\w*\s*\.\s*write\s*\(\s*{re.escape(var_name)}\s*\)",
            window,
        )
        if write_match:
            matrix = write_match.group(1)
            return f"{spec.stream_vec_for(matrix, width)}{ws}{var_name};"
        return match.group(0)

    text = re.sub(r"\bfloat(\d+)(\s+)(\w+)\s*;", _replace_uninit_tmp, text)
    return text


def _insert_load_narrowing(text: str, spec: IntPrecisionSpec) -> str:
    """When ab_bits < ab_bus_bits, narrow bus vectors to ap_int<ab_bits> in load_vA/vB."""
    if not spec.needs_ab_narrowing:
        return text

    func_pattern = re.compile(
        r"(void\s+load_v([AB])\w*\s*\(\s*"
        r"hls::stream<(\w+)>\s*&\s*(fifo_[AB]\w*)\s*,\s*"
        r"(\w+)\s+(v[AB]\w*)\s*\[\s*\d+\s*\]\s*\)\s*\{)"
        r"(.*?)"
        r"(\n\})",
        re.DOTALL,
    )

    def _rewrite_load(match: re.Match[str]) -> str:
        header = match.group(1)
        stream_vec = match.group(3)
        fifo_name = match.group(4)
        bus_vec = match.group(5)
        port_name = match.group(6)
        body = match.group(7)
        closing = match.group(8)

        lane_match = re.search(r"_(\d+)$", stream_vec)
        if not lane_match:
            raise TransformError(
                f"Could not determine vector lane count from stream type {stream_vec!r}"
            )
        lanes = int(lane_match.group(1))

        write_pattern = re.compile(
            rf"(?m)^(?P<indent>[ \t]*){re.escape(fifo_name)}\.write\(\s*{re.escape(port_name)}\[(?P<idx>[^\]]+)\]\s*\)\s*;"
        )

        def _narrow_write(wm: re.Match[str]) -> str:
            indent = wm.group("indent")
            idx = wm.group("idx")
            return (
                f"{indent}{bus_vec} raw = {port_name}[{idx}];\n"
                f"{indent}{stream_vec} narrow;\n"
                f"{indent}for (int lane = 0; lane < {lanes}; lane++) {{\n"
                f"#pragma HLS unroll\n"
                f"{indent}  narrow[lane] = raw[lane];\n"
                f"{indent}}}\n"
                f"{indent}{fifo_name}.write(narrow);"
            )

        new_body, count = write_pattern.subn(_narrow_write, body, count=1)
        if count != 1:
            raise TransformError(
                f"Could not locate `{fifo_name}.write({port_name}[...])` in load function"
            )
        return header + new_body + closing

    return func_pattern.sub(_rewrite_load, text)


def transform_output_header(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert Prometheus src/output_2.h from float32 to ap_int types."""
    text = _ensure_include(text, "ap_int.h")

    typedef_pattern = re.compile(
        r"(?m)(?:^[ \t]*typedef\s+hls::vector\s*<\s*float\s*,\s*\d+\s*>\s*float\d+\s*;[ \t]*\n?)+"
    )
    existing_widths = {
        int(w)
        for w in re.findall(
            r"typedef\s+hls::vector\s*<\s*float\s*,\s*(\d+)\s*>\s*float\d+\s*;",
            text,
        )
    }
    widths = sorted(existing_widths | {16, 8, 4, 2, 1}, reverse=True)
    replacement_typedefs = _build_vector_typedefs(widths, spec) + "\n"

    if not typedef_pattern.search(text):
        raise TransformError(
            "Could not find `typedef hls::vector<float, ...>` declarations in output_2.h"
        )
    text = typedef_pattern.sub(replacement_typedefs, text, count=1)
    text = _replace_kernel_decl_types(text, spec)
    _assert_no_stray_floats(text, "src/output_2.h")
    return text


def transform_kernel_source(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert Prometheus src/kernel_nlp.cpp from float32 to ap_int types."""
    text = _replace_kernel_decl_types(text, spec)
    text = _replace_tmp_fifo_decls(text, spec)
    text = _insert_load_narrowing(text, spec)

    # Zero initialization in task0_intra: C[i1][j1] = 0.0; -> C[i1][j1] = 0;
    text = re.sub(
        r"(\bC(?:\[[^\]]+\])+\s*=\s*)0\.0+f?\b",
        r"\g<1>0",
        text,
    )

    _assert_no_stray_floats(text, "src/kernel_nlp.cpp")
    return text


def transform_host_visible(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Update host_visible.h comments, bitwidth macros, and host dtype aliases."""
    text = re.sub(
        r"//\s*Buffer sizes\s*\(float elements\)",
        (
            f"// Buffer sizes (elements: A=ap_int<{spec.ab_bits}> [{spec.a_host_scalar}], "
            f"B=ap_int<{spec.ab_bits}> [{spec.b_host_scalar}], "
            f"C=ap_int<{spec.c_bits}> [{spec.c_host_scalar}])"
        ),
        text,
    )
    text = _ensure_include(text, "cstdint")

    if "gemm_a_t" not in text:
        aliases = (
            f"\n#define GEMM_AB_BITWIDTH {spec.ab_bits}\n"
            f"#define GEMM_C_BITWIDTH {spec.c_bits}\n\n"
            f"using gemm_a_t = {spec.a_host_scalar};\n"
            f"using gemm_b_t = {spec.b_host_scalar};\n"
            f"using gemm_c_t = {spec.c_host_scalar};\n"
        )
        m = re.search(r"(?m)^[ \t]*#\s*include\s*<cstdint>[ \t]*$", text)
        if m:
            text = text[: m.end()] + "\n" + aliases + text[m.end() :]
        else:
            text = aliases + "\n" + text

    return text


def transform_host_gemm_header(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert host/host_gemm_fpga.h or benchmark_host/host_gemm_fpga.h."""
    text = _ensure_include(text, "cstdint")

    text = re.sub(
        r"\bfloat\s*\*\s*get_inA_ptr\s*\(\s*\)",
        f"{spec.a_host_scalar}* get_inA_ptr()",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*get_inB_ptr\s*\(\s*\)",
        f"{spec.b_host_scalar}* get_inB_ptr()",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*get_outC_ptr\s*\(\s*\)",
        f"{spec.c_host_scalar}* get_outC_ptr()",
        text,
    )

    text = re.sub(
        r"\bfloat\s*\*\s*inA_host_ptr\b",
        f"{spec.a_host_scalar}* inA_host_ptr",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*inB_host_ptr\b",
        f"{spec.b_host_scalar}* inB_host_ptr",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*outC_host_ptr\b",
        f"{spec.c_host_scalar}* outC_host_ptr",
        text,
    )

    text = re.sub(
        r"//\s*Sizes\s*\(in floats\)",
        (
            f"// Sizes (in elements: A=ap_int<{spec.ab_bits}> [{spec.a_host_scalar}], "
            f"B=ap_int<{spec.ab_bits}> [{spec.b_host_scalar}], "
            f"C=ap_int<{spec.c_bits}> [{spec.c_host_scalar}])"
        ),
        text,
    )

    _assert_no_stray_floats(text, "host_gemm_fpga.h")
    return text


def transform_host_gemm_source(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert host/host_gemm_fpga.cpp or benchmark_host/host_gemm_fpga.cpp."""
    text = re.sub(
        r"(A_BYTES\s*=\s*A_ELEMS\s*\*\s*sizeof\s*\()\s*float\s*(\))",
        rf"\g<1>{spec.a_host_scalar}\g<2>",
        text,
    )
    text = re.sub(
        r"(B_BYTES\s*=\s*B_ELEMS\s*\*\s*sizeof\s*\()\s*float\s*(\))",
        rf"\g<1>{spec.b_host_scalar}\g<2>",
        text,
    )
    text = re.sub(
        r"(C_BYTES\s*=\s*C_ELEMS\s*\*\s*sizeof\s*\()\s*float\s*(\))",
        rf"\g<1>{spec.c_host_scalar}\g<2>",
        text,
    )

    text = re.sub(
        r"(inA_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.a_host_scalar}*\g<2>",
        text,
    )
    text = re.sub(
        r"(inB_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.b_host_scalar}*\g<2>",
        text,
    )
    text = re.sub(
        r"(outC_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.c_host_scalar}*\g<2>",
        text,
    )

    # Avoid printing int8_t* (signed char*) as a C-string on error paths.
    text = re.sub(
        r'(std::cerr\s*<<\s*"\s*inA:\s*"\s*<<\s*)(inA_host_ptr\b)',
        r"\g<1>(void*)\g<2>",
        text,
    )
    text = re.sub(
        r'(std::cerr\s*<<\s*"\s*inB:\s*"\s*<<\s*)(inB_host_ptr\b)',
        r"\g<1>(void*)\g<2>",
        text,
    )
    text = re.sub(
        r'(std::cerr\s*<<\s*"\s*outC:\s*"\s*<<\s*)(outC_host_ptr\b)',
        r"\g<1>(void*)\g<2>",
        text,
    )

    text = re.sub(
        r"\bfloat\s*\*\s*(FPGA_GEMM::get_inA_ptr\s*\(\s*\))",
        rf"{spec.a_host_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(FPGA_GEMM::get_inB_ptr\s*\(\s*\))",
        rf"{spec.b_host_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(FPGA_GEMM::get_outC_ptr\s*\(\s*\))",
        rf"{spec.c_host_scalar}* \g<1>",
        text,
    )

    _assert_no_stray_floats(text, "host_gemm_fpga.cpp")
    return text


def transform_host_tb(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert host/tb_gemm.cpp (CPU reference, data layout, and verification)."""
    text = _ensure_include(text, "cstdint")

    # 1. CPU reference kernel_gemm signature & body (wrapping 32-bit math matches ap_int<32>).
    text = re.sub(
        r"\bfloat(\s+)(([ABC])\s*\[)",
        lambda m: f"{spec.host_scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
        text,
    )
    text = re.sub(
        r"(\bC\[i\]\[j\]\s*=\s*)0\.0+f?\b",
        r"\g<1>0",
        text,
    )
    text = re.sub(
        r"C\[i\]\[j\]\s*\+=\s*A\[i\]\[k\]\s*\*\s*B\[k\]\[j\]\s*;",
        (
            "C[i][j] = static_cast<int32_t>("
            "static_cast<uint32_t>(C[i][j]) + "
            "static_cast<uint32_t>("
            "static_cast<int64_t>(A[i][k]) * static_cast<int64_t>(B[k][j])));"
        ),
        text,
    )

    # 2. Data-layout array declarations: A_ori, A_new_0, A_new_before_trans_0, etc.
    text = re.sub(
        r"\bfloat(\s+)(([ABC])_(?:ori|new(?:_before_trans)?_\d+)\s*\[)",
        lambda m: f"{spec.host_scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
        text,
    )

    # 3. Temporary scalar variable `float val;` -> `int64_t val;`
    text = re.sub(r"\bfloat(\s+val\s*;)", r"int64_t\g<1>", text)

    # 4. Random initialization within exact signed ap_int<W> range [-2^(W-1), 2^(W-1)-1].
    def _replace_rand_init(match: re.Match[str]) -> str:
        tail = text[match.end() : match.end() + 200]
        mat_match = re.search(r"\b([ABC])_ori\s*\[", tail)
        matrix = mat_match.group(1) if mat_match else "A"
        return f"val = {spec.rand_expr_for(matrix, std_prefix=False)};"

    text = re.sub(
        r"val\s*=\s*\(\s*\(\s*float\s*\)\s*(?:std::)?rand\s*\(\s*\)\s*/\s*RAND_MAX\s*\)\s*;",
        _replace_rand_init,
        text,
    )

    # Cast `val` when storing into A, B, or C buffers to avoid narrowing warnings.
    text = re.sub(
        r"(\b([ABC])_(?:ori(?:\[[^\]]+\]){2}|new(?:_before_trans)?_\d+\[[^\]]+\])\s*=\s*)val\s*;",
        lambda m: f"{m.group(1)}static_cast<{spec.host_scalar_for(m.group(2))}>(val);",
        text,
    )

    # 5. Result verification: replace float tolerance check with exact integer equality.
    text = re.sub(
        r"if\s*\(\s*abs\s*\(\s*(C_ori\[[^\]]+\]\[[^\]]+\])\s*-\s*"
        r"(C_new_before_trans_\d+\[[^\]]+\])\s*\)\s*>\s*[0-9.eE+-]+f?\s*\)",
        r"if (\1 != \2)",
        text,
    )
    text = re.sub(
        r'printf\s*\(\s*"Error in C\.\.\.\s*%d\s+%d\s+%f\s+%f\\n"\s*,\s*'
        r"(\w+)\s*,\s*(\w+)\s*,\s*(C_ori\[[^\]]+\]\[[^\]]+\])\s*,\s*"
        r"(C_new_before_trans_\d+\[[^\]]+\])\s*\)\s*;",
        (
            r'printf("Error in C... %d  %d %lld %lld\\n", \1, \2, '
            r"static_cast<long long>(\3), static_cast<long long>(\4));"
        ),
        text,
    )

    _assert_no_stray_floats(text, "host/tb_gemm.cpp")
    return text


def transform_benchmark_tb(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert benchmark_host/tb_gemm.cpp input pointers and initialization."""
    text = _ensure_include(text, "cstdint")

    text = re.sub(
        r"\bfloat\s*\*\s*(inA\s*=\s*fpga\.get_inA_ptr\s*\(\s*\)\s*;)",
        rf"{spec.a_host_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(inB\s*=\s*fpga\.get_inB_ptr\s*\(\s*\)\s*;)",
        rf"{spec.b_host_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"(inA\[i\]\s*=\s*)\(\s*float\s*\)\s*std::rand\s*\(\s*\)\s*/\s*RAND_MAX\s*;",
        rf"\g<1>static_cast<{spec.a_host_scalar}>({spec.rand_expr_for('A', std_prefix=True)});",
        text,
    )
    text = re.sub(
        r"(inB\[i\]\s*=\s*)\(\s*float\s*\)\s*std::rand\s*\(\s*\)\s*/\s*RAND_MAX\s*;",
        rf"\g<1>static_cast<{spec.b_host_scalar}>({spec.rand_expr_for('B', std_prefix=True)});",
        text,
    )

    _assert_no_stray_floats(text, "benchmark_host/tb_gemm.cpp")
    return text


def _transform_file(path: Path, fn, spec: IntPrecisionSpec, *, required: bool = True) -> bool:
    if not path.is_file():
        if required:
            raise TransformError(f"Expected build file not found: {path}")
        return False
    original = path.read_text(encoding="utf-8")
    transformed = fn(original, spec)
    path.write_text(transformed, encoding="utf-8")
    return True


def transform_build_dir(
    input_dir: Path,
    output_dir: Path,
    *,
    precision: str | None = None,
    bitwidth: int | None = None,
    force: bool = False,
) -> Path:
    """Convert a Prometheus GEMM build directory from float32 to ap_int<W>/ap_int<32>.

    If `input_dir` and `output_dir` resolve to different locations, `input_dir`
    is copied to `output_dir` first so the original float32 build is preserved.
    If they resolve to the same path, files are transformed in place.
    """
    spec = make_precision_spec(precision=precision, bitwidth=bitwidth)
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise TransformError(f"Input build directory does not exist: {input_dir}")

    in_place = input_dir.resolve() == output_dir.resolve()
    if not in_place:
        if output_dir.exists():
            if not force:
                raise TransformError(
                    f"Output directory already exists: {output_dir} (use --force to overwrite)"
                )
            shutil.rmtree(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(input_dir, output_dir)

    # Kernel files (required)
    _transform_file(output_dir / "src" / "output_2.h", transform_output_header, spec, required=True)
    _transform_file(output_dir / "src" / "kernel_nlp.cpp", transform_kernel_source, spec, required=True)

    # Host-side verification testbench & wrapper
    _transform_file(output_dir / "host" / "host_visible.h", transform_host_visible, spec, required=True)
    _transform_file(output_dir / "host" / "tb_gemm.cpp", transform_host_tb, spec, required=True)
    _transform_file(output_dir / "host" / "host_gemm_fpga.h", transform_host_gemm_header, spec, required=False)
    _transform_file(output_dir / "host" / "host_gemm_fpga.cpp", transform_host_gemm_source, spec, required=False)

    # Benchmark host wrapper & runner
    _transform_file(output_dir / "benchmark_host" / "host_visible.h", transform_host_visible, spec, required=False)
    _transform_file(output_dir / "benchmark_host" / "host_gemm_fpga.h", transform_host_gemm_header, spec, required=False)
    _transform_file(output_dir / "benchmark_host" / "host_gemm_fpga.cpp", transform_host_gemm_source, spec, required=False)
    _transform_file(output_dir / "benchmark_host" / "tb_gemm.cpp", transform_benchmark_tb, spec, required=False)

    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Prometheus float32 GEMM build (kernel + host code) to "
            "HLS ap_int<W> for A/B (1 <= W <= 32) and ap_int<32> for C."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Path to the float32 build directory (containing src/, host/, benchmark_host/).",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=None,
        help=(
            "Destination directory for the integer build. "
            "Required unless --in-place is passed."
        ),
    )
    parser.add_argument(
        "-w",
        "--bitwidth",
        type=int,
        default=None,
        help=(
            f"Signed ap_int bitwidth W for A and B ({MIN_BITWIDTH}..{MAX_BITWIDTH}, "
            f"default: {DEFAULT_BITWIDTH}). Output C is always ap_int<{ACCUM_BITWIDTH}>."
        ),
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help=(
            "Target integer precision as 'int<W>' or 'ap_int<W>' "
            f"(e.g. int4, int6, int8, int12, int16; default: {DEFAULT_PRECISION})."
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Transform input_dir in place instead of writing to output_dir.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output_dir if it already exists.",
    )
    args = parser.parse_args(argv)

    if args.in_place and args.output_dir is not None:
        parser.error("Cannot specify both output_dir and --in-place")
    if not args.in_place and args.output_dir is None:
        parser.error("Specify output_dir or pass --in-place")

    target_dir = args.input_dir if args.in_place else args.output_dir
    try:
        spec = make_precision_spec(precision=args.precision, bitwidth=args.bitwidth)
        result = transform_build_dir(
            args.input_dir,
            target_dir,
            bitwidth=spec.ab_bits,
            force=args.force,
        )
    except (TransformError, OSError) as exc:
        print(f"[transform-to-int] ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"[transform-to-int] converted (A/B=ap_int<{spec.ab_bits}>, "
        f"C=ap_int<{spec.c_bits}>, host={spec.a_host_scalar}/{spec.c_host_scalar}) -> {result}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
