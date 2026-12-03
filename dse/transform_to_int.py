#!/usr/bin/env python3
"""Transform Prometheus float32 GEMM HLS builds into arbitrary-bitwidth ap_int builds.

Uses Vitis HLS `<ap_int.h>` signed arbitrary-precision integers with independent
bitwidths for A, B, and C:
  * A on-chip (FIFO, BRAM/URAM buffers, compute): ap_int<a_bits>  (1 <= a_bits <= 32)
  * B on-chip (FIFO, BRAM/URAM buffers, compute): ap_int<b_bits>  (1 <= b_bits <= 32)
  * C on-chip (FIFO, BRAM/URAM buffers, accum):   ap_int<c_bits>  (1 <= c_bits <= 64)
    By default (when c_bits is omitted), C uses the exact minimum needed width:
      c_bits = a_bits + b_bits + 1 + ceil(log2(K))
    where K is read from GEMM_K in host_visible.h (or passed explicitly).
  * Off-chip m_axi bus ports (vA, vB, vC) and host buffers use the smallest
    power-of-2 byte container >= bitwidth:
       1..8  bits -> ap_int<8>  on m_axi, int8_t  on host
       9..16 bits -> ap_int<16> on m_axi, int16_t on host
      17..32 bits -> ap_int<32> on m_axi, int32_t on host
      33..64 bits -> ap_int<64> on m_axi, int64_t on host
    When an operand's bitwidth is smaller than its bus container, load_vA /
    load_vB narrow each lane (wire slicing, II=1) and store_vC widens each lane
    (sign extension, II=1). This keeps all m_axi ports legal powers of 2
    (8..1024 bits) and byte-aligned with XRT host buffers.

Examples:
  python3 dse/transform_to_int.py --a-bits 4 --b-bits 8 <in_dir> <out_dir>
  python3 dse/transform_to_int.py --a-bits 4 --b-bits 8 --c-bits 24 <in_dir> <out_dir>
  python3 dse/transform_to_int.py --precision a4_b8 <in_dir> <out_dir>
  python3 dse/transform_to_int.py --bitwidth 6 <in_dir> <out_dir>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys

try:
    from transform_compute_ii1 import ComputeII1Error, rewrite_compute_pipeline_ii1
except ImportError:
    from dse.transform_compute_ii1 import ComputeII1Error, rewrite_compute_pipeline_ii1


MIN_BITWIDTH = 1
MAX_AB_BITWIDTH = 32
MAX_C_BITWIDTH = 64
DEFAULT_AB_BITWIDTH = 8

_SINGLE_PREC_RE = re.compile(r"^(?:ap_)?int(?:<(\d+)>|(\d+))$")
_AB_PREC_RE = re.compile(r"^a(\d+)_b(\d+)(?:_c(\d+))?$")
_INT_TUPLE_PREC_RE = re.compile(
    r"^(?:ap_)?int(\d+)_(?:ap_)?int(\d+)(?:_(?:ap_)?int(\d+))?$"
)


class TransformError(RuntimeError):
    """Raised when a build cannot be cleanly transformed to integer types."""


def ceil_log2(value: int) -> int:
    if value <= 0:
        raise TransformError(f"GEMM_K must be positive, got {value}")
    return (value - 1).bit_length()


def default_c_bitwidth(a_bits: int, b_bits: int, gemm_k: int) -> int:
    """Compute exact required accumulator width: a_bits + b_bits + 1 + ceil(log2(K))."""
    return a_bits + b_bits + 1 + ceil_log2(gemm_k)


def _bus_bitwidth_for(bits: int) -> int:
    if bits <= 8:
        return 8
    if bits <= 16:
        return 16
    if bits <= 32:
        return 32
    if bits <= 64:
        return 64
    raise TransformError(f"Unsupported bitwidth {bits}; maximum supported is {MAX_C_BITWIDTH}")


def _host_cstdint_for(bus_bits: int) -> str:
    return {8: "int8_t", 16: "int16_t", 32: "int32_t", 64: "int64_t"}[bus_bits]


@dataclass(frozen=True)
class PrecisionRequest:
    """Unresolved integer precision request (c_bits=None means auto from K)."""

    a_bits: int
    b_bits: int
    c_bits: int | None = None

    def __post_init__(self) -> None:
        if not (MIN_BITWIDTH <= self.a_bits <= MAX_AB_BITWIDTH):
            raise TransformError(
                f"Bitwidth for A must be in [{MIN_BITWIDTH}, {MAX_AB_BITWIDTH}], "
                f"got {self.a_bits}"
            )
        if not (MIN_BITWIDTH <= self.b_bits <= MAX_AB_BITWIDTH):
            raise TransformError(
                f"Bitwidth for B must be in [{MIN_BITWIDTH}, {MAX_AB_BITWIDTH}], "
                f"got {self.b_bits}"
            )
        if self.c_bits is not None and not (MIN_BITWIDTH <= self.c_bits <= MAX_C_BITWIDTH):
            raise TransformError(
                f"Bitwidth for C must be in [{MIN_BITWIDTH}, {MAX_C_BITWIDTH}], "
                f"got {self.c_bits}"
            )

    @property
    def label(self) -> str:
        base = f"int{self.a_bits}" if self.a_bits == self.b_bits else f"a{self.a_bits}_b{self.b_bits}"
        if self.c_bits is not None:
            return f"{base}_c{self.c_bits}"
        return base

    def resolve(self, gemm_k: int | None = None) -> IntPrecisionSpec:
        if self.c_bits is not None:
            c_bits = self.c_bits
        else:
            if gemm_k is None:
                raise TransformError(
                    "GEMM_K is required to auto-compute default C bitwidth "
                    "(a_bits + b_bits + 1 + ceil(log2(K)))"
                )
            c_bits = default_c_bitwidth(self.a_bits, self.b_bits, gemm_k)
            if c_bits > MAX_C_BITWIDTH:
                raise TransformError(
                    f"Auto-computed C bitwidth ({self.a_bits} + {self.b_bits} + 1 + "
                    f"ceil(log2({gemm_k})) = {c_bits}) exceeds maximum supported "
                    f"host/bus width ({MAX_C_BITWIDTH}); pass --c-bits <= {MAX_C_BITWIDTH} explicitly"
                )
        return IntPrecisionSpec(a_bits=self.a_bits, b_bits=self.b_bits, c_bits=c_bits)


@dataclass(frozen=True)
class IntPrecisionSpec:
    """Resolved signed ap_int bitwidths for A, B, and C."""

    a_bits: int
    b_bits: int
    c_bits: int

    def __post_init__(self) -> None:
        if not (MIN_BITWIDTH <= self.a_bits <= MAX_AB_BITWIDTH):
            raise TransformError(
                f"Bitwidth for A must be in [{MIN_BITWIDTH}, {MAX_AB_BITWIDTH}], "
                f"got {self.a_bits}"
            )
        if not (MIN_BITWIDTH <= self.b_bits <= MAX_AB_BITWIDTH):
            raise TransformError(
                f"Bitwidth for B must be in [{MIN_BITWIDTH}, {MAX_AB_BITWIDTH}], "
                f"got {self.b_bits}"
            )
        if not (MIN_BITWIDTH <= self.c_bits <= MAX_C_BITWIDTH):
            raise TransformError(
                f"Bitwidth for C must be in [{MIN_BITWIDTH}, {MAX_C_BITWIDTH}], "
                f"got {self.c_bits}"
            )

    @property
    def name(self) -> str:
        return f"a{self.a_bits}_b{self.b_bits}_c{self.c_bits}"

    @property
    def a_bus_bits(self) -> int:
        return _bus_bitwidth_for(self.a_bits)

    @property
    def b_bus_bits(self) -> int:
        return _bus_bitwidth_for(self.b_bits)

    @property
    def c_bus_bits(self) -> int:
        return _bus_bitwidth_for(self.c_bits)

    def bits_for(self, matrix: str) -> int:
        if matrix == "A":
            return self.a_bits
        if matrix == "B":
            return self.b_bits
        if matrix == "C":
            return self.c_bits
        raise TransformError(f"Unknown matrix identifier: {matrix!r}")

    def bus_bits_for(self, matrix: str) -> int:
        return _bus_bitwidth_for(self.bits_for(matrix))

    def needs_bus_narrowing(self, matrix: str) -> bool:
        return self.bits_for(matrix) != self.bus_bits_for(matrix)

    @property
    def needs_c_widening(self) -> bool:
        return self.c_bits != self.c_bus_bits

    # Kernel (HLS) scalar types using ap_int<W>
    @property
    def a_kernel_scalar(self) -> str:
        return f"ap_int<{self.a_bits}>"

    @property
    def b_kernel_scalar(self) -> str:
        return f"ap_int<{self.b_bits}>"

    @property
    def c_kernel_scalar(self) -> str:
        return f"ap_int<{self.c_bits}>"

    # Host (standard C++ <cstdint>) storage types matching m_axi bus container width
    @property
    def a_host_scalar(self) -> str:
        return _host_cstdint_for(self.a_bus_bits)

    @property
    def b_host_scalar(self) -> str:
        return _host_cstdint_for(self.b_bus_bits)

    @property
    def c_host_scalar(self) -> str:
        return _host_cstdint_for(self.c_bus_bits)

    def kernel_scalar_for(self, matrix: str) -> str:
        return f"ap_int<{self.bits_for(matrix)}>"

    def host_scalar_for(self, matrix: str) -> str:
        return _host_cstdint_for(self.bus_bits_for(matrix))

    def stream_vec_for(self, matrix: str, width: str | int) -> str:
        """Vector typedef name for on-chip HLS streams / tmp_fifo."""
        return f"ap_int{self.bits_for(matrix)}_{width}"

    def bus_vec_for(self, matrix: str, width: str | int) -> str:
        """Vector typedef name for off-chip m_axi array ports (vA, vB, vC)."""
        return f"ap_int{self.bus_bits_for(matrix)}_{width}"

    def rand_expr_for(self, matrix: str, *, std_prefix: bool = False) -> str:
        """C++ expression yielding a random signed integer in [-2^(W-1), 2^(W-1)-1]."""
        rand_fn = "std::rand()" if std_prefix else "rand()"
        if matrix in ("A", "B"):
            bits = self.bits_for(matrix)
        elif matrix == "C":
            bits = min(8, self.c_bits)
        else:
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")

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


def parse_precision_string(precision: str) -> PrecisionRequest:
    """Parse precision strings into a PrecisionRequest.

    Supported formats:
      * Single A=B width (C auto):    'int8', 'int4', 'ap_int6', 'ap_int<12>'
      * Separate A/B (optional C):    'a4_b8', 'a4_b8_c20'
      * Int-tuple A/B (optional C):   'int4_int8', 'int4_int8_int20'
    """
    raw = precision.strip()
    m = _SINGLE_PREC_RE.match(raw)
    if m:
        w = int(m.group(1) or m.group(2))
        return PrecisionRequest(a_bits=w, b_bits=w, c_bits=None)

    m = _AB_PREC_RE.match(raw)
    if m:
        a_w = int(m.group(1))
        b_w = int(m.group(2))
        c_w = int(m.group(3)) if m.group(3) is not None else None
        return PrecisionRequest(a_bits=a_w, b_bits=b_w, c_bits=c_w)

    m = _INT_TUPLE_PREC_RE.match(raw)
    if m:
        a_w = int(m.group(1))
        b_w = int(m.group(2))
        c_w = int(m.group(3)) if m.group(3) is not None else None
        return PrecisionRequest(a_bits=a_w, b_bits=b_w, c_bits=c_w)

    raise TransformError(
        f"Unsupported integer precision {precision!r}; expected 'int<W>', 'ap_int<W>', "
        f"'a<Wa>_b<Wb>[_c<Wc>]', or 'int<Wa>_int<Wb>[_int<Wc>]'"
    )


def make_precision_request(
    *,
    precision: str | None = None,
    bitwidth: int | None = None,
    a_bits: int | None = None,
    b_bits: int | None = None,
    c_bits: int | None = None,
) -> PrecisionRequest:
    """Build a PrecisionRequest from CLI/API precision and bitwidth options."""
    base_a: int | None = None
    base_b: int | None = None
    base_c: int | None = None

    if precision is not None:
        parsed = parse_precision_string(precision)
        base_a, base_b, base_c = parsed.a_bits, parsed.b_bits, parsed.c_bits

    if bitwidth is not None:
        if base_a is not None and (base_a != bitwidth or base_b != bitwidth):
            raise TransformError(
                f"Conflicting precision ({precision!r}) and --bitwidth ({bitwidth})"
            )
        base_a = bitwidth
        base_b = bitwidth

    if a_bits is not None:
        if base_a is not None and base_a != a_bits:
            raise TransformError(f"Conflicting A bitwidth ({base_a} vs {a_bits})")
        base_a = a_bits

    if b_bits is not None:
        if base_b is not None and base_b != b_bits:
            raise TransformError(f"Conflicting B bitwidth ({base_b} vs {b_bits})")
        base_b = b_bits

    if c_bits is not None:
        if base_c is not None and base_c != c_bits:
            raise TransformError(f"Conflicting C bitwidth ({base_c} vs {c_bits})")
        base_c = c_bits

    if base_a is None and base_b is None:
        base_a = DEFAULT_AB_BITWIDTH
        base_b = DEFAULT_AB_BITWIDTH
    elif base_a is None or base_b is None:
        raise TransformError(
            "Specify both --a-bits and --b-bits (or use --bitwidth/-w to set both)"
        )

    return PrecisionRequest(a_bits=base_a, b_bits=base_b, c_bits=base_c)


def extract_gemm_k(build_dir: Path) -> int:
    """Read `#define GEMM_K <int>` from host_visible.h inside a build directory."""
    candidates = [
        build_dir / "host" / "host_visible.h",
        build_dir / "benchmark_host" / "host_visible.h",
    ]
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            m = re.search(r"(?m)^\s*#\s*define\s+GEMM_K\s+(\d+)\b", text)
            if m:
                return int(m.group(1))
    raise TransformError(
        f"Could not find `#define GEMM_K <N>` in {build_dir}/host/host_visible.h "
        f"(needed to auto-compute default C bitwidth)"
    )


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
    for bits in (
        spec.a_bits,
        spec.a_bus_bits,
        spec.b_bits,
        spec.b_bus_bits,
        spec.c_bits,
        spec.c_bus_bits,
    ):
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
        bus_bits = _bus_bitwidth_for(bits)
        valid_widths = [w for w in widths if bus_bits * w <= 1024]
        lines = [
            f"typedef hls::vector<ap_int<{bits}>, {width}> ap_int{bits}_{width};"
            for width in valid_widths
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _replace_kernel_decl_types(text: str, spec: IntPrecisionSpec) -> str:
    """Replace stream, vector-port, and on-chip buffer float types in kernel code."""
    # 1. hls::stream<floatN> [&] fifo_{A|B|C}... -> exact ap_int<W> vector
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
    """Narrow off-chip bus vectors to ap_int<a_bits/b_bits> in load_vA/load_vB when needed."""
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
        matrix = match.group(2)
        if not spec.needs_bus_narrowing(matrix):
            return match.group(0)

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


def _insert_store_widening(text: str, spec: IntPrecisionSpec) -> str:
    """Sign-extend on-chip C vectors to byte-aligned bus vectors in store_vC when needed."""
    if not spec.needs_c_widening:
        return text

    func_pattern = re.compile(
        r"(void\s+store_vC\w*\s*\(\s*"
        r"hls::stream<(\w+)>\s*&\s*(fifo_C\w*)\s*,\s*"
        r"(\w+)\s+(vC\w*)\s*\[\s*\d+\s*\]\s*\)\s*\{)"
        r"(.*?)"
        r"(\n\})",
        re.DOTALL,
    )

    def _rewrite_store(match: re.Match[str]) -> str:
        header = match.group(1)
        stream_vec = match.group(2)
        fifo_name = match.group(3)
        bus_vec = match.group(4)
        port_name = match.group(5)
        body = match.group(6)
        closing = match.group(7)

        lane_match = re.search(r"_(\d+)$", stream_vec)
        if not lane_match:
            raise TransformError(
                f"Could not determine vector lane count from stream type {stream_vec!r}"
            )
        lanes = int(lane_match.group(1))

        read_pattern = re.compile(
            rf"(?m)^(?P<indent>[ \t]*){re.escape(port_name)}\[(?P<idx>[^\]]+)\]\s*=\s*{re.escape(fifo_name)}\.read\(\s*\)\s*;"
        )

        def _widen_read(rm: re.Match[str]) -> str:
            indent = rm.group("indent")
            idx = rm.group("idx")
            return (
                f"{indent}{stream_vec} narrow = {fifo_name}.read();\n"
                f"{indent}{bus_vec} wide;\n"
                f"{indent}for (int lane = 0; lane < {lanes}; lane++) {{\n"
                f"#pragma HLS unroll\n"
                f"{indent}  wide[lane] = narrow[lane];\n"
                f"{indent}}}\n"
                f"{indent}{port_name}[{idx}] = wide;"
            )

        new_body, count = read_pattern.subn(_widen_read, body, count=1)
        if count != 1:
            raise TransformError(
                f"Could not locate `{port_name}[...] = {fifo_name}.read();` in store function"
            )
        return header + new_body + closing

    return func_pattern.sub(_rewrite_store, text)


def transform_output_header(
    text: str,
    spec: IntPrecisionSpec,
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
    spec: IntPrecisionSpec,
    *,
    compute_ii1: bool = False,
) -> str:
    """Convert Prometheus src/kernel_nlp.cpp from float32 to ap_int types."""
    text = _replace_kernel_decl_types(text, spec)
    text = _replace_tmp_fifo_decls(text, spec)
    text = _insert_load_narrowing(text, spec)
    text = _insert_store_widening(text, spec)

    # Zero initialization in task0_intra: C[i1][j1] = 0.0; -> C[i1][j1] = 0;
    text = re.sub(
        r"(\bC(?:\[[^\]]+\])+\s*=\s*)0\.0+f?\b",
        r"\g<1>0",
        text,
    )

    if compute_ii1:
        text, _ = rewrite_compute_pipeline_ii1(text)

    _assert_no_stray_floats(text, "src/kernel_nlp.cpp")
    return text


def transform_host_visible(
    text: str,
    spec: IntPrecisionSpec,
) -> str:
    """Update host_visible.h comments, bitwidth macros, and host dtype aliases."""
    text = re.sub(
        r"//\s*Buffer sizes\s*\(float elements\)",
        (
            f"// Buffer sizes (elements: A=ap_int<{spec.a_bits}> [{spec.a_host_scalar}], "
            f"B=ap_int<{spec.b_bits}> [{spec.b_host_scalar}], "
            f"C=ap_int<{spec.c_bits}> [{spec.c_host_scalar}])"
        ),
        text,
    )
    text = _ensure_include(text, "cstdint")

    if "gemm_a_t" not in text:
        aliases = (
            f"\n#define GEMM_A_BITWIDTH {spec.a_bits}\n"
            f"#define GEMM_B_BITWIDTH {spec.b_bits}\n"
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
    spec: IntPrecisionSpec,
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
            f"// Sizes (in elements: A=ap_int<{spec.a_bits}> [{spec.a_host_scalar}], "
            f"B=ap_int<{spec.b_bits}> [{spec.b_host_scalar}], "
            f"C=ap_int<{spec.c_bits}> [{spec.c_host_scalar}])"
        ),
        text,
    )

    _assert_no_stray_floats(text, "host_gemm_fpga.h")
    return text


def transform_host_gemm_source(
    text: str,
    spec: IntPrecisionSpec,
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


def _build_cpu_mac_stmt(spec: IntPrecisionSpec, indent: str) -> str:
    """Emit UB-free bit-accurate signed ap_int<c_bits> MAC matching FPGA hardware."""
    lines = [
        f"{indent}uint64_t acc = static_cast<uint64_t>(static_cast<int64_t>(C[i][j])) +",
        f"{indent}               static_cast<uint64_t>(static_cast<int64_t>(A[i][k])) *",
        f"{indent}                   static_cast<uint64_t>(static_cast<int64_t>(B[k][j]));",
    ]
    if spec.c_bits < 64:
        mask = (1 << spec.c_bits) - 1
        sign_bit = 1 << (spec.c_bits - 1)
        lines.append(f"{indent}acc &= 0x{mask:x}ULL;")
        lines.append(f"{indent}if (acc & 0x{sign_bit:x}ULL) acc |= ~0x{mask:x}ULL;")
    lines.append(
        f"{indent}C[i][j] = static_cast<{spec.c_host_scalar}>(static_cast<int64_t>(acc));"
    )
    return "\n".join(lines)


def transform_host_tb(
    text: str,
    spec: IntPrecisionSpec,
) -> str:
    """Convert host/tb_gemm.cpp (CPU reference, data layout, and verification)."""
    text = _ensure_include(text, "cstdint")

    # 1. CPU reference kernel_gemm signature & body (bit-accurate ap_int<c_bits> math).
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
        r"(?m)^(?P<indent>[ \t]*)C\[i\]\[j\]\s*\+=\s*A\[i\]\[k\]\s*\*\s*B\[k\]\[j\]\s*;",
        lambda m: _build_cpu_mac_stmt(spec, m.group("indent")),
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

    # 4. Random initialization within each operand's exact signed ap_int range.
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
    spec: IntPrecisionSpec,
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
    a_bits: int | None = None,
    b_bits: int | None = None,
    c_bits: int | None = None,
    gemm_k: int | None = None,
    spec: IntPrecisionSpec | None = None,
    compute_ii1: bool = False,
    force: bool = False,
) -> tuple[Path, IntPrecisionSpec]:
    """Convert a Prometheus GEMM build directory from float32 to ap_int.

    If `spec` is omitted, builds a PrecisionRequest from (`precision`,
    `bitwidth`, `a_bits`, `b_bits`, `c_bits`). When `c_bits` is not specified,
    computes `a_bits + b_bits + 1 + ceil(log2(K))` using `gemm_k` or `GEMM_K`
    from `host/host_visible.h`.

    Returns `(output_dir, resolved_spec)`.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise TransformError(f"Input build directory does not exist: {input_dir}")

    if spec is None:
        req = make_precision_request(
            precision=precision,
            bitwidth=bitwidth,
            a_bits=a_bits,
            b_bits=b_bits,
            c_bits=c_bits,
        )
        resolved_k = gemm_k if gemm_k is not None else (
            extract_gemm_k(input_dir) if req.c_bits is None else None
        )
        spec = req.resolve(gemm_k=resolved_k)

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
    _transform_file(
        output_dir / "src" / "kernel_nlp.cpp",
        lambda src, s: transform_kernel_source(src, s, compute_ii1=compute_ii1),
        spec,
        required=True,
    )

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

    return output_dir, spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Prometheus float32 GEMM build (kernel + host code) to "
            "HLS ap_int<a_bits>, ap_int<b_bits>, and ap_int<c_bits>. "
            "By default, c_bits = a_bits + b_bits + 1 + ceil(log2(K))."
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
            f"Shorthand setting both A and B to signed ap_int<W> "
            f"({MIN_BITWIDTH}..{MAX_AB_BITWIDTH}, default: {DEFAULT_AB_BITWIDTH})."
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
            "Defaults to a_bits + b_bits + 1 + ceil(log2(GEMM_K))."
        ),
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help=(
            "Target integer precision as 'int<W>', 'ap_int<W>', 'a<Wa>_b<Wb>[_c<Wc>]', "
            "or 'int<Wa>_int<Wb>[_int<Wc>]'."
        ),
    )
    parser.add_argument(
        "--ii1",
        "--compute-ii1",
        dest="compute_ii1",
        action="store_true",
        help=(
            "Rewrite compute '#pragma HLS pipeline II = 2' pragmas to 'II = 1' "
            "inside compute functions in src/kernel_nlp.cpp."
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
        result, spec = transform_build_dir(
            args.input_dir,
            target_dir,
            precision=args.precision,
            bitwidth=args.bitwidth,
            a_bits=args.a_bits,
            b_bits=args.b_bits,
            c_bits=args.c_bits,
            compute_ii1=args.compute_ii1,
            force=args.force,
        )
    except (TransformError, ComputeII1Error, OSError) as exc:
        print(f"[transform-to-int] ERROR: {exc}", file=sys.stderr)
        return 1

    ii_note = ", compute_ii=1" if args.compute_ii1 else ""
    print(
        f"[transform-to-int] converted ("
        f"A=ap_int<{spec.a_bits}>/{spec.a_host_scalar}, "
        f"B=ap_int<{spec.b_bits}>/{spec.b_host_scalar}, "
        f"C=ap_int<{spec.c_bits}>/{spec.c_host_scalar}{ii_note}) -> {result}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
