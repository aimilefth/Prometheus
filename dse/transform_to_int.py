#!/usr/bin/env python3
"""Transform Prometheus float32 GEMM HLS builds into integer builds.

Version 1 supports converting float32 designs (A, B, C in float) to:
  * int8: A = int8_t, B = int8_t, C = int32_t

Converts both:
  * HLS kernel files: src/output_2.h, src/kernel_nlp.cpp
  * Host-side files: host/* and benchmark_host/*

Can be imported and called from gemm_dse.py or run standalone from the CLI:
  python3 dse/transform_to_int.py <input_build_dir> <output_build_dir>
  python3 dse/transform_to_int.py --in-place <build_dir>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys


class TransformError(RuntimeError):
    """Raised when a build cannot be cleanly transformed to integer types."""


@dataclass(frozen=True)
class IntPrecisionSpec:
    """Target integer data types for GEMM operands A, B and accumulator C."""

    name: str
    a_scalar: str
    b_scalar: str
    c_scalar: str
    a_vec_prefix: str
    b_vec_prefix: str
    c_vec_prefix: str
    a_min: int
    a_max: int
    b_min: int
    b_max: int

    def scalar_for(self, matrix: str) -> str:
        if matrix == "A":
            return self.a_scalar
        if matrix == "B":
            return self.b_scalar
        if matrix == "C":
            return self.c_scalar
        raise TransformError(f"Unknown matrix identifier: {matrix!r}")

    def vec_for(self, matrix: str, width: str | int) -> str:
        if matrix == "A":
            prefix = self.a_vec_prefix
        elif matrix == "B":
            prefix = self.b_vec_prefix
        elif matrix == "C":
            prefix = self.c_vec_prefix
        else:
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")
        return f"{prefix}{width}"

    def rand_expr_for(self, matrix: str, *, std_prefix: bool = False) -> str:
        rand_fn = "std::rand()" if std_prefix else "rand()"
        if matrix == "A":
            lo, hi = self.a_min, self.a_max
        elif matrix == "B":
            lo, hi = self.b_min, self.b_max
        elif matrix == "C":
            lo, hi = self.a_min, self.a_max
        else:
            raise TransformError(f"Unknown matrix identifier: {matrix!r}")
        span = hi - lo + 1
        if lo == 0:
            return f"({rand_fn} % {span})"
        if lo < 0:
            return f"(({rand_fn} % {span}) - {-lo})"
        return f"(({rand_fn} % {span}) + {lo})"


INT8_SPEC = IntPrecisionSpec(
    name="int8",
    a_scalar="int8_t",
    b_scalar="int8_t",
    c_scalar="int32_t",
    a_vec_prefix="int8_",
    b_vec_prefix="int8_",
    c_vec_prefix="int32_",
    a_min=-128,
    a_max=127,
    b_min=-128,
    b_max=127,
)

PRECISION_SPECS: dict[str, IntPrecisionSpec] = {
    INT8_SPEC.name: INT8_SPEC,
}
SUPPORTED_PRECISIONS: tuple[str, ...] = tuple(PRECISION_SPECS.keys())
DEFAULT_PRECISION = INT8_SPEC.name


def get_precision_spec(precision: str) -> IntPrecisionSpec:
    try:
        return PRECISION_SPECS[precision]
    except KeyError as exc:
        valid = ", ".join(SUPPORTED_PRECISIONS)
        raise TransformError(
            f"Unsupported integer precision {precision!r}; expected one of: {valid}"
        ) from exc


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
    groups: list[tuple[str, str]] = []
    for scalar, prefix in (
        (spec.a_scalar, spec.a_vec_prefix),
        (spec.b_scalar, spec.b_vec_prefix),
        (spec.c_scalar, spec.c_vec_prefix),
    ):
        if (scalar, prefix) not in groups:
            groups.append((scalar, prefix))

    blocks: list[str] = []
    for scalar, prefix in groups:
        lines = [
            f"typedef hls::vector<{scalar}, {width}> {prefix}{width};"
            for width in widths
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _replace_kernel_decl_types(text: str, spec: IntPrecisionSpec) -> str:
    """Replace stream, vector-port, and on-chip buffer float types in kernel code."""
    # 1. hls::stream<floatN> [&] fifo_{A|B|C}...
    text = re.sub(
        r"\bhls::stream\s*<\s*float(\d+)\s*>(\s*&?\s*)(fifo_([ABC])\w*)",
        lambda m: (
            f"hls::stream<{spec.vec_for(m.group(4), m.group(1))}>"
            f"{m.group(2)}{m.group(3)}"
        ),
        text,
    )

    # 2. Vector port arguments: floatN v{A|B|C}...
    text = re.sub(
        r"\bfloat(\d+)(\s+(?:\*\s*)?)(v([ABC])\w*)(?=\s*(?:\[|[,;\)]))",
        lambda m: f"{spec.vec_for(m.group(4), m.group(1))}{m.group(2)}{m.group(3)}",
        text,
    )

    # 3. Scalar on-chip buffer declarations and parameters: float {A|B|C}[_k][...]
    text = re.sub(
        r"\bfloat(\s+)(([ABC])(?:_\d+)?\s*\[)",
        lambda m: f"{spec.scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
        text,
    )

    return text


def _replace_tmp_fifo_decls(text: str, spec: IntPrecisionSpec) -> str:
    """Replace local tmp_fifo declarations inside read/write FIFO helper functions."""
    # Case 1: floatN var = fifo_{A|B|C}...read();
    text = re.sub(
        r"\bfloat(\d+)(\s+\w+\s*=\s*fifo_([ABC])\w*\s*\.\s*read\s*\()",
        lambda m: f"{spec.vec_for(m.group(3), m.group(1))}{m.group(2)}",
        text,
    )

    # Case 2: floatN var; followed later by fifo_{A|B|C}...write(var);
    def _replace_uninit_tmp(match: re.Match[str]) -> str:
        width = match.group(1)
        ws = match.group(2)
        var_name = match.group(3)
        tail = text[match.end() :]
        # Restrict lookahead to the enclosing function body.
        func_end = tail.find("\n}\n")
        window = tail[:func_end] if func_end != -1 else tail
        write_match = re.search(
            rf"\bfifo_([ABC])\w*\s*\.\s*write\s*\(\s*{re.escape(var_name)}\s*\)",
            window,
        )
        if write_match:
            matrix = write_match.group(1)
            return f"{spec.vec_for(matrix, width)}{ws}{var_name};"
        return match.group(0)

    text = re.sub(r"\bfloat(\d+)(\s+)(\w+)\s*;", _replace_uninit_tmp, text)
    return text


def transform_output_header(
    text: str,
    spec: IntPrecisionSpec = INT8_SPEC,
) -> str:
    """Convert Prometheus src/output_2.h from float32 to integer types."""
    text = _ensure_include(text, "cstdint")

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
    """Convert Prometheus src/kernel_nlp.cpp from float32 to integer types."""
    text = _replace_kernel_decl_types(text, spec)
    text = _replace_tmp_fifo_decls(text, spec)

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
    """Update host_visible.h comments and add integer dtype aliases."""
    text = re.sub(
        r"//\s*Buffer sizes\s*\(float elements\)",
        f"// Buffer sizes (elements: A={spec.a_scalar}, B={spec.b_scalar}, C={spec.c_scalar})",
        text,
    )
    text = _ensure_include(text, "cstdint")

    if "gemm_a_t" not in text:
        aliases = (
            f"\nusing gemm_a_t = {spec.a_scalar};\n"
            f"using gemm_b_t = {spec.b_scalar};\n"
            f"using gemm_c_t = {spec.c_scalar};\n"
        )
        m = re.search(r"(?m)^\s*#\s*include\s*<cstdint>\s*$", text)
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
        f"{spec.a_scalar}* get_inA_ptr()",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*get_inB_ptr\s*\(\s*\)",
        f"{spec.b_scalar}* get_inB_ptr()",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*get_outC_ptr\s*\(\s*\)",
        f"{spec.c_scalar}* get_outC_ptr()",
        text,
    )

    text = re.sub(
        r"\bfloat\s*\*\s*inA_host_ptr\b",
        f"{spec.a_scalar}* inA_host_ptr",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*inB_host_ptr\b",
        f"{spec.b_scalar}* inB_host_ptr",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*outC_host_ptr\b",
        f"{spec.c_scalar}* outC_host_ptr",
        text,
    )

    text = re.sub(
        r"//\s*Sizes\s*\(in floats\)",
        f"// Sizes (in elements: A={spec.a_scalar}, B={spec.b_scalar}, C={spec.c_scalar})",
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
        rf"\g<1>{spec.a_scalar}\g<2>",
        text,
    )
    text = re.sub(
        r"(B_BYTES\s*=\s*B_ELEMS\s*\*\s*sizeof\s*\()\s*float\s*(\))",
        rf"\g<1>{spec.b_scalar}\g<2>",
        text,
    )
    text = re.sub(
        r"(C_BYTES\s*=\s*C_ELEMS\s*\*\s*sizeof\s*\()\s*float\s*(\))",
        rf"\g<1>{spec.c_scalar}\g<2>",
        text,
    )

    text = re.sub(
        r"(inA_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.a_scalar}*\g<2>",
        text,
    )
    text = re.sub(
        r"(inB_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.b_scalar}*\g<2>",
        text,
    )
    text = re.sub(
        r"(outC_bo\.map<\s*)float\s*\*\s*(>)",
        rf"\g<1>{spec.c_scalar}*\g<2>",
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
        rf"{spec.a_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(FPGA_GEMM::get_inB_ptr\s*\(\s*\))",
        rf"{spec.b_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(FPGA_GEMM::get_outC_ptr\s*\(\s*\))",
        rf"{spec.c_scalar}* \g<1>",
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

    # 1. CPU reference kernel_gemm signature & body.
    text = re.sub(
        r"\bfloat(\s+)(([ABC])\s*\[)",
        lambda m: f"{spec.scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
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
            f"C[i][j] += static_cast<{spec.c_scalar}>(A[i][k]) "
            f"* static_cast<{spec.c_scalar}>(B[k][j]);"
        ),
        text,
    )

    # 2. Data-layout array declarations: A_ori, A_new_0, A_new_before_trans_0, etc.
    text = re.sub(
        r"\bfloat(\s+)(([ABC])_(?:ori|new(?:_before_trans)?_\d+)\s*\[)",
        lambda m: f"{spec.scalar_for(m.group(3))}{m.group(1)}{m.group(2)}",
        text,
    )

    # 3. Temporary scalar variable `float val;` -> `int32_t val;`
    text = re.sub(r"\bfloat(\s+val\s*;)", rf"{spec.c_scalar}\g<1>", text)

    # 4. Random initialization: replace `val = ((float)rand() / RAND_MAX);`
    #    using the matrix being initialized immediately below it.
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

    # Cast `val` when storing into A or B buffers to avoid narrowing warnings.
    text = re.sub(
        r"(\b([AB])_(?:ori(?:\[[^\]]+\]){2}|new(?:_before_trans)?_\d+\[[^\]]+\])\s*=\s*)val\s*;",
        lambda m: f"{m.group(1)}static_cast<{spec.scalar_for(m.group(2))}>(val);",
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
        rf"{spec.a_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"\bfloat\s*\*\s*(inB\s*=\s*fpga\.get_inB_ptr\s*\(\s*\)\s*;)",
        rf"{spec.b_scalar}* \g<1>",
        text,
    )
    text = re.sub(
        r"(inA\[i\]\s*=\s*)\(\s*float\s*\)\s*std::rand\s*\(\s*\)\s*/\s*RAND_MAX\s*;",
        rf"\g<1>static_cast<{spec.a_scalar}>({spec.rand_expr_for('A', std_prefix=True)});",
        text,
    )
    text = re.sub(
        r"(inB\[i\]\s*=\s*)\(\s*float\s*\)\s*std::rand\s*\(\s*\)\s*/\s*RAND_MAX\s*;",
        rf"\g<1>static_cast<{spec.b_scalar}>({spec.rand_expr_for('B', std_prefix=True)});",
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
    precision: str = DEFAULT_PRECISION,
    force: bool = False,
) -> Path:
    """Convert a Prometheus GEMM build directory from float32 to integer.

    If `input_dir` and `output_dir` resolve to different locations, `input_dir`
    is copied to `output_dir` first so the original float32 build is preserved.
    If they resolve to the same path, files are transformed in place.
    """
    spec = get_precision_spec(precision)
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
            "Convert a Prometheus float32 GEMM build (kernel + host code) "
            "to an integer implementation (default: int8 A/B, int32 C)."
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
        "--precision",
        choices=SUPPORTED_PRECISIONS,
        default=DEFAULT_PRECISION,
        help="Target integer precision (default: int8 -> A:int8_t, B:int8_t, C:int32_t).",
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
        result = transform_build_dir(
            args.input_dir,
            target_dir,
            precision=args.precision,
            force=args.force,
        )
    except (TransformError, OSError) as exc:
        print(f"[transform-to-int] ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"[transform-to-int] converted ({args.precision}) -> {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
