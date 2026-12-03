#!/usr/bin/env python3
"""Rewrite compute-loop `#pragma HLS pipeline II = 2` pragmas to `II = 1`.

Applies ONLY inside Prometheus compute functions (`void task<N>(_intra)?(...)`),
leaving data-movement functions (`load_v*`, `store_v*`, `read_*`, `write_*`)
and dataflow wrapper functions (`FT*_level*`, `kernel_nlp`) untouched.

Can be imported by `transform_to_int.py` and `gemm_dse.py`, or run standalone
on either a Prometheus build directory (containing `src/kernel_nlp.cpp` or
`src/output.cpp`) or an individual kernel `.cpp` file.

Examples:
  python3 dse/transform_compute_ii1.py <in_build_dir> <out_build_dir> --force
  python3 dse/transform_compute_ii1.py <build_dir> --in-place
  python3 dse/transform_compute_ii1.py path/to/kernel_nlp.cpp --in-place
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys


class ComputeII1Error(RuntimeError):
    """Raised when a kernel or build cannot be transformed to compute II=1."""


# Matches Prometheus compute function definitions such as:
#   void task0_intra(...) {
#   void task1_intra(...) {
#   void task1(...) {
_COMPUTE_FUNC_RE = re.compile(
    r"(?m)^[ \t]*(?:static\s+)?void\s+(task\d+(?:_intra)?)\s*\([^;{)]*\)\s*\{"
)

_PIPELINE_II2_RE = re.compile(
    r"(?m)^([ \t]*#\s*pragma\s+HLS\s+pipeline\s+II\s*=\s*)2\b"
)


def _is_char_literal_start(text: str, quote_idx: int) -> bool:
    """Return True if `'` at `quote_idx` starts a C++ char literal (not a digit separator)."""
    if quote_idx == 0:
        return True
    prev = text[quote_idx - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    for prefix in ("u8", "u", "U", "L"):
        start = quote_idx - len(prefix)
        if start >= 0 and text[start:quote_idx] == prefix:
            if start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_"):
                return True
    return False


def _match_raw_string_prefix(text: str, r_idx: int) -> int | None:
    """If `R"` at `r_idx` starts a C++11 raw string literal, return the prefix start index."""
    if r_idx + 1 >= len(text) or text[r_idx] != "R" or text[r_idx + 1] != '"':
        return None
    if r_idx == 0 or not (text[r_idx - 1].isalnum() or text[r_idx - 1] == "_"):
        return r_idx
    for prefix in ("u8", "u", "U", "L"):
        start = r_idx - len(prefix)
        if start >= 0 and text[start:r_idx] == prefix:
            if start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_"):
                return start
    return None


def _mask_comments_and_strings(text: str) -> str:
    """Return a same-length copy of `text` with comments and literals blanked out.

    Newlines are preserved so line-anchored regexes and character offsets match
    `text` 1-to-1. String/char/raw-string literals keep a leading `_` placeholder
    (so code following a string on the same line does not appear line-initial),
    while comments become spaces (matching C/C++ preprocessing semantics).
    """
    n = len(text)
    out = list(text)
    i = 0
    while i < n:
        ch = text[i]
        # Line comment // ... (honoring backslash-newline line splicing)
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if text[i] == "\n":
                    i += 1
                    break
                if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out[i] = " "
                    i += 2
                    continue
                if text[i] == "\\" and i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 3
                    continue
                out[i] = " "
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                raise ComputeII1Error("Unterminated block comment while parsing source")
            for k in range(i, end + 2):
                if out[k] != "\n":
                    out[k] = " "
            i = end + 2
            continue
        # C++11 raw string literal [u8|u|U|L]R"delim(...)delim"
        raw_start = _match_raw_string_prefix(text, i)
        if raw_start is not None:
            paren_idx = text.find("(", i + 2)
            if paren_idx != -1:
                delim = text[i + 2 : paren_idx]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\v\f()\\"):
                    closing_seq = f"){delim}\""
                    close_idx = text.find(closing_seq, paren_idx + 1)
                    if close_idx == -1:
                        raise ComputeII1Error("Unterminated raw string literal while parsing source")
                    end_idx = close_idx + len(closing_seq)
                    for k in range(raw_start, end_idx):
                        if out[k] != "\n":
                            out[k] = " "
                    out[raw_start] = "_"
                    i = end_idx
                    continue
        # Normal string literal or character literal
        if ch == '"' or (ch == "'" and _is_char_literal_start(text, i)):
            quote = ch
            out[i] = "_"
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if out[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if text[i] == quote:
                    out[i] = " "
                    i += 1
                    break
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1

    return "".join(out)


def _find_matching_brace_in_masked(masked: str, open_brace_idx: int) -> int:
    """Return the index of the `}` matching `{` at `open_brace_idx` in masked text."""
    n = len(masked)
    if open_brace_idx < 0 or open_brace_idx >= n or masked[open_brace_idx] != "{":
        raise ComputeII1Error(f"Expected '{{' at index {open_brace_idx}")

    depth = 0
    for i in range(open_brace_idx, n):
        ch = masked[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i

    raise ComputeII1Error(f"Unclosed '{{' starting at index {open_brace_idx}")


def _find_matching_brace(text: str, open_brace_idx: int) -> int:
    """Return the index of the `}` matching `{` at `open_brace_idx`.

    Skips C/C++ line comments, block comments, string literals (including C++11
    raw strings), and char literals so braces inside them do not affect nesting
    depth.
    """
    return _find_matching_brace_in_masked(_mask_comments_and_strings(text), open_brace_idx)


def rewrite_compute_pipeline_ii1(text: str) -> tuple[str, int]:
    """Rewrite `#pragma HLS pipeline II = 2` -> `II = 1` inside compute functions only.

    Returns `(updated_source, num_replacements)`.
    """
    masked = _mask_comments_and_strings(text)
    pieces: list[str] = []
    cursor = 0
    total_replacements = 0

    for match in _COMPUTE_FUNC_RE.finditer(masked):
        open_brace_idx = match.end() - 1
        if open_brace_idx < cursor:
            continue
        close_brace_idx = _find_matching_brace_in_masked(masked, open_brace_idx)

        body_offset = open_brace_idx + 1
        masked_body = masked[body_offset:close_brace_idx]
        for pragma_match in _PIPELINE_II2_RE.finditer(masked_body):
            digit_start = body_offset + pragma_match.end(1)
            digit_end = body_offset + pragma_match.end()
            pieces.append(text[cursor:digit_start])
            pieces.append("1")
            cursor = digit_end
            total_replacements += 1

        if cursor < close_brace_idx:
            pieces.append(text[cursor:close_brace_idx])
            cursor = close_brace_idx

    pieces.append(text[cursor:])
    return "".join(pieces), total_replacements


def transform_kernel_file_ii1(kernel_path: Path) -> int:
    """Rewrite compute `II = 2` pragmas to `II = 1` in a kernel `.cpp` file in place."""
    kernel_path = Path(kernel_path)
    if not kernel_path.is_file():
        raise ComputeII1Error(f"Kernel source file not found: {kernel_path}")
    original = kernel_path.read_text(encoding="utf-8")
    updated, count = rewrite_compute_pipeline_ii1(original)
    kernel_path.write_text(updated, encoding="utf-8")
    return count


def _resolve_kernel_in_dir(build_dir: Path) -> Path:
    candidates = (
        build_dir / "src" / "kernel_nlp.cpp",
        build_dir / "src" / "output.cpp",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise ComputeII1Error(
        f"No kernel source found under {build_dir} "
        "(expected src/kernel_nlp.cpp or src/output.cpp)"
    )


def transform_build_dir_ii1(
    input_dir: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> tuple[Path, int]:
    """Copy (unless in-place) a build directory and apply compute II=1 to its kernel."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise ComputeII1Error(f"Input build directory does not exist: {input_dir}")

    in_place = input_dir.resolve() == output_dir.resolve()
    if not in_place:
        if output_dir.exists():
            if not force:
                raise ComputeII1Error(
                    f"Output directory already exists: {output_dir} (use --force to overwrite)"
                )
            shutil.rmtree(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(input_dir, output_dir)

    kernel_path = _resolve_kernel_in_dir(output_dir)
    count = transform_kernel_file_ii1(kernel_path)
    return output_dir, count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite compute '#pragma HLS pipeline II = 2' pragmas to 'II = 1' "
            "inside Prometheus compute functions (task*_intra / task*)."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a build directory (containing src/kernel_nlp.cpp) or a kernel .cpp file.",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        nargs="?",
        default=None,
        help="Destination directory or file. Required unless --in-place is passed.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Modify input_path in place instead of writing to output_path.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output_path if it already exists.",
    )
    args = parser.parse_args(argv)

    if args.in_place and args.output_path is not None:
        parser.error("Cannot specify both output_path and --in-place")
    if not args.in_place and args.output_path is None:
        parser.error("Specify output_path or pass --in-place")

    target = args.input_path if args.in_place else args.output_path
    try:
        if args.input_path.is_file():
            if not args.in_place:
                if target.exists() and not args.force:
                    raise ComputeII1Error(
                        f"Output file already exists: {target} (use --force to overwrite)"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.input_path, target)
            count = transform_kernel_file_ii1(target)
        elif args.input_path.is_dir():
            target, count = transform_build_dir_ii1(
                args.input_path,
                target,
                force=args.force,
            )
        else:
            raise ComputeII1Error(f"Input path does not exist: {args.input_path}")
    except (ComputeII1Error, OSError) as exc:
        print(f"[transform-compute-ii1] ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"[transform-compute-ii1] rewrote {count} compute pipeline pragma(s) "
        f"(II=2 -> II=1) -> {target}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
