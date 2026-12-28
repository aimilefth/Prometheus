#!/usr/bin/env python3
"""Choose link clocks and maintain the retiming history for the UltraScale Makefile."""

import argparse
import csv
import re
import shutil
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


RUNS = Path("runs.csv")
COLUMNS = ("strategy", "frequency_mhz", "status", "wns_ns", "exit_code", "reports_dir", "failure_stage")
STRATEGIES = ("timing", "congestion")
UNFINISHED = ("", "pending", "running", "interrupted")
TIMING_REPORT = Path("link/post_impl/timing_setup_summary.rpt")
CONFIG_SECTION = re.compile(rb"(?:\xef\xbb\xbf)?[ \t]*\[([^\]\r\n]+)\]")
HZ_PER_MHZ = 1_000_000
NS_PER_SECOND = 1_000_000_000
STEP_HZ = 10 * HZ_PER_MHZ


def write_runs(rows):
    with TemporaryDirectory(prefix=".retiming-", dir=RUNS.parent) as directory:
        pending = Path(directory) / RUNS.name
        with pending.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(RUNS)


def row_frequency_hz(row):
    try:
        hz = Decimal(row["frequency_mhz"]) * HZ_PER_MHZ
        if hz.is_finite() and hz > 0 and hz == hz.to_integral_value():
            return int(hz)
    except InvalidOperation:
        pass
    raise ValueError(f"{RUNS}: invalid frequency_mhz {row['frequency_mhz']!r}")


def format_frequency_mhz(frequency_hz):
    return format((Decimal(frequency_hz) / HZ_PER_MHZ).normalize(), "f")


def read_runs():
    try:
        file = RUNS.open(newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    with file:
        reader = csv.DictReader(file)
        if reader.fieldnames and not {"strategy", "frequency_mhz"} <= set(reader.fieldnames):
            raise ValueError(f"{RUNS}: expected strategy and frequency_mhz columns")
        rows = []
        for stored in reader:
            row = {column: (stored.get(column) or "").strip() for column in COLUMNS}
            if row["strategy"] not in STRATEGIES or row["status"] not in (*UNFINISHED, "failed", "succeeded"):
                raise ValueError(f"{RUNS}: invalid strategy or status on line {reader.line_num}")
            row_frequency_hz(row)
            rows.append(row)
        return rows


def config_clock(config, pin, frequency_hz=None):
    source = config.resolve(strict=True)
    lines = source.read_bytes().splitlines(keepends=True)
    setting = re.compile(
        rb"[ \t]*(?i:freqhz)[ \t]*=[ \t]*(\d+)[ \t]*:[ \t]*"
        + re.escape(pin.encode()) + rb"(?=[ \t]*(?:[#;]|\r?$))"
    )
    section = b""
    matches = []
    for index, line in enumerate(lines):
        heading = CONFIG_SECTION.match(line)
        if heading:
            section = heading[1].strip().lower()
        if section == b"clock":
            match = setting.match(line)
            if match:
                matches.append((index, match))
    if len(matches) != 1 or int(matches[0][1][1]) <= 0:
        raise ValueError(f"{config}: expected one positive freqHz setting for {pin} under [clock]")

    index, match = matches[0]
    configured_hz = int(match[1])
    if frequency_hz is None or frequency_hz == configured_hz:
        return configured_hz

    start, end = match.span(1)
    lines[index] = lines[index][:start] + str(frequency_hz).encode("ascii") + lines[index][end:]
    file = NamedTemporaryFile("wb", dir=source.parent, prefix=f".{source.name}.", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.writelines(lines)
        shutil.copymode(source, temporary)
        temporary.replace(source)
    finally:
        temporary.unlink(missing_ok=True)
    return frequency_hz


def parse_wns(value):
    try:
        wns = Decimal(value)
    except InvalidOperation:
        return None
    return wns if wns.is_finite() else None


def read_wns(report):
    try:
        text = report.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    # Use the summary's WNS column, as in the project's report parser.
    heading = re.search(r"(?m)^[ \t]*(?:\|[ \t]*)?Design Timing Summary[ \t]*$", text)
    if not heading:
        return None
    summary = re.split(r"(?m)^[ \t]*\|[ \t]*[A-Za-z]", text[heading.end():], maxsplit=1)[0]
    row = re.search(r"(?m)^[ \t]*WNS\(ns\)[^\n]*\n[ \t]*-+[^\n]*\n[ \t]*(\S+)", summary)
    return parse_wns(row[1]) if row else None


def archive_directory(directory, strategy, frequency_mhz):
    if not directory.is_dir():
        return None
    name = f"{directory.name}_{strategy}_{frequency_mhz}"
    archive = directory.with_name(name)
    suffix = 1
    while archive.exists():
        suffix += 1
        archive = directory.with_name(f"{name}_{suffix}")
    return directory.rename(archive)


def record_attempt(status, reports, link_output, latest=False):
    rows = read_runs()
    attempts = reversed(rows) if latest else rows
    row = next((item for item in attempts if item["status"] == "running"), None)
    if row is None:
        raise ValueError(f"{RUNS}: no running attempt to record")

    strategy, frequency_mhz = row["strategy"], row["frequency_mhz"]
    wns = read_wns(reports / TIMING_REPORT) if status else None
    row.update(status="failed" if status else "succeeded", wns_ns=wns, exit_code=status)
    if status and link_output.is_file():
        row["failure_stage"] = "after_link"
    logs = reports.with_name("logs")
    archive = archive_directory(reports, strategy, frequency_mhz) if status else None
    logs_archive = archive_directory(logs, strategy, frequency_mhz) if status else None
    if archive is not None:
        row["reports_dir"] = str(archive)
    elif reports.is_dir():
        row["reports_dir"] = str(reports)
    write_runs(rows)

    # Keep HLS reports and logs available when the next link reuses the compiled kernel.
    for saved, directory in ((archive, reports), (logs_archive, logs)):
        if saved is not None:
            shutil.copytree(saved, directory, symlinks=True, ignore=shutil.ignore_patterns("link"))

    result = row["status"]
    if status:
        slack = f"{wns} ns" if wns is not None else "unavailable"
        result += f" (WNS {slack})"
        if row["failure_stage"] == "after_link":
            result += " after a successful link"
    print(f"INFO: {strategy} at {frequency_mhz} MHz {result}")


def next_attempt(rows):
    lowest = {}
    for row in rows:
        if row["status"] == "failed":
            frequency_hz = row_frequency_hz(row)
            previous = lowest.get(row["strategy"])
            if previous is None or frequency_hz <= previous[0]:
                lowest[row["strategy"]] = (frequency_hz, row)

    candidates = []
    for strategy, (frequency_hz, row) in lowest.items():
        wns = parse_wns(row["wns_ns"])
        if wns is None or wns >= 0 or row["failure_stage"] == "after_link":
            continue
        period_ns = Fraction(NS_PER_SECOND, frequency_hz) - Fraction(wns)
        estimate_hz = NS_PER_SECOND / period_ns
        rounded_hz = (estimate_hz // STEP_HZ) * STEP_HZ
        if rounded_hz:
            print(f"INFO: {strategy} suggests {rounded_hz // HZ_PER_MHZ} MHz from "
                  f"{row['frequency_mhz']} MHz and WNS {row['wns_ns']} ns", file=sys.stderr)
            candidates.append((strategy, rounded_hz, estimate_hz))
    return max(candidates, key=lambda candidate: candidate[2], default=None)


def prepare_fixed_attempt(strategy, config, pin):
    rows = read_runs()
    frequency_hz = config_clock(config, pin)
    frequency_mhz = format_frequency_mhz(frequency_hz)
    rows.append({"strategy": strategy, "frequency_mhz": frequency_mhz, "status": "running"})
    write_runs(rows)
    print(f"INFO: Building {strategy} at {frequency_mhz} MHz using {config} "
          f"({pin} = {frequency_hz} Hz)")


def prepare_attempt(configs, pin):
    rows = read_runs()
    row = next((item for item in rows if item["status"] in UNFINISHED), None)
    if row is not None:
        strategy, frequency_mhz = row["strategy"], row["frequency_mhz"]
        frequency_hz = row_frequency_hz(row)
        print(f"INFO: Resuming {strategy} at {frequency_mhz} MHz from {RUNS}.", file=sys.stderr)
    else:
        if rows and rows[-1]["status"] == "succeeded":
            print(f"INFO: {RUNS} already records a successful build.", file=sys.stderr)
            print("succeeded")
            return
        if not rows or all(item["strategy"] == "timing" for item in rows):
            strategy = "timing" if not rows else "congestion"
            frequency_hz = config_clock(configs[strategy], pin)
        else:
            candidate = next_attempt(rows)
            if candidate is None:
                print("ERROR: Implementation failed. No lower positive 10 MHz clock can be derived "
                      "from the lowest failed attempts. See runs.csv.", file=sys.stderr)
                print("exhausted")
                return
            strategy, frequency_hz, _ = candidate
        frequency_mhz = format_frequency_mhz(frequency_hz)
        row = {"strategy": strategy, "frequency_mhz": frequency_mhz}
        rows.append(row)

    row.update(status="running", wns_ns="", exit_code="", reports_dir="", failure_stage="")
    write_runs(rows)
    config = configs[strategy]
    config_clock(config, pin, frequency_hz)
    print(f"INFO: Building {strategy} at {frequency_mhz} MHz using {config} "
          f"({pin} = {frequency_hz} Hz)", file=sys.stderr)
    print(strategy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="choose and configure the next attempt from runs.csv")
    prepare.add_argument("timing_cfg", type=Path)
    prepare.add_argument("congestion_cfg", type=Path)
    prepare.add_argument("pin")
    prepare_fixed = commands.add_parser("prepare-fixed", help="record an attempt at the configured clock")
    prepare_fixed.add_argument("strategy", choices=STRATEGIES)
    prepare_fixed.add_argument("config", type=Path)
    prepare_fixed.add_argument("pin")
    record = commands.add_parser("record", help="save the build result and archive its reports")
    record.add_argument("status", type=int)
    record.add_argument("reports", type=Path)
    record.add_argument("link_output", type=Path)
    record.add_argument("--latest", action="store_true", help="record the most recently started row")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            prepare_attempt({"timing": args.timing_cfg, "congestion": args.congestion_cfg}, args.pin)
        elif args.command == "prepare-fixed":
            prepare_fixed_attempt(args.strategy, args.config, args.pin)
        else:
            record_attempt(args.status, args.reports, args.link_output, latest=args.latest)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
