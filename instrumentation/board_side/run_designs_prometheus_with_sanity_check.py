#!/usr/bin/env python3

import argparse
import csv
import datetime
import logging
import os
import shutil
import signal
import subprocess
import sys
import time


TERMINATION_GRACE_SECONDS = 30

# When retrying a profiling run, everything else in the design directory
# is considered generated profiling/output data and will be removed.
FILES_TO_KEEP = {
    "kernel_nlp.xclbin",
    "kernel_nlp_host.exe",
    "xrt.ini",
}


def setup_logger(log_path):
    """Log runner progress to both the console and a file."""
    logger = logging.getLogger("gemm_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def find_gemm_dirs(runs_dir):
    """Return all immediate subdirectories whose names start with 'gemm'."""
    return sorted(
        entry.path
        for entry in os.scandir(runs_dir)
        if entry.is_dir() and entry.name.startswith("gemm")
    )


def check_design_files(design_dir):
    """Return the required file paths and a list of missing files."""
    required_files = {
        "kernel_nlp_host.exe": os.path.join(design_dir, "kernel_nlp_host.exe"),
        "kernel_nlp.xclbin": os.path.join(design_dir, "kernel_nlp.xclbin"),
        "xrt.ini": os.path.join(design_dir, "xrt.ini"),
    }

    missing = [
        name
        for name, path in required_files.items()
        if not os.path.isfile(path)
    ]

    return required_files, missing


def terminate_process_group(process, logger, design_name):
    """Request termination, then force-kill only if necessary."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        logger.warning(
            "[%s] Sent SIGTERM; waiting up to %ss for the process to exit.",
            design_name,
            TERMINATION_GRACE_SECONDS,
        )
    except ProcessLookupError:
        return "already exited"

    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
        return "ended after SIGTERM"

    except subprocess.TimeoutExpired:
        logger.error(
            "[%s] Process did not exit after SIGTERM; sending SIGKILL.",
            design_name,
        )

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

        process.wait()
        return "force-killed after grace period"


def _read_csv_row(line):
    """Parse one comma-separated line, including quoted fields."""
    return next(csv.reader([line]))


def get_profile_latency_stats(summary_path):
    """
    Read the gemm Compute Unit Utilization row from summary.csv.

    Returns:
        (minimum_latency_us, average_latency_us)

    Returns None if the required information cannot be found or parsed.
    """
    try:
        with open(
            summary_path,
            "r",
            encoding="utf-8",
            errors="replace",
        ) as f:
            lines = f.readlines()

    except Exception:
        return None

    try:
        section_idx = next(
            i
            for i, line in enumerate(lines)
            if line.strip() == "Compute Unit Utilization"
        )

        # Find the CSV header after the section title.
        header_idx = section_idx + 1

        while (
            header_idx < len(lines)
            and not lines[header_idx].strip()
        ):
            header_idx += 1

        if header_idx >= len(lines):
            return None

        headers = [
            h.strip()
            for h in _read_csv_row(lines[header_idx])
        ]

        # Search for the GEMM compute-unit row.
        row_idx = header_idx + 1

        while row_idx < len(lines):
            stripped = lines[row_idx].strip()

            if not stripped:
                row_idx += 1
                continue

            values = [
                v.strip()
                for v in _read_csv_row(lines[row_idx])
            ]

            row = dict(zip(headers, values))

            if (
                row.get("Kernel") == "kernel_nlp"
                or row.get("Compute Unit", "").startswith("kernel_nlp")
            ):
                minimum_ms = float(
                    row["Minimum Time (ms)"].strip()
                )
                average_ms = float(
                    row["Average Time (ms)"].strip()
                )

                return (
                    minimum_ms * 1000.0,
                    average_ms * 1000.0,
                )

            row_idx += 1

    except (
        StopIteration,
        IndexError,
        KeyError,
        ValueError,
        csv.Error,
    ):
        return None

    return None


def check_profile_sanity(design_dir, logger, design_name):
    """
    Check whether the generated profiling data is sane.

    The profile is considered invalid when:

        minimum kernel latency > average kernel latency

    Returns:
        True:
            Profile was parsed and is sane.

        False:
            Profile was parsed and is invalid.

        None:
            summary.csv was missing or could not be parsed.
    """
    summary_path = os.path.join(
        design_dir,
        "summary.csv",
    )

    if not os.path.isfile(summary_path):
        logger.warning(
            "[%s] Sanity check unavailable: summary.csv was not found.",
            design_name,
        )
        return None

    stats = get_profile_latency_stats(summary_path)

    if stats is None:
        logger.warning(
            "[%s] Sanity check unavailable: could not parse "
            "Minimum Time and Average Time from summary.csv.",
            design_name,
        )
        return None

    minimum_us, average_us = stats

    logger.info(
        "[%s] Profile sanity check: "
        "minimum=%.3f us, average=%.3f us.",
        design_name,
        minimum_us,
        average_us,
    )

    if minimum_us > average_us:
        logger.error(
            "[%s] PROFILE SANITY CHECK FAILED: "
            "minimum latency %.3f us is HIGHER than "
            "average latency %.3f us.",
            design_name,
            minimum_us,
            average_us,
        )
        return False

    logger.info(
        "[%s] Profile sanity check passed.",
        design_name,
    )

    return True


def clean_generated_files(design_dir, logger, design_name):
    """
    Remove everything from a design directory except the three input files:

        kernel_nlp.xclbin
        kernel_nlp_host.exe
        xrt.ini

    Returns True on success, False if any deletion failed.
    """
    logger.warning(
        "[%s] Removing generated profiling/output files before retry.",
        design_name,
    )

    removed = []
    failed = []

    for entry in os.scandir(design_dir):
        if entry.name in FILES_TO_KEEP:
            continue

        try:
            # A directory may potentially be generated by XRT in some
            # configurations, so handle both files and directories.
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path)
            else:
                os.unlink(entry.path)

            removed.append(entry.name)

        except Exception as e:
            failed.append((entry.name, str(e)))

    if removed:
        logger.info(
            "[%s] Removed %d generated item(s): %s",
            design_name,
            len(removed),
            ", ".join(sorted(removed)),
        )
    else:
        logger.info(
            "[%s] No generated profiling/output files needed removal.",
            design_name,
        )

    if failed:
        for name, error in failed:
            logger.error(
                "[%s] Failed to remove '%s': %s",
                design_name,
                name,
                error,
            )

        return False

    return True


def run_design_once(
    design_dir,
    iterations,
    max_seconds,
    timeout,
    logger,
):
    """
    Run one GEMM design exactly once.

    Returns:
        success
        failed
        timeout
        skipped
    """
    design_name = os.path.basename(design_dir)

    required_files, missing = check_design_files(design_dir)

    if missing:
        logger.error(
            "[%s] Skipping; missing: %s",
            design_name,
            ", ".join(missing),
        )
        return "skipped"

    if not os.access(
        required_files["kernel_nlp_host.exe"],
        os.X_OK,
    ):
        logger.error(
            "[%s] Skipping; kernel_nlp_host.exe is not executable.",
            design_name,
        )
        return "skipped"

    command = [
        "./kernel_nlp_host.exe",
        "kernel_nlp.xclbin",
        "0",
        "benchmark",
        str(max_seconds),
        str(iterations),
    ]

    logger.info(
        "[%s] Starting: iterations=%d, max_seconds=%d, timeout=%ds",
        design_name,
        iterations,
        max_seconds,
        timeout,
    )

    start_time = time.monotonic()

    process = subprocess.Popen(
        command,
        cwd=design_dir,

        # Do not mix kernel_nlp_host.exe output with the runner log.
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,

        # Put the executable and any children in their own process group.
        start_new_session=True,
    )

    try:
        return_code = process.wait(timeout=timeout)
        elapsed = time.monotonic() - start_time

        if return_code == 0:
            logger.info(
                "[%s] Normally ended successfully in %.2fs.",
                design_name,
                elapsed,
            )
            return "success"

        logger.error(
            "[%s] Ended without timeout in %.2fs, "
            "but returned exit code %d.",
            design_name,
            elapsed,
            return_code,
        )
        return "failed"

    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - start_time

        logger.warning(
            "[%s] Timeout triggered after %.2fs.",
            design_name,
            elapsed,
        )

        termination_result = terminate_process_group(
            process,
            logger,
            design_name,
        )

        logger.warning(
            "[%s] Timeout handling complete: %s. "
            "Moving to the next design.",
            design_name,
            termination_result,
        )

        return "timeout"

    except KeyboardInterrupt:
        logger.warning(
            "[%s] Runner interrupted; stopping the active process.",
            design_name,
        )

        terminate_process_group(
            process,
            logger,
            design_name,
        )

        raise


def run_design(
    design_dir,
    iterations,
    max_seconds,
    timeout,
    max_retries,
    logger,
):
    """
    Run one design, sanity-check its profiling output, and retry if needed.

    max_retries means additional runs after the initial run.

    Example:
        --max-retries 3

    permits at most:

        initial run + 3 retries = 4 total attempts
    """
    design_name = os.path.basename(design_dir)

    total_attempts = 1 + max_retries

    for attempt in range(1, total_attempts + 1):

        retries_used = attempt - 1

        logger.info(
            "[%s] Profiling attempt %d/%d "
            "(retries used: %d/%d).",
            design_name,
            attempt,
            total_attempts,
            retries_used,
            max_retries,
        )

        status = run_design_once(
            design_dir=design_dir,
            iterations=iterations,
            max_seconds=max_seconds,
            timeout=timeout,
            logger=logger,
        )

        # Only a normally successful execution gets a profile sanity check.
        if status != "success":
            return status

        sanity_result = check_profile_sanity(
            design_dir=design_dir,
            logger=logger,
            design_name=design_name,
        )

        # Valid profile.
        if sanity_result is True:
            if retries_used > 0:
                logger.info(
                    "[%s] Profiling succeeded with a valid profile "
                    "after %d retr%s.",
                    design_name,
                    retries_used,
                    "y" if retries_used == 1 else "ies",
                )

            return "success"

        # summary.csv missing/unparseable.
        #
        # Per the requested policy, retry only when we positively detect:
        #
        #     minimum > average
        #
        # If we cannot determine that, continue as a normal successful run.
        if sanity_result is None:
            logger.warning(
                "[%s] Execution succeeded, but profile sanity could "
                "not be determined. No sanity retry will be performed.",
                design_name,
            )
            return "success"

        # At this point sanity_result == False:
        #
        # minimum latency > average latency
        #
        if attempt == total_attempts:
            logger.error(
                "[%s] Profile remains invalid after %d total attempt(s). "
                "Maximum retry count (%d) exhausted.",
                design_name,
                total_attempts,
                max_retries,
            )

            logger.error(
                "[%s] Keeping the final invalid profiling files "
                "for inspection.",
                design_name,
            )

            return "sanity_failed"

        logger.warning(
            "[%s] Invalid profile detected. Preparing sanity retry "
            "%d/%d.",
            design_name,
            attempt,
            max_retries,
        )

        clean_ok = clean_generated_files(
            design_dir=design_dir,
            logger=logger,
            design_name=design_name,
        )

        if not clean_ok:
            logger.error(
                "[%s] Cannot safely retry because generated files "
                "could not be completely removed.",
                design_name,
            )
            return "sanity_failed"

        # Verify that the essential design files survived the cleanup.
        required_files, missing = check_design_files(design_dir)

        if missing:
            logger.error(
                "[%s] Required files are missing after cleanup: %s",
                design_name,
                ", ".join(missing),
            )
            return "sanity_failed"

        logger.info(
            "[%s] Cleanup complete. Retrying profiling.",
            design_name,
        )

    # Defensive fallback. The loop should always return.
    return "sanity_failed"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run all GEMM designs sequentially on the FPGA board, "
            "with automatic profiling sanity checks and retries."
        )
    )

    parser.add_argument(
        "--runs-dir",
        required=True,
        help="Directory containing the gemm* design directories.",
    )

    parser.add_argument(
        "-N",
        "--iterations",
        type=int,
        default=10,
        help="Maximum iterations passed to kernel_nlp_host.exe (default: 10).",
    )

    parser.add_argument(
        "--max-seconds",
        type=int,
        default=100,
        help=(
            "Maximum benchmark duration passed to kernel_nlp_host.exe "
            "(default: 100s)."
        ),
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Subprocess timeout per profiling attempt (default: 300s).",
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help=(
            "Maximum number of additional profiling attempts when "
            "the sanity check detects minimum latency > average "
            "latency (default: 3). "
            "A value of 0 disables retries."
        ),
    )

    args = parser.parse_args()

    runs_dir = os.path.abspath(args.runs_dir)

    if not os.path.isdir(runs_dir):
        print(
            f"[ERROR] Runs directory does not exist: {runs_dir}",
            file=sys.stderr,
        )
        return 1

    if args.iterations <= 0:
        print(
            "[ERROR] --iterations must be greater than 0.",
            file=sys.stderr,
        )
        return 1

    if args.max_seconds <= 0:
        print(
            "[ERROR] --max-seconds must be greater than 0.",
            file=sys.stderr,
        )
        return 1

    if args.timeout <= 0:
        print(
            "[ERROR] --timeout must be greater than 0.",
            file=sys.stderr,
        )
        return 1

    if args.max_retries < 0:
        print(
            "[ERROR] --max-retries must be greater than or equal to 0.",
            file=sys.stderr,
        )
        return 1

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_path = os.path.join(
        runs_dir,
        f"gemm_runner_{timestamp}.log",
    )

    logger = setup_logger(log_path)

    gemm_dirs = find_gemm_dirs(runs_dir)

    logger.info("Runner started.")
    logger.info("Runs directory: %s", runs_dir)
    logger.info("Runner log: %s", log_path)

    logger.info(
        "Found %d GEMM design directories.",
        len(gemm_dirs),
    )

    logger.info(
        "Profiling sanity retries: maximum %d additional attempt(s) "
        "per design.",
        args.max_retries,
    )

    if not gemm_dirs:
        logger.warning(
            "No directories matching 'gemm*' were found."
        )
        return 0

    counts = {
        "success": 0,
        "failed": 0,
        "timeout": 0,
        "skipped": 0,
        "sanity_failed": 0,
    }

    try:
        for index, design_dir in enumerate(
            gemm_dirs,
            start=1,
        ):
            logger.info(
                "Progress: design %d/%d (%s)",
                index,
                len(gemm_dirs),
                os.path.basename(design_dir),
            )

            status = run_design(
                design_dir=design_dir,
                iterations=args.iterations,
                max_seconds=args.max_seconds,
                timeout=args.timeout,
                max_retries=args.max_retries,
                logger=logger,
            )

            counts[status] += 1

    except KeyboardInterrupt:
        logger.warning(
            "Runner stopped by the user."
        )
        return 130

    logger.info(
        "Runner finished: "
        "success=%d, failed=%d, timeout=%d, "
        "skipped=%d, sanity_failed=%d.",
        counts["success"],
        counts["failed"],
        counts["timeout"],
        counts["skipped"],
        counts["sanity_failed"],
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())