#!/usr/bin/env python3
import argparse
import datetime
import logging
import os
import signal
import subprocess
import sys
import time


TERMINATION_GRACE_SECONDS = 30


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


def run_design(
    design_dir,
    iterations,
    max_seconds,
    timeout,
    logger,
):
    """Run one Prometheus GEMM design and return its status."""
    design_name = os.path.basename(design_dir)

    required_files, missing = check_design_files(design_dir)

    if missing:
        logger.error(
            "[%s] Skipping; missing: %s",
            design_name,
            ", ".join(missing),
        )
        return "skipped"

    if not os.access(required_files["kernel_nlp_host.exe"], os.X_OK):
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


def main():
    parser = argparse.ArgumentParser(
        description="Run all Prometheus GEMM designs sequentially on the FPGA board."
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
        help="Subprocess timeout per design (default: 300s).",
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

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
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
    }

    try:
        for index, design_dir in enumerate(gemm_dirs, start=1):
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
                logger=logger,
            )

            counts[status] += 1

    except KeyboardInterrupt:
        logger.warning("Runner stopped by the user.")
        return 130

    logger.info(
        "Runner finished: success=%d, failed=%d, "
        "timeout=%d, skipped=%d.",
        counts["success"],
        counts["failed"],
        counts["timeout"],
        counts["skipped"],
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
