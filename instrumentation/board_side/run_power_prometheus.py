#!/usr/bin/env python3
import os
import sys
import csv
import time
import math
import shlex
import datetime
import argparse
import subprocess

from tqdm import tqdm

try:
    from pat import poweradvantage
except ImportError:
    print(
        "[ERROR] Could not import 'poweradvantage' from 'pat'. "
        "Make sure the library is installed."
    )
    sys.exit(1)


# ====== Configuration ======

DEVICE_CONFIG = {
    "vck190": {
        "pat_name": "VCK190",
        "dropbear_key_path": "/home/petalinux/.ssh/id_rsa_openssh",
        "power_data_columns": [
            "FMC_Power",
            "Transceiver_Power",
            "PL_Power",
            "System_Power",
            "FPD_Power",
            "LPD_Power",
        ],
    },
    "vek280": {
        "pat_name": "VEK280",
        "dropbear_key_path": "/home/petalinux/.ssh/id_dropbear",
        "power_data_columns": [
            "FMC_Power",
            "GTM_Power",
            "GTY_Power",
            "PL_Power",
            "System_Power",
            "FPD_Power",
            "LPD_Power",
        ],
    },
}

PAT_NAME = None

# SSH key used by the System Controller to connect to the FPGA Linux system.
DROPBEAR_KEY_PATH = None

# Timing defaults.
STABILIZATION_SECONDS_DEFAULT = 20
WORKLOAD_EXTRA_SECONDS_DEFAULT = 10
COOLDOWN_SECONDS_DEFAULT = 10

# After power gathering finishes, the GEMM workload should only have
# WORKLOAD_EXTRA_SECONDS left. Give SSH substantially more time than that
# before assuming that the remote process is hung.
SSH_TIMEOUT_EXTRA_SECONDS_DEFAULT = 300

# Extra time beyond the expected workload duration before the remote process
# is forcibly terminated.
REMOTE_TIMEOUT_EXTRA_SECONDS_DEFAULT = 100
REMOTE_KILL_GRACE_SECONDS = 5

POWER_DATA_COLUMNS = None

# ===========================

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run GEMM power workloads on the FPGA system over SSH and collect "
            "power measurements locally on the System Controller."
        )
    )

    parser.add_argument(
        "run_directory",
        help=(
            "Local directory containing the gemm_* design directories. "
            "Each design directory must contain kernel_nlp_host.exe and kernel_nlp.xclbin."
        ),
    )
    parser.add_argument(
        "server_ip",
        help="IP address or hostname of the FPGA Linux system.",
    )
    parser.add_argument(
        "server_user",
        help="Username on the FPGA Linux system.",
    )

    parser.add_argument(
        "--device",
        required=True,
        choices=["vck190", "vek280"],
        help="Target FPGA device.",
    )
    parser.add_argument(
        "--remote-base-path",
        required=True,
        help=(
            "Remote directory containing the same gemm_* design directories "
            "on the FPGA Linux system."
        ),
    )
    parser.add_argument(
        "--power-measure-duration",
        type=float,
        required=True,
        help="Power gathering duration in seconds.",
    )
    parser.add_argument(
        "--power-sampling-interval",
        type=float,
        required=True,
        help="Delay between power samples in seconds.",
    )

    parser.add_argument(
        "--stabilization-seconds",
        type=float,
        default=STABILIZATION_SECONDS_DEFAULT,
        help=(
            "Delay after launching the remote workload before power gathering "
            f"starts (default: {STABILIZATION_SECONDS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--extra-seconds",
        type=float,
        default=WORKLOAD_EXTRA_SECONDS_DEFAULT,
        help=(
            "Extra time added to the remote GEMM workload after the requested "
            f"stabilization + gathering time (default: {WORKLOAD_EXTRA_SECONDS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=COOLDOWN_SECONDS_DEFAULT,
        help=(
            "Delay after each experiment before starting the next one "
            f"(default: {COOLDOWN_SECONDS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--ssh-timeout-extra-seconds",
        type=float,
        default=SSH_TIMEOUT_EXTRA_SECONDS_DEFAULT,
        help=(
            "Additional grace period after the expected remote workload end "
            "before killing a hung SSH client "
            f"(default: {SSH_TIMEOUT_EXTRA_SECONDS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--remote-timeout-extra-seconds",
        type=float,
        default=REMOTE_TIMEOUT_EXTRA_SECONDS_DEFAULT,
        help=(
            "Extra time added on top of the expected remote workload duration "
            "before forcibly terminating kernel_nlp_host.exe "
            f"(default: {REMOTE_TIMEOUT_EXTRA_SECONDS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="power_logs",
        help="Directory for power CSV files (default: power_logs).",
    )

    args = parser.parse_args()

    if args.power_measure_duration <= 0:
        parser.error("--power-measure-duration must be greater than 0.")
    if args.power_sampling_interval <= 0:
        parser.error("--power-sampling-interval must be greater than 0.")
    if args.stabilization_seconds < 0:
        parser.error("--stabilization-seconds must be >= 0.")
    if args.extra_seconds < 0:
        parser.error("--extra-seconds must be >= 0.")
    if args.cooldown_seconds < 0:
        parser.error("--cooldown-seconds must be >= 0.")
    if args.ssh_timeout_extra_seconds <= 0:
        parser.error("--ssh-timeout-extra-seconds must be greater than 0.")
    if args.remote_timeout_extra_seconds <= 0:
        parser.error("--remote-timeout-extra-seconds must be greater than 0.")

    return args


def get_design_dirs(run_directory):
    """Return immediate gemm_* design directories."""
    return sorted(
        os.path.join(run_directory, entry)
        for entry in os.listdir(run_directory)
        if entry.startswith("gemm_")
        and os.path.isdir(os.path.join(run_directory, entry))
    )


def check_run_files(local_design_path):
    """Check for the exact files used by this project's board-side runner."""
    hostexe_path = os.path.join(local_design_path, "kernel_nlp_host.exe")
    xclbin_path = os.path.join(local_design_path, "kernel_nlp.xclbin")

    if not os.path.isfile(hostexe_path):
        return False, f"kernel_nlp_host.exe not found: {hostexe_path}"

    if not os.path.isfile(xclbin_path):
        return False, f"kernel_nlp.xclbin not found: {xclbin_path}"

    return True, None


def write_master_header_if_needed(master_file_path):
    """Write the CSV header if the output file does not exist or is empty."""
    if os.path.exists(master_file_path) and os.path.getsize(master_file_path) > 0:
        return

    master_header = ["Timestamp", "Experiment"] + POWER_DATA_COLUMNS

    try:
        with open(master_file_path, "w", newline="") as f:
            csv.writer(f).writerow(master_header)
        print(f"[INFO] Power log header written to {master_file_path}")
    except OSError as e:
        print(f"[ERROR] Could not write header to power log file: {e}")
        raise


def start_remote_command(command, server_ip, server_user):
    """
    Start the GEMM workload on the FPGA Linux system over SSH.

    The returned Popen object represents the local SSH process.
    """
    ssh_full_command = [
        "ssh",
        "-i",
        DROPBEAR_KEY_PATH,
        f"{server_user}@{server_ip}",
        command,
    ]

    print(f"[INFO] Launching remote command:\n{command}")

    try:
        proc = subprocess.Popen(
            ssh_full_command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("[INFO] Remote command started.")
        return proc
    except FileNotFoundError as e:
        print(f"[ERROR] Failed to start SSH command: {e}")
        return None


def collect_power_data_simple_delay(
    total_duration_seconds,
    fixed_delay_after_sample,
):
    """Collect power samples from the local System Controller hardware."""
    power_samples = []
    start_time = time.monotonic()

    try:
        pa_instance = poweradvantage(PAT_NAME, "SC")
    except Exception as e:
        print(f"[FATAL] Could not initialize poweradvantage library: {e}")
        return []

    while (time.monotonic() - start_time) < total_duration_seconds:
        try:
            sample = pa_instance.printpower()
            if isinstance(sample, list) and len(sample) == len(POWER_DATA_COLUMNS):
                power_samples.append(sample)
        except Exception as e:
            print(f"[WARN] Exception during a power sample attempt: {e}")

        time.sleep(fixed_delay_after_sample)

    return power_samples


def main():
    args = parse_args()

    global PAT_NAME
    global DROPBEAR_KEY_PATH
    global POWER_DATA_COLUMNS

    device_config = DEVICE_CONFIG[args.device]
    PAT_NAME = device_config["pat_name"]
    DROPBEAR_KEY_PATH = device_config["dropbear_key_path"]
    POWER_DATA_COLUMNS = device_config["power_data_columns"]

    if not os.path.isdir(args.run_directory):
        print(f"[ERROR] Run directory does not exist: {args.run_directory}")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)

    csv_filename_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"gemm_power_prometheus_{csv_filename_timestamp}.csv"
    master_log_filepath = os.path.join(args.output_dir, output_filename)
    print_log_filepath = os.path.splitext(master_log_filepath)[0] + ".log"
    sys.stdout = Tee(sys.stdout, open(print_log_filepath, "a", buffering=1))

    write_master_header_if_needed(master_log_filepath)

    all_design_dirs = get_design_dirs(args.run_directory)

    print(f"[INFO] Found {len(all_design_dirs)} GEMM design directories.")
    print(
        "[INFO] Timing: "
        f"stabilization={args.stabilization_seconds}s, "
        f"power_gathering={args.power_measure_duration}s, "
        f"extra={args.extra_seconds}s, "
        f"cooldown={args.cooldown_seconds}s"
    )

    # kernel_nlp_host.exe accepts integer seconds. Round upward so the remote workload
    # is never shorter than stabilization + power gathering + extra time.
    workload_seconds = math.ceil(
        args.stabilization_seconds
        + args.power_measure_duration
        + args.extra_seconds
    )

    # Give the remote workload extra wall-clock time beyond its expected
    # duration before forcibly terminating it.
    remote_timeout_seconds = math.ceil(
        workload_seconds + args.remote_timeout_extra_seconds
    )

    # This timeout starts only after power gathering has completed. At that
    # point, the workload should have approximately extra_seconds remaining.
    ssh_wait_timeout = math.ceil(
        args.extra_seconds + args.ssh_timeout_extra_seconds
    )

    # The SSH timeout starts after stabilization and power gathering, so its
    # effective timeout measured from remote launch is:
    ssh_connection_timeout = math.ceil(
        args.stabilization_seconds
        + args.power_measure_duration
        + ssh_wait_timeout
    )

    if remote_timeout_seconds >= ssh_connection_timeout:
        print(
            f"[ERROR] Remote timeout ({remote_timeout_seconds}s) must be less "
            f"than the effective SSH connection timeout "
            f"({ssh_connection_timeout}s)."
        )
        return 1

    print(
        f"[INFO] Remote kernel_nlp_host.exe power duration: {workload_seconds}s"
    )
    print(
        f"[INFO] SSH wait timeout after power gathering: {ssh_wait_timeout}s"
    )

    master_log_file = open(master_log_filepath, "a", newline="")
    csv_writer = csv.writer(master_log_file)
    pbar = tqdm(total=len(all_design_dirs), desc="Overall Progress")

    try:
        for design_path in all_design_dirs:
            design_name = os.path.basename(design_path)
            pbar.set_description(f"Running {design_name[:32]}...")

            run_files_ok, error_message = check_run_files(design_path)
            if not run_files_ok:
                print(f"[WARN] {error_message}. Skipping {design_name}.")
                pbar.update(1)
                continue

            remote_design_path = (
                f"{args.remote_base_path.rstrip('/')}/{design_name}"
            )

            # kernel_nlp_host.exe usage:
            #   kernel_nlp_host.exe <xclbin> <device_index>
            #                 <benchmark|power> [seconds] [iterations]
            #
            # For power mode we run by time only:
            #   seconds    = stabilization + gathering + extra
            #   iterations = 0
            shell_command = (
                f"cd {shlex.quote(remote_design_path)} && "
                f"exec timeout -k {REMOTE_KILL_GRACE_SECONDS}s "
                f"{remote_timeout_seconds}s "
                f"./kernel_nlp_host.exe kernel_nlp.xclbin 0 power {workload_seconds} 0"
            )

            remote_proc = start_remote_command(
                shell_command,
                args.server_ip,
                args.server_user,
            )

            if remote_proc is None:
                print(
                    f"[ERROR] Could not launch remote workload for "
                    f"{design_name}. Skipping."
                )
                pbar.update(1)
                time.sleep(args.cooldown_seconds)
                continue

            # Important: allow the FPGA workload and power rails to stabilize
            # before recording samples.
            print(
                f"[INFO] Stabilization period "
                f"({args.stabilization_seconds} seconds)..."
            )
            time.sleep(args.stabilization_seconds)

            # If SSH already exited, the workload failed before measurement.
            if remote_proc.poll() is not None:
                print(
                    f"[WARN] Remote workload for {design_name} exited before "
                    "power gathering started. Skipping power collection."
                )
                pbar.update(1)
                print(
                    f"[INFO] Cooldown period "
                    f"({args.cooldown_seconds} seconds)..."
                )
                time.sleep(args.cooldown_seconds)
                continue

            print(
                f"[INFO] Collecting power for "
                f"{args.power_measure_duration} seconds..."
            )
            power_data_samples = collect_power_data_simple_delay(
                args.power_measure_duration,
                args.power_sampling_interval,
            )

            print(
                f"[INFO] Power collection finished. "
                f"Found {len(power_data_samples)} valid samples."
            )

            if power_data_samples:
                print(
                    f"[INFO] Writing {len(power_data_samples)} samples to CSV..."
                )

                for power_reading in power_data_samples:
                    timestamp = (
                        datetime.datetime.now()
                        .strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    )
                    log_entry = [
                        timestamp,
                        design_name,
                        *power_reading,
                    ]
                    csv_writer.writerow(log_entry)

                master_log_file.flush()
                print("[INFO] CSV write complete and flushed.")
            else:
                print(
                    "[WARN] No power data was collected for this run. "
                    "CSV will not be updated."
                )

            print("[INFO] Waiting for remote GEMM workload to finish...")

            try:
                remote_return_code = remote_proc.wait(
                    timeout=ssh_wait_timeout
                )

                if remote_return_code != 0:
                    print(
                        f"[WARN] Remote SSH command for {design_name} "
                        f"returned exit code {remote_return_code}."
                    )

            except subprocess.TimeoutExpired:
                print(
                    f"[WARN] Remote command did not finish within "
                    f"{ssh_wait_timeout}s after power gathering. "
                    "Killing the SSH client."
                )
                remote_proc.kill()
                remote_proc.wait()

            # Important: allow the hardware to cool down/stabilize before
            # starting the next design.
            print(
                f"[INFO] Cooldown period "
                f"({args.cooldown_seconds} seconds)..."
            )
            pbar.update(1)
            time.sleep(args.cooldown_seconds)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        return 130

    finally:
        print("\n[INFO] Experiment run finished. Closing resources.")
        master_log_file.close()
        pbar.close()

    print(f"[INFO] All experiments processed. Power log: {master_log_filepath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())