#!/usr/bin/env python3
import os
import sys
import time
import argparse
import logging
import subprocess
import signal
import psutil
import json
import random


class Job:
    def __init__(self, name, project_dir, csv_dir=None):
        self.name = name
        self.project_dir = project_dir
        self.csv_dir = csv_dir
        self.proc = None
        self.start_time = None
        self.log_file = None

        # Determine CSV path if logging is enabled
        self.csv_path = os.path.join(
            self.csv_dir,
            f"{self.name}_orchestrator_mem.csv"
        ) if self.csv_dir else None

    def log_csv_marker(self, marker):
        """Helper to write status markers like KILLED, COMPLETED, RESTARTED to the CSV."""
        if self.csv_path:
            try:
                with open(self.csv_path, 'a') as f:
                    f.write(f"---,{marker}\n")
            except Exception as e:
                logging.warning(
                    f"Failed to write {marker} marker to CSV for {self.name}: {e}"
                )

    def start(self):
        """Starts 'make all_retiming' and initializes the memory CSV if needed."""
        log_path = os.path.join(self.project_dir, 'orchestrator_make.log')
        self.log_file = open(log_path, 'w')

        # Initialize CSV file with headers if it doesn't exist
        if self.csv_path:
            file_exists = os.path.exists(self.csv_path)
            try:
                with open(self.csv_path, 'a') as f:
                    if not file_exists:
                        f.write("runtime_sec,mem_mb\n")
                    else:
                        f.write("---,RESTARTED\n")
            except Exception as e:
                logging.warning(
                    f"Failed to initialize CSV for {self.name}: {e}"
                )

        logging.info(f"[START] Starting job '{self.name}'.")

        # Use preexec_fn=os.setsid to create a process group. This allows us
        # to kill the parent 'make' and all child processes ('v++',
        # 'vivado', etc.) cleanly.
        self.proc = subprocess.Popen(
            ['make', 'all_retiming'],
            cwd=self.project_dir,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid
        )
        self.start_time = time.time()

    def kill_and_report(self):
        """Terminates the job, marks the memory CSV as KILLED, and preserves the cache."""
        if self.proc and self.proc.poll() is None:
            logging.info(
                f"[KILL] Terminating process group for '{self.name}'..."
            )
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait()
            except ProcessLookupError:
                self.proc.wait()
            except Exception as e:
                logging.error(
                    f"[ERROR] Failed to cleanly kill '{self.name}': {e}"
                )

        # Write the KILLED marker to the CSV
        self.log_csv_marker("KILLED")

        if self.log_file:
            self.log_file.close()

        self.proc = None
        self.start_time = None

        logging.info(f"[REPORT] Running 'make reuse_report' for '{self.name}'...")
        try:
            subprocess.run(
                ['make', 'reuse_report'],
                cwd=self.project_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )
            logging.info(
                f"[REPORT] 'make reuse_report' finished for '{self.name}'."
            )
        except Exception as e:
            logging.error(
                f"[ERROR] 'make reuse_report' failed for '{self.name}': {e}"
            )

    def get_runtime(self):
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time


def get_process_tree_memory(pid):
    """Calculates the total RSS memory (in MB) of a process and all its children."""
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)

        total_rss = parent.memory_info().rss

        for child in children:
            try:
                total_rss += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass

        return total_rss / (1024 * 1024)

    except psutil.NoSuchProcess:
        return 0.0


def select_best_job(pending_jobs):
    """Randomly selects the next pending job."""
    return random.choice(pending_jobs)


def main():
    parser = argparse.ArgumentParser(
        description="GEMM HLS Build Orchestrator"
    )
    parser.add_argument(
        '-c',
        '--config',
        type=str,
        required=True,
        help="Path to JSON config file (contains max_jobs and max_ram_gb)."
    )
    parser.add_argument(
        '-i',
        '--interval',
        type=int,
        required=True,
        help="Monitoring interval in seconds."
    )
    parser.add_argument(
        '-d',
        '--dir',
        type=str,
        required=True,
        help="Base directory containing GEMM experiments."
    )
    parser.add_argument(
        '--disable-csv',
        action='store_true',
        help="Disable CSV memory logging (enabled by default)."
    )
    args = parser.parse_args()

    # --- 1. Setup Logging ---
    log_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-7s | %(message)s'
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    script_dir = os.path.dirname(os.path.abspath(__file__))

    file_handler = logging.FileHandler(
        os.path.join(script_dir, 'orchestrator.log')
    )
    file_handler.setFormatter(log_formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    root_logger.addHandler(console_handler)

    # --- 2. Initialize CSV Directory ---
    csv_dir = None

    if not args.disable_csv:
        csv_dir = os.path.join(script_dir, "gemm_mem_logs")
        os.makedirs(csv_dir, exist_ok=True)

    # --- 3. Initial Config Validation & Job Initialization ---
    config_path = os.path.abspath(args.config)

    if not os.path.exists(config_path):
        logging.error(f"Config file {config_path} does not exist!")
        sys.exit(1)

    base_dir = os.path.abspath(args.dir)
    pending_jobs = []

    logging.info("=" * 60)
    logging.info("Starting Orchestrator")
    logging.info(f"Target Dir  : {base_dir}")
    logging.info(f"Config File : {config_path}")
    logging.info(f"Interval    : {args.interval} seconds")
    logging.info(
        f"CSV Logging : "
        f"{'Disabled' if args.disable_csv else f'Enabled ({csv_dir})'}"
    )
    logging.info("=" * 60)

    if not os.path.exists(base_dir):
        logging.error(f"Directory {base_dir} does not exist!")
        sys.exit(1)

    # Each immediate subdirectory containing a Makefile is considered a job.
    for exp_name in sorted(os.listdir(base_dir)):
        project_dir = os.path.join(base_dir, exp_name)
        makefile = os.path.join(project_dir, 'Makefile')

        if os.path.isdir(project_dir) and os.path.isfile(makefile):
            pending_jobs.append(
                Job(exp_name, project_dir, csv_dir)
            )

    if not pending_jobs:
        logging.error(
            "No valid GEMM experiments found in the specified directory."
        )
        sys.exit(1)

    logging.info(f"Discovered {len(pending_jobs)} jobs.")

    running_jobs = []
    completed_jobs = 0
    total_jobs = len(pending_jobs)

    try:
        # --- 4. Main Monitoring Loop ---
        while pending_jobs or running_jobs:

            # 0) Read dynamic configuration
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)

                max_jobs = int(config['max_jobs'])
                max_ram_mb = float(config['max_ram_gb']) * 1024

            except Exception as e:
                logging.error(
                    f"\n[ERROR] Failed to read/parse config file "
                    f"'{config_path}': {e}."
                )
                logging.error(
                    "Treating as fatal interrupt. "
                    "Terminating all running jobs..."
                )
                raise KeyboardInterrupt

            # A) Check for finished jobs
            for job in list(running_jobs):
                if job.proc.poll() is not None:
                    logging.info(
                        f"[FINISHED] Job '{job.name}' completed with "
                        f"code {job.proc.returncode}."
                    )

                    # Log COMPLETED to the CSV
                    job.log_csv_marker(
                        f"COMPLETED code {job.proc.returncode}"
                    )

                    if job.log_file:
                        job.log_file.close()

                    running_jobs.remove(job)
                    completed_jobs += 1

            # B) Evaluate Running Jobs Stats & Memory Limit
            current_mem_mb = 0.0
            job_stats = []

            for job in running_jobs:
                mem = get_process_tree_memory(job.proc.pid)
                runtime = job.get_runtime()

                current_mem_mb += mem
                job_stats.append((job, mem, runtime))

                # Append to the job's CSV log file
                if job.csv_path:
                    try:
                        with open(job.csv_path, 'a') as f:
                            f.write(f"{runtime:.2f},{mem:.2f}\n")
                    except Exception as e:
                        logging.warning(
                            f"Failed to write to CSV for {job.name}: {e}"
                        )

            if running_jobs:
                logging.info(
                    f"[MONITOR] Running Jobs: "
                    f"{len(running_jobs)}/{max_jobs} | "
                    f"Total Real Mem: {current_mem_mb:.2f} MB / "
                    f"{max_ram_mb:.2f} MB"
                )

                for job, mem, rtime in job_stats:
                    logging.info(
                        f"    -> '{job.name}': "
                        f"{rtime / 60:.1f} mins | {mem:.2f} MB"
                    )

            # Sort jobs by least time running (youngest first)
            # for both eviction scenarios.
            job_stats.sort(key=lambda x: x[2])

            # C.1) Evict youngest jobs if exceeding RAM limit
            if current_mem_mb > max_ram_mb:
                logging.warning(
                    f"[OVERLOAD] Memory {current_mem_mb:.2f} MB "
                    f"exceeds {max_ram_mb:.2f} MB limit!"
                )

                for job_info in job_stats:
                    job, mem, rtime = job_info

                    logging.warning(
                        f"[EVICT] Evicting youngest job '{job.name}' "
                        f"due to MEMORY limit "
                        f"(running for {rtime / 60:.1f} mins, "
                        f"using {mem:.2f} MB)."
                    )

                    job.kill_and_report()
                    running_jobs.remove(job)
                    pending_jobs.append(job)

                    current_mem_mb -= mem

                    if current_mem_mb <= max_ram_mb:
                        logging.info(
                            f"[RECOVERY] Memory dropped to "
                            f"{current_mem_mb:.2f} MB. "
                            f"Stopping evictions."
                        )
                        break

            # C.2) Evict youngest jobs if exceeding parallel JOB limit
            if len(running_jobs) > max_jobs:
                logging.warning(
                    f"[OVERLOAD] Running jobs ({len(running_jobs)}) "
                    f"exceeds limit ({max_jobs})!"
                )

                for job, mem, rtime in list(job_stats):
                    # Make sure the job wasn't already evicted
                    # in the memory pass.
                    if job in running_jobs:
                        logging.warning(
                            f"[EVICT] Evicting youngest job "
                            f"'{job.name}' due to MAX JOBS limit."
                        )

                        job.kill_and_report()
                        running_jobs.remove(job)
                        pending_jobs.append(job)
                        current_mem_mb -= mem

                    if len(running_jobs) <= max_jobs:
                        logging.info(
                            f"[RECOVERY] Job count dropped to "
                            f"{len(running_jobs)}. "
                            f"Stopping job evictions."
                        )
                        break

            # D) Spawn new jobs if slots available
            while len(running_jobs) < max_jobs and pending_jobs:
                best_job = select_best_job(pending_jobs)

                logging.info(
                    f"[SCHEDULE] Randomly selected '{best_job.name}'."
                )

                pending_jobs.remove(best_job)
                best_job.start()
                running_jobs.append(best_job)

            # Progress check
            logging.info(
                f"[STATUS] Progress: {completed_jobs}/{total_jobs} "
                f"finished. Pending: {len(pending_jobs)}. "
                f"Sleeping {args.interval}s."
            )

            time.sleep(args.interval)

        logging.info("=" * 60)
        logging.info("All jobs completed successfully!")
        logging.info("=" * 60)

    except KeyboardInterrupt:
        # --- Handle Ctrl+C (Interruption) ---
        logging.error(
            "\n[INTERRUPT] Caught KeyboardInterrupt "
            "(or Config Failure)! Terminating all running jobs and "
            "running 'make report'..."
        )

        for job in list(running_jobs):
            logging.error(
                f"[SHUTDOWN] Stopping '{job.name}'..."
            )
            job.kill_and_report()

        logging.info(
            "[SHUTDOWN] All jobs safely terminated and reported. "
            "Exiting orchestrator."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()