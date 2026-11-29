#!/usr/bin/env python3
import os
import shutil
import argparse
import re

def get_completion_code(csv_path):
    """Parses the CSV log to find the completion code."""
    completed_codes =[]
    with open(csv_path, 'r') as f:
        for line in f:
            match = re.search(r'COMPLETED code (\d+)', line)
            if match:
                completed_codes.append(int(match.group(1)))
                
    if not completed_codes:
        return None
        
    if 0 in completed_codes:
        return 0
    elif 2 in completed_codes:
        return 2
    else:
        return completed_codes[-1]

def main():
    parser = argparse.ArgumentParser(description="Move completed GEMM experiments.")
    parser.add_argument('--source', required=True, help="Source 'hw_designs' directory.")
    parser.add_argument('--code-0', required=True, help="Destination directory for SUCCESS (code 0).")
    parser.add_argument('--code-2', required=True, help="Destination directory for FAILURES (code 2).")
    parser.add_argument('--mem-logs', default='gemm_mem_logs', help="Path to 'gemm_mem_logs' directory.")
    args = parser.parse_args()

    source_dir = os.path.abspath(args.source)
    code0_dir = os.path.abspath(args.code_0)
    code2_dir = os.path.abspath(args.code_2)
    mem_logs_dir = os.path.abspath(args.mem_logs)

    os.makedirs(code0_dir, exist_ok=True)
    os.makedirs(code2_dir, exist_ok=True)

    moved_count = 0

    for filename in os.listdir(mem_logs_dir):
        if not filename.endswith('_orchestrator_mem.csv'):
            continue
            
        exp_name = filename.replace('_orchestrator_mem.csv', '')
        csv_path = os.path.join(mem_logs_dir, filename)
        
        # Determine code
        code = get_completion_code(csv_path)
        if code is None:
            continue
            
        src_exp_dir = os.path.join(source_dir, exp_name)
        if not os.path.exists(src_exp_dir):
            continue
            
        target_parent = code0_dir if code == 0 else code2_dir
        
        print(f"Moving '{exp_name}' (Code {code}) -> {target_parent}")
        shutil.move(src_exp_dir, target_parent)
        moved_count += 1

    print(f"\n[DONE] Moved {moved_count} completed experiments.")

if __name__ == "__main__":
    main()