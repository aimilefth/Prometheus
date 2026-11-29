#!/usr/bin/env python3
import os
import argparse
import pandas as pd


DEVICE_CONFIG = {
    "vck190": {
        "power_data_columns": [
            'FMC_Power',
            'Transceiver_Power',
            'PL_Power',
            'System_Power',
            'FPD_Power',
            'LPD_Power',
        ],
    },
    "vek280": {
        "power_data_columns": [
            'FMC_Power',
            'GTM_Power',
            'GTY_Power',
            'PL_Power',
            'System_Power',
            'FPD_Power',
            'LPD_Power',
        ],
    },
}

POWER_DATA_COLUMNS = None


# ==========================================
# Utility Functions
# ==========================================

def print_missing_base_warning(missing_experiments, base_csv):
    """Print power-log experiments that do not exist in the base CSV."""
    if not missing_experiments:
        return

    print("\n" + "=" * 80)
    print(
        f"[WARNING] {len(missing_experiments)} GEMM experiment(s) exist in the "
        f"power CSV but are missing from base CSV '{base_csv}'."
    )
    print("[WARNING] These experiments will not be included in the output:")
    for exp in missing_experiments:
        print(f"  - {exp}")
    print("=" * 80 + "\n")


# ==========================================
# Parsing Functions
# ==========================================

def gather_power_stats(power_csv):
    """
    Gather average power statistics for each experiment.

    For every valid power sample:
      total_power = FMC_Power + Transceiver_Power + PL_Power
                    + System_Power + FPD_Power + LPD_Power

    Then calculate, per experiment:
      - the average of each individual power rail/category
      - average_power_W, the average total power
    """
    df = pd.read_csv(power_csv)

    required_columns = ['Experiment'] + POWER_DATA_COLUMNS
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Power CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    df['Experiment'] = df['Experiment'].astype(str)

    # Convert all power measurements to numeric values.
    df[POWER_DATA_COLUMNS] = df[POWER_DATA_COLUMNS].apply(
        pd.to_numeric,
        errors='coerce'
    )

    # A total-power sample is only meaningful when all six values are present.
    invalid_rows = df[POWER_DATA_COLUMNS].isna().any(axis=1)
    if invalid_rows.any():
        print(
            f"[WARNING] Ignoring {int(invalid_rows.sum())} power sample(s) "
            "with missing or non-numeric power values."
        )
        df = df[~invalid_rows].copy()

    if df.empty:
        return pd.DataFrame(columns=['Experiment'])

    # Total power for each individual measurement.
    df['average_power_W'] = df[POWER_DATA_COLUMNS].sum(axis=1)

    # Average all power measurements for each experiment.
    df_stats = (
        df.groupby('Experiment', sort=False)[
            POWER_DATA_COLUMNS + ['average_power_W']
        ]
        .mean()
        .reset_index()
    )

    # Make it explicit that the six source power columns now contain averages.
    df_stats.rename(
        columns={
            column: f'average_{column}'
            for column in POWER_DATA_COLUMNS
        },
        inplace=True
    )

    return df_stats


# ==========================================
# Main Orchestration
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Gather average power statistics from GEMM power measurements."
    )
    parser.add_argument(
        '--device',
        required=True,
        choices=['vck190', 'vek280'],
        help="Target FPGA device."
    )
    parser.add_argument(
        '--power-csv',
        required=True,
        help="Power-measurement CSV containing an Experiment column."
    )
    parser.add_argument(
        '--base-csv',
        required=True,
        help="Base CSV containing an Experiment column."
    )
    parser.add_argument(
        '--output',
        default='power_stats.csv',
        help="Output CSV filename."
    )
    parser.add_argument(
        '--save-missing',
        action='store_true',
        help="Keep base-CSV experiments that are missing from the power CSV."
    )
    args = parser.parse_args()

    global POWER_DATA_COLUMNS

    device_config = DEVICE_CONFIG[args.device]
    POWER_DATA_COLUMNS = device_config["power_data_columns"]

    if not os.path.isfile(args.power_csv):
        print(f"[Error] Power CSV '{args.power_csv}' does not exist.")
        return

    if not os.path.isfile(args.base_csv):
        print(f"[Error] Base CSV '{args.base_csv}' does not exist.")
        return

    df_base = pd.read_csv(args.base_csv)

    if 'Experiment' not in df_base.columns:
        print(
            f"[Error] Base CSV '{args.base_csv}' does not contain "
            "an 'Experiment' column."
        )
        return

    df_base['Experiment'] = df_base['Experiment'].astype(str)

    try:
        df_new = gather_power_stats(args.power_csv)
    except ValueError as e:
        print(f"[Error] {e}")
        return

    if df_new.empty:
        if args.save_missing:
            df_base.to_csv(args.output, index=False)
            print(f"Saved base CSV unchanged to '{args.output}'.")
            return

        print("\nNo valid power data found to process.")
        return

    base_experiments = set(df_base['Experiment'])
    power_experiments = set(df_new['Experiment'].astype(str))

    missing_experiments = sorted(power_experiments - base_experiments)
    print_missing_base_warning(missing_experiments, args.base_csv)

    matched_experiments = [
        exp for exp in df_new['Experiment'].astype(str)
        if exp in base_experiments
    ]

    # Power experiments absent from the base CSV are never added.
    df_new = df_new[
        df_new['Experiment'].astype(str).isin(matched_experiments)
    ].copy()

    if df_new.empty:
        if args.save_missing:
            df_base.to_csv(args.output, index=False)
            print(f"Saved base CSV unchanged to '{args.output}'.")
            return

        print("No power experiments were found in the base CSV.")
        return

    gathered_count = len(df_new)

    if args.save_missing:
        # Preserve every base-CSV experiment and update only experiments for
        # which new power statistics were gathered.
        df_final = df_base.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        df_final = df_final.reindex(
            columns=df_final.columns.union(df_new.columns, sort=False)
        )
        df_final.update(df_new)
        df_final.reset_index(inplace=True)

    else:
        # Keep only base rows corresponding to experiments present in the
        # power CSV, matching the default behavior of the other gather scripts.
        df_base_filtered = df_base[
            df_base['Experiment'].isin(matched_experiments)
        ].copy()

        # Replace existing power columns and append only genuinely new ones.
        # This avoids _x/_y suffixes when gathering power more than once.
        df_final = df_base_filtered.set_index('Experiment')
        df_new = df_new.set_index('Experiment')

        df_final = df_final.reindex(
            columns=df_final.columns.union(df_new.columns, sort=False)
        )
        df_final.update(df_new)
        df_final.reset_index(inplace=True)

    df_final.to_csv(args.output, index=False)

    print(
        f"\nDone! Gathered power stats for {gathered_count} experiments "
        f"and saved to '{args.output}'."
    )


if __name__ == "__main__":
    main()