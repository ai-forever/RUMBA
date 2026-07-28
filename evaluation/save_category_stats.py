from __future__ import annotations

import argparse

from metric_analytics import (
    load_details_df,
    build_cat_stats,
    append_summary_rows,
    save_cat_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_folder", default="evaluation/results/lighteval_out")
    parser.add_argument("--technique_type", required=True)
    args = parser.parse_args()

    df = load_details_df(args.output_folder, args.technique_type)
    stats = build_cat_stats(df)

    stats_with_summary = append_summary_rows(stats)
    save_path = save_cat_json(stats_with_summary, args.output_folder, args.technique_type)

    print(stats_with_summary.to_string(index=False))
    print(f"saved json:   {save_path}")


if __name__ == "__main__":
    main()