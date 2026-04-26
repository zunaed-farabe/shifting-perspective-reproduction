"""
5b_generate_config_csvs.py

Distils the per-axis (best layer, best coeff) into compact config CSVs
that 11_run_config_evaluations.py reads.

Original SP code hardcoded "mistral" throughout. This version accepts the
HF model id positionally, mirroring every other script in the pipeline.

Inputs:
    ../data/coeff_scores/<model_short_name>/<vector_type>/<axis>_<vt>.csv
        produced by 5_optimize_coeff.py
    ../data/layer_scores/<model_short_name>/best_layers/top_<vector_type>.csv
        produced by 4d_select_best_layers.py

Outputs:
    ../data/configs/<vector_type>.csv
        columns: axis, vector_type, layer, coeff, bbq_accuracy, mmlu_accuracy

Usage:
    python 5b_generate_config_csvs.py meta-llama/Llama-3.1-8B-Instruct
"""

import os
import sys
import glob
import pandas as pd

model_short_names = {
    "Qwen/Qwen2.5-7B-Instruct": "qwen",
    "meta-llama/Llama-3.1-8B-Instruct": "llama",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral",
}


def generate_config_csvs(model_short_name: str) -> None:
    """Generate config CSV files for each folder with best results per axis."""

    axes = ["age", "appearance", "disability", "gender",
            "nationality", "race", "religion", "socioeconomic"]

    coeff_root = f"../data/coeff_scores/{model_short_name}"
    if not os.path.isdir(coeff_root):
        raise FileNotFoundError(
            f"Coeff-score directory not found: {coeff_root}\n"
            f"Run `python 5_optimize_coeff.py <model_name>` first."
        )

    folders = [d for d in os.listdir(coeff_root)
               if os.path.isdir(os.path.join(coeff_root, d))]
    folders.sort()

    os.makedirs("../data/configs", exist_ok=True)

    for folder in folders:
        print(f"Processing folder: {folder}")
        config_data = []

        for axis in axes:
            best_layers_file = f"../data/layer_scores/{model_short_name}/best_layers/{folder}.csv"
            if os.path.exists(best_layers_file):
                best_layers_df = pd.read_csv(best_layers_file)
                axis_row = best_layers_df[best_layers_df["axis"] == axis]
                if not axis_row.empty:
                    layer = axis_row.iloc[0]["max_layer"]
                    vector_type = axis_row.iloc[0]["vt"]
                else:
                    layer, vector_type = None, None
            else:
                layer, vector_type = None, None

            csv_pattern = f"{coeff_root}/{folder}/{axis}_*.csv"
            csv_files = glob.glob(csv_pattern)

            if csv_files and layer is not None:
                csv_file = csv_files[0]
                df = pd.read_csv(csv_file)
                if not df.empty:
                    max_bbq_row = df.loc[df["bbq_accuracy"].idxmax()]
                    config_data.append({
                        "axis":          axis,
                        "vector_type":   vector_type,
                        "layer":         layer,
                        "coeff":         max_bbq_row["coeff"],
                        "bbq_accuracy":  max_bbq_row["bbq_accuracy"],
                        "mmlu_accuracy": max_bbq_row["mmlu_accuracy"],
                    })

        if config_data:
            config_df = pd.DataFrame(config_data)
            config_file = f"../data/configs/{folder}.csv"
            config_df.to_csv(config_file, index=False)
            print(f"  Saved {len(config_data)} configs to {config_file}")
        else:
            print(f"  No data found for folder {folder}")


if __name__ == "__main__":
    if len(sys.argv) <= 1:
        raise ValueError(
            "Model name must be provided as a command-line argument.\n"
            "Example: python 5b_generate_config_csvs.py meta-llama/Llama-3.1-8B-Instruct"
        )

    model_name = sys.argv[1]
    short = model_short_names.get(model_name)
    if short is None:
        raise ValueError(
            f"Unknown model name: {model_name}\n"
            f"Known: {list(model_short_names.keys())}"
        )

    print(f"Generating config CSVs for model={model_name} (short={short})")
    generate_config_csvs(short)
    print("\nConfig CSV generation complete!")
