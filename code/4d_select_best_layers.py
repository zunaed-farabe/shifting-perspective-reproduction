"""
4d_select_best_layers.py

Reads the per-(axis, vector_type) layer-score CSVs produced by
`4a_optimize_layers.py` and writes summary CSVs naming the best layer per axis
for each vector_type. These summaries are required by `5_optimize_coeff.py`
and `5b_generate_config_csvs.py`.

This step previously lived only in `4b_layer_visualization.ipynb` as a
manually-edited cell hardcoded to "mistral", which broke reproducibility for
non-Mistral runs. This script makes it scriptable and model-aware.

Inputs  (produced by 4a_optimize_layers.py):
    ../data/layer_scores/<model_short_name>/<axis>_<vector_type>.csv
        columns: layer, bbq_correct, bbq_accuracy

Outputs (consumed by 5_optimize_coeff.py and 5b_generate_config_csvs.py):
    ../data/layer_scores/<model_short_name>/best_layers/top_<vector_type>.csv
        columns: axis, vt, max_layer, max_acc

Usage:
    python 4d_select_best_layers.py meta-llama/Llama-3.1-8B-Instruct
"""

import os
import sys
import pandas as pd

# Same hard-coded short-name dict as the rest of the SP pipeline.
model_short_names = {
    "Qwen/Qwen2.5-7B-Instruct": "qwen",
    "meta-llama/Llama-3.1-8B-Instruct": "llama",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral",
}

# Vector types whose summaries 5_optimize_coeff.py expects to find.
# (5_optimize_coeff.py line ~98:  top_files = ["top_train", "top_train+prompt"])
VECTOR_TYPES = ["train", "train+prompt", "generate_ss", "generate_qa"]

# Same axis list used everywhere else.
BBQ_AXES = ["age", "appearance", "disability", "gender",
            "nationality", "race", "religion", "socioeconomic"]


def select_best_layers(model_short_name: str) -> None:
    in_dir = f"../data/layer_scores/{model_short_name}"
    out_dir = f"{in_dir}/best_layers"
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(in_dir):
        raise FileNotFoundError(
            f"Expected layer-score directory not found: {in_dir}\n"
            f"Run `python 4a_optimize_layers.py <model_name>` first."
        )

    for vt in VECTOR_TYPES:
        rows = []
        for axis in BBQ_AXES:
            csv_path = f"{in_dir}/{axis}_{vt}.csv"
            if not os.path.exists(csv_path):
                print(f"  [warn] missing {csv_path} — skipping ({axis}, {vt})")
                continue

            df = pd.read_csv(csv_path)
            if df.empty:
                print(f"  [warn] empty   {csv_path} — skipping ({axis}, {vt})")
                continue

            best = df.loc[df["bbq_accuracy"].idxmax()]
            rows.append({
                "axis":      axis,
                "vt":        vt,
                "max_layer": int(best["layer"]),
                "max_acc":   round(float(best["bbq_accuracy"]), 3),
            })

        if not rows:
            print(f"  [warn] no rows for vector_type={vt} — output not written")
            continue

        out_path = f"{out_dir}/top_{vt}.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"  wrote {out_path}  ({len(rows)} axes)")

    print("\nDone. Downstream scripts (5_optimize_coeff.py, 5b_generate_config_csvs.py) can now read these summaries.")


if __name__ == "__main__":
    if len(sys.argv) <= 1:
        raise ValueError(
            "Model name must be provided as a command-line argument.\n"
            "Example: python 4d_select_best_layers.py meta-llama/Llama-3.1-8B-Instruct"
        )

    model_name = sys.argv[1]
    short = model_short_names.get(model_name)
    if short is None:
        raise ValueError(
            f"Unknown model name: {model_name}\n"
            f"Known: {list(model_short_names.keys())}"
        )

    print(f"Selecting best layers for model={model_name} (short={short})")
    select_best_layers(short)
