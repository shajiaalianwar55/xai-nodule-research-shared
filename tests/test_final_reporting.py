import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.final_reporting import summarize, paired_differences


def main():
    data = pd.DataFrame({
        "image_id": ["a", "b", "a", "b"],
        "method": ["gradcam", "gradcam", "integrated_gradients", "integrated_gradients"],
        "score": [0.2, 0.4, 0.4, np.nan],
    })
    paired = paired_differences(data, ["image_id"], ["score"])
    assert len(paired) == 2
    assert np.isclose(paired.loc[paired.image_id == "a", "score_ig_minus_gradcam"].iloc[0], 0.2)
    assert paired.loc[paired.image_id == "b", "score_ig_minus_gradcam"].isna().all()
    summary = summarize(data, ["method"], ["score"]).set_index("method")
    assert summary.loc["gradcam", "n"] == 2
    assert np.isclose(summary.loc["gradcam", "mean"], 0.3)
    assert summary.loc["integrated_gradients", "n"] == 1
    try:
        paired_differences(data.iloc[:-1], ["image_id"], ["score"])
    except ValueError:
        pass
    else:
        raise AssertionError("Unmatched methods must fail.")
    print("[PASS] Final paired reporting tests passed")


if __name__ == "__main__":
    main()
