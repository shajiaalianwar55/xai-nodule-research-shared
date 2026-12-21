"""Paired evaluation reporting helpers without model dependencies."""

import pandas as pd


METHODS = ("gradcam", "integrated_gradients")


def summarize(frame, groups, metrics):
    """Report sample count, mean, median and sample SD for each metric."""
    if frame.empty:
        return pd.DataFrame(columns=[*groups, "metric", "n", "mean", "median", "std"])
    tables = []
    for metric in metrics:
        table = (
            frame.groupby(groups, dropna=False)[metric]
            .agg(n="count", mean="mean", median="median", std="std")
            .reset_index()
        )
        table.insert(len(groups), "metric", metric)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def paired_differences(frame, keys, metrics):
    """Compute IG minus Grad-CAM for each matched observation."""
    keys = list(keys)
    metrics = list(metrics)
    left = frame.loc[frame["method"] == METHODS[0], [*keys, *metrics]]
    right = frame.loc[frame["method"] == METHODS[1], [*keys, *metrics]]
    result = left.merge(
        right, on=keys, how="outer", suffixes=("_gradcam", "_ig"),
        validate="one_to_one", indicator=True,
    )
    if not result["_merge"].eq("both").all():
        raise ValueError("Paired evaluation has unmatched method observations.")
    result = result.drop(columns="_merge")
    for metric in metrics:
        result[metric + "_ig_minus_gradcam"] = (
            result[metric + "_ig"] - result[metric + "_gradcam"]
        )
    return result
