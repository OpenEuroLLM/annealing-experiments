import pandas as pd
import sys

df = pd.read_csv(sys.argv[1])

df["task"] = (
    df["task"].astype(str)
    + "_"
    + df["formulation"].fillna("PLACEHOLDER").astype(str)
    + "_"
    + df["prompt"].fillna("PLACEHOLDER").astype(str)
)

df2 = df[["model_name", "task", "n_shot", "metric_name", "performance"]]

df2["task"] = df2["task"].str.replace("_PLACEHOLDER", "", regex=False)

df2.to_csv(sys.argv[2], index=False)
