"""Create a deliberately corrupted copy of the dataset to demonstrate the
validation step stopping the pipeline.

    python scripts/make_bad_data.py data/ai4i2020.csv data/ai4i2020_bad.csv
"""
import sys

import numpy as np
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
df.loc[:49, "Tool wear [min]"] = np.nan
df.loc[50:99, "Air temperature [K]"] = 1000.0
df.to_csv(dst, index=False)
print(f"Wrote {dst}: 50 null tool-wear values, 50 out-of-range air temperatures")
