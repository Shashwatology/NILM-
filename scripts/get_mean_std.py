import pandas as pd
import numpy as np

agg_file = "C:\\nilm\\data\\house_1\\channel_1.dat"
app_file = "C:\\nilm\\data\\house_1\\channel_12.dat"

df_agg = pd.read_csv(agg_file, sep=r"\s+", header=None, names=["ts", "agg"])
df_app = pd.read_csv(app_file, sep=r"\s+", header=None, names=["ts", "app"])

df_agg['ts'] = pd.to_datetime(df_agg['ts'], unit='s', utc=True)
df_app['ts'] = pd.to_datetime(df_app['ts'], unit='s', utc=True)

df_agg.set_index('ts', inplace=True)
df_app.set_index('ts', inplace=True)

df_agg = df_agg.resample("6s").mean()
df_app = df_app.resample("6s").mean()

start_time = max(df_agg.index.min(), df_app.index.min())
end_time = min(df_agg.index.max(), df_app.index.max())
common_grid = pd.date_range(start=start_time, end=end_time, freq="6s", tz="UTC")

df_aligned = pd.DataFrame(
    {
        "aggregate": df_agg['agg'].reindex(common_grid),
        "appliance": df_app['app'].reindex(common_grid),
    },
    index=common_grid,
)

df = df_aligned.ffill(limit=3).dropna()

time_diffs = df.index.to_series().diff().dt.total_seconds()
segment_ids = (time_diffs > 6.5).cumsum()

window_length = 599

# Build index of all valid windows
valid_starts = []
agg_vals = df['aggregate'].values.astype(np.float32)
app_vals = df['appliance'].values.astype(np.float32)

start_idx = 0
for seg_id, group in df.groupby(segment_ids):
    n = len(group)
    if n >= window_length:
        num_windows = n - window_length + 1
        valid_starts.extend(range(start_idx, start_idx + num_windows))
    start_idx += n

total_valid = len(valid_starts)
n_train = int(total_valid * 0.70)
train_starts = valid_starts[:n_train]

if len(train_starts) > 400000:
    rng = np.random.RandomState(42)
    sub_indices = np.sort(rng.choice(len(train_starts), size=400000, replace=False))
    sampled_starts = [train_starts[i] for i in sub_indices]
else:
    sampled_starts = train_starts

# Now construct the capped array
X_capped = np.empty((len(sampled_starts), window_length), dtype=np.float32)
y_capped = np.empty((len(sampled_starts),), dtype=np.float32)

for i, start in enumerate(sampled_starts):
    X_capped[i] = agg_vals[start : start + window_length]
    y_capped[i] = app_vals[start + 299]

print(f"X mean = {X_capped.mean():.2f}")
print(f"X std = {X_capped.std():.2f}")
print(f"y mean = {y_capped.mean():.2f}")
print(f"y std = {y_capped.std():.2f}")
