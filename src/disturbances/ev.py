import numpy as np
import pandas as pd
import zipfile
import io

class RealLowCarbonLondonEVReader:
    def __init__(self, archive_path=r'C:\nilm\data\external\EV_Load_Profiles.zip'):
        self.archive_path = archive_path
        self.source_type = "real_low_carbon_london_ev"
        self._df = None
        
    def load_data(self):
        if self._df is not None:
            return self._df
            
        with zipfile.ZipFile(self.archive_path, 'r') as z:
            inner_zips = [f for f in z.namelist() if 'Residential trials.zip' in f]
            if not inner_zips:
                raise FileNotFoundError("Inner EV residential zip not found.")
                
            with z.open(inner_zips[0]) as f_inner:
                with zipfile.ZipFile(f_inner) as z_inner:
                    csvs = [f for f in z_inner.namelist() if f.endswith('.csv')]
                    if not csvs:
                        raise FileNotFoundError("No EV CSV traces found.")
                        
                    # Find a valid trace with charging events (some traces might be completely empty)
                    for target_csv in csvs:
                        with z_inner.open(target_csv) as f_csv:
                            df = pd.read_csv(f_csv, usecols=['SerialNo', 'ReadingDate', 'Active Power Total (Watts)'])
                            if df['Active Power Total (Watts)'].max() > 0.5:
                                # Found an active EV trace
                                break
                    
                    df['ReadingDate'] = pd.to_datetime(df['ReadingDate'].str.strip(), dayfirst=True, format='mixed', errors='coerce')
                    df = df.dropna(subset=['ReadingDate'])
                    
                    # Convert kW to Watts. (Values like 3.2 are actually kW)
                    df['P_EV'] = df['Active Power Total (Watts)'] * 1000.0
                    
                    # Handle missing values: Forward fill up to 30 mins (3 intervals of 10 min), then 0
                    df['P_EV'] = df['P_EV'].ffill(limit=3).fillna(0.0)
                    
                    # Ensure non-negative
                    df['P_EV'] = df['P_EV'].clip(lower=0.0)
                    
                    df = df.sort_values('ReadingDate').set_index('ReadingDate')
                    df = df[~df.index.duplicated(keep='first')]
                    
                    self._df = df
                    self.source_file = target_csv
                    self.trace_identifier = str(df['SerialNo'].iloc[0])
                    self.timestamp_range = (str(df.index.min()), str(df.index.max()))
                    self.sampling_interval = "10 minutes"
                    self.units = "Watts (converted from kW in source)"
                    self.number_of_observations = len(df)
                        
        return self._df

    def get_metadata(self):
        if self._df is None:
            self.load_data()
        return {
            "source_type": self.source_type,
            "source_dataset": "Low Carbon London EV Load Profiles",
            "source_file": self.source_file,
            "source_identifier": self.trace_identifier,
            "source_field": "Active Power Total (Watts)",
            "source_unit": self.units,
            "source_resolution": self.sampling_interval,
            "source_timestamp_range": self.timestamp_range,
            "number_of_observations": self.number_of_observations,
            "transformation_method": "forward_fill_to_6s (modelling choice for temporal reconstruction)",
            "missing_value_policy": "Forward-filled up to 3 intervals (30 mins), then imputed to 0.0",
            "unit_conversion": "Multiplied by 1000 to convert kW to W. Proof: Active Power (3.170) * 1/6 hr = 0.5283, matching Import Wh (0.529)."
        }

    def extract_profile(self, target_timestamps, ev_level=None):
        """
        Extracts EV charging aligned exactly to target_timestamps.
        Uses forward-fill (zero-order hold) interpolation to preserve step loads.
        This is a modelling choice for temporal reconstruction to align external
        data to the required UK-DALE grid, not a claim about the original sampling.
        Scales the load to match ev_level (e.g., 3300.0 or 7400.0 W).
        """
        if ev_level is None or ev_level == 0.0:
            return np.zeros(len(target_timestamps))
            
        df = self.load_data()
        
        target_ts = pd.to_datetime(target_timestamps)
        if target_ts.tz is not None:
            target_ts = target_ts.tz_localize(None)
            
        duration_sec = (target_ts.max() - target_ts.min()).total_seconds()
        ev_duration_sec = (df.index.max() - df.index.min()).total_seconds()
        
        # We will build a tiled version of the EV dataset to cover the required duration
        num_tiles = int(np.ceil(duration_sec / ev_duration_sec)) + 1
        
        tiled_dfs = []
        for i in range(num_tiles):
            shifted_df = df.copy()
            shifted_df.index = shifted_df.index + pd.Timedelta(seconds=i * ev_duration_sec)
            tiled_dfs.append(shifted_df)
            
        df_tiled = pd.concat(tiled_dfs)
        df_tiled = df_tiled[~df_tiled.index.duplicated(keep='first')]
        
        # Ensure we pick a chunk that actually contains a charging event if possible
        # We enforce a > 0.1 kW (100 W) threshold to explicitly segment charging events
        active_starts = df.index[df['P_EV'] > 100.0]
        if len(active_starts) == 0:
            active_starts = df.index
            
        # Select an event start roughly in the middle of a charging session
        base_time = active_starts[np.random.randint(0, len(active_starts))]
        
        # We want to pick a start such that we shift the event into our target window.
        # Pick rand_start before base_time
        rand_start = base_time - pd.Timedelta(seconds=np.random.randint(0, int(ev_duration_sec)))
        
        # Constrain to valid ranges in the FIRST tile
        slack = pd.Timedelta(hours=1) if ev_duration_sec > 3600 else pd.Timedelta(seconds=duration_sec)
        latest_start = max(df.index.min(), df.index.max() - slack)
        rand_start = max(df.index.min(), min(rand_start, latest_start))
        rand_end = rand_start + pd.Timedelta(seconds=duration_sec)
        
        ev_slice = df_tiled.loc[rand_start:rand_end].copy()
        
        if len(ev_slice) == 0:
            return np.zeros(len(target_timestamps))
            
        shift = rand_start - target_ts.min()
        shifted_target = target_ts + shift
        
        combined_idx = ev_slice.index.union(shifted_target).sort_values()
        ev_reindexed = ev_slice.reindex(combined_idx)
        
        # Explicit Forward Fill interpolation for block loads
        ev_interpolated = ev_reindexed['P_EV'].ffill()
        
        ev_final = ev_interpolated.loc[shifted_target].values
        ev_final = np.nan_to_num(ev_final, nan=0.0)
        
        # Scale to experimental ev_level
        # The peak in the slice determines the scaling factor
        peak_p = np.max(ev_final)
        if peak_p > 100:
            scale = ev_level / peak_p
        else:
            scale = 0.0
            
        p_ev = ev_final * scale
        
        return np.clip(p_ev, 0.0, None)

_global_ev_reader = None

def generate_ev_profile(length, ev_level=None, random_seed=None, source_type=None, target_timestamps=None):
    if source_type == "synthetic_test_fixture":
        if ev_level is None or ev_level == 0.0:
            return np.zeros(length)
        valid_levels = [3300.0, 7400.0, 14800.0]
        if ev_level not in valid_levels:
            raise ValueError(f"Invalid EV level: {ev_level}")
        p_ev = np.zeros(length)
        if random_seed is not None:
            np.random.seed(random_seed)
        duration = max(1, length // 5)
        if ev_level == 14800.0:
            start1 = np.random.randint(0, length - duration + 1)
            start2 = np.random.randint(0, length - duration + 1)
            p_ev[start1:start1+duration] += 7400.0
            p_ev[start2:start2+duration] += 7400.0
        else:
            start = np.random.randint(0, length - duration + 1)
            p_ev[start:start+duration] = ev_level
        return p_ev
        
    elif source_type == "real_low_carbon_london_ev":
        if random_seed is not None:
            np.random.seed(random_seed)
            
        global _global_ev_reader
        if _global_ev_reader is None:
            _global_ev_reader = RealLowCarbonLondonEVReader()
            
        if target_timestamps is None:
            now = pd.Timestamp.now()
            target_timestamps = pd.date_range(start=now, periods=length, freq='6s')
            
        return _global_ev_reader.extract_profile(target_timestamps, ev_level=ev_level)
        
    else:
        raise ValueError(f"Invalid or missing source_type: {source_type}. Real profiles must require explicit real source_type.")
