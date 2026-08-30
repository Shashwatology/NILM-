# External Source Validation Report (Phase Q1)

This document confirms the empirical ingestion mapping for the real PV and EV datasets according to the scientific disturbance protocol.

## PV Validation
- **Source Verified**: UK Power Networks PV Solar Panel Energy Generation
- **Files Used**: `PV_Data.zip` -> `PV Data - csv files only.zip` -> `EXPORT OneMinData - Customer Endpoints.csv`
- **Field Used**: `P_GEN`
  - *Proof:* The `PV Tool Dataset – Explanatory Notes` explicitly defines `P_GEN` as "Generator Real Power (kW) ... +ve = Generating ... Should never be -ve". 
  - *(Note: `P_GEN_MAX/MIN` are only present in hourly aggregates. `P_GEN` accurately represents the generation trace in 1-minute data).*
- **Units**: `kW` (Multiplied by 1000 internally to match Watt units).
- **Resolution**: 1 minute.
- **Date Range**: 2013-07-27 to 2014-11-19.
- **Missingness Policy**: Preserved as `NaN` in source, then linearly interpolated during temporal reconstruction.
  - *Proof:* The dataset notes state that "blank rows" and "corrupted rows" were *deleted*. Therefore, missing timestamps represent data-quality gaps, not physical zero-generation events. Linear interpolation over these gaps is a scientifically defensible treatment for continuous solar insolation.
- **Number of Observations**: Extracted dynamically based on required time window.
- **Profile Selection Method**: A single customer trace is selected (most populated `Substation`/`SerialNo`), and a contiguous block of required duration is sliced.
- **Temporal Alignment**: Uses **linear interpolation** from 1-minute to the 6-second target grid to maintain a smooth curve.
  - *Note:* This is a **temporal reconstruction choice** required to align external data to the UK-DALE grid, not a claim about the original sampling process.

## EV Validation
- **Source Verified**: Low Carbon London EV Load Profiles
- **Files Used**: `EV_Load_Profiles.zip` -> `EV Residential trials.zip` -> Individual `SerialNo.csv`.
- **Field Used**: `Active Power Total (Watts)`
- **Units**: Verified as `kW`, multiplied by 1000 to yield Watts.
  - *Proof:* For a selected active charging trace, `Active Power Total (Watts)` was 3.170, and `Import Wh Total` was 0.529. Integrating 3.170 kW over a 10-minute interval (1/6 hour) yields exactly 0.5283 kWh, which perfectly matches 0.529 Wh. An EV cannot physically charge at 3.17 Watts; therefore, both columns represent kW and kWh respectively.
- **Resolution**: 10 minutes.
- **Date Range**: 2013 to 2014.
- **Missingness Policy**: Forward-filled up to 30 minutes (3 intervals), then imputed to `0.0`.
- **Number of Traces**: ~70 residential traces available.
- **Event Extraction Method**: Slices a random time window from an active trace using an explicit threshold of **`> 0.1 kW`** (100 W) to segment active charging events from meter noise or standby load. Peak power is scaled explicitly to the severity scalar requested (e.g., 3300.0 or 7400.0).
- **Temporal Alignment**: Uses **forward-fill interpolation** (zero-order hold) from 10-minute to 6-second target grid. EV charging follows block loads, so step changes are preserved instead of artificially sloping ramps.
  - *Note:* This is a **temporal reconstruction choice** required to align external data to the UK-DALE grid, not a claim about the original sampling process.

## Safety & Provenance
- The API explicitly enforces `source_type == "real_uk_power_networks_pv"` and `source_type == "real_low_carbon_london_ev"` for the respective ingestion classes.
- Any attempt to use `"synthetic_test_fixture"` inside the real pipeline raises a fatal validation error.
- All extracted series carry explicit metadata defining their origin dataset, specific identifier (`SerialNo`), timestamp span, source resolution, and transformation method.
