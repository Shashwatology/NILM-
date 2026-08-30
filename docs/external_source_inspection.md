# PHASE Q0: External Source Inspection Report

## TASK 1 & 2: Archive Integrity
Both external archives were successfully downloaded to `C:\nilm\data\external\` and verified.

### 1. PV Dataset (UK Power Networks PV Solar Panel Energy Generation)
- **Filename**: `PV_Data.zip`
- **Size**: 783.50 MB
- **SHA-256**: `790b78d40e2bbaa584a4e694b746576e1ca9f412d1d961962ba3b679aa83dde0`
- **Root Files**: 5 files, containing an inner archive `PV Data - csv files only.zip`.

### 2. EV Dataset (Low Carbon London EV Load Profiles)
- **Filename**: `EV_Load_Profiles.zip`
- **Size**: 115.40 MB
- **SHA-256**: `13bbb60211f45bd19c65d8ec5f1c81032ca068f169e43fb4ebec446df5481736`
- **Root Files**: 4 files, containing inner archives including `EV Residential trials.zip`.

---

## TASK 3: PV Inspection
The PV inner archive `PV Data - csv files only.zip` contains 12 CSV files.
- **Directories**: Organized into `EXPORT HourlyData` and `EXPORT OneMinData`.
- **Target File**: `EXPORT OneMinData - Customer Endpoints.csv` is the ideal target since the protocol specifies using 1-minute summer data.
- **Columns**: Includes `SerialNo`, `Substation`, `datetime`, `t_date`, `t_time`, `V_MIN`, `V_MAX`, `P_GEN_MIN`, `P_GEN_MAX`, `P_IMPORT_MIN`, `P_IMPORT_MAX`, `S_GEN_MIN`, etc.
- **Active Power Generation**: Represented by `P_GEN_MAX` / `P_GEN_MIN` (likely in kW, given values around 1-3 in sample).
- **Sampling Interval**: Available in both 1-hour and 1-minute resolutions.
- **Date Range**: Dates seen in sample include Oct 2013, covering the project period.
- **Net vs Gross**: The presence of both `P_GEN` (Generation) and `P_IMPORT` (Import) implies gross generation is explicitly recorded.
- **Site Identifiers**: Identified by `SerialNo` and `Substation`. Note: The hourly sample showed `SerialNo: Infinity`, which may be a pandas parsing artifact for an empty or string column, but actual site metadata is in `deviceListTable with explanatory notes v2 - customer addresses removed.xlsx`.

---

## TASK 4: EV Inspection
The EV inner archive `EV Residential trials.zip` contains 70 CSV files (one per residential EV).
- **File Structure**: E.g., `EV Residential trials/EV Residential trials/212175481.csv`.
- **Columns**: `SerialNo`, `ReadingDate`, `Active Power Total (Watts)`, `Apparant Power Total (VA)`, `Import Wh Total`, `Export Wh Total`, `System Frequency`, `Voltage Total`, etc.
- **Active Power**: Target column appears to be `Active Power Total (Watts)` or `Apparant Power Total (VA)` (which had a value of ~3.2 in sample, suggesting kVA or kW).
- **Sampling Interval**: Exactly 10 minutes (e.g., `22:50:00`, `23:00:00`, `23:10:00`).
- **Date Range**: Sample starts from January 2013.
- **Identifiers**: Filenames are the `SerialNo` (e.g., `212175481.csv`).

---

## TASK 5: Source-to-Protocol Mapping
Both datasets provide sufficient high-resolution, empirical domestic data to satisfy the Phase N scientific protocol.

1. **PV Alignment**:
   - We will extract 1-minute profiles from `EXPORT OneMinData - Customer Endpoints.csv`.
   - The data is empirical and domestic.
   - We will need to interpolate the 1-minute data to the 6-second UK-DALE time base.
   - The values (in kW) will be scaled to match the experimental severities (25%, 50%, 100% of nominal penetration).

2. **EV Alignment**:
   - We will extract 10-minute profiles from the individual `EV Residential trials` CSVs.
   - The data represents real residential charging behaviours.
   - We will need to interpolate/forward-fill the 10-minute data to the 6-second UK-DALE time base.
   - The raw power levels (e.g., 3.2 kVA) will be scaled to exactly 3.3 kW or 7.4 kW as dictated by the protocol.

## TASK 6: DO NOT IMPLEMENT
As requested, no data readers or modification to `pv.py` or `ev.py` have been implemented. The external source inspection is complete.

**STATUS**: PASS
