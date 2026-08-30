# ANTIGRAVITY IMPLEMENTATION BRIEF
## Project: Factorial study of NILM robustness under PV, EV and voltage deviation

**How to use this file.**
1. Save it in your repo root as `PROTOCOL.md`.
2. Paste **§0 (the protocol block)** at the start of EVERY new Antigravity session. Agents lose earlier context; a fresh session will happily reinvent a decision you already locked.
3. Then paste ONE stage prompt from §2. One stage at a time. Read what it wrote. Run it. Only then move to the next stage.

**The single most important rule:** never let the agent write more than one file before you have run the previous one. Four files written blind means four bugs at once and no way to tell which layer broke.

---

# §0 — PROTOCOL BLOCK (paste at the start of every session)

```
RESEARCH PROTOCOL — DO NOT MODIFY

You are implementing a scientific experiment. The research design is
already finalised. Your job is implementation only. You must not change
any experimental assumption, even if you believe a different choice
would be better.

CONTEXT
We test whether rooftop-PV backfeed, EV charging and voltage deviation
degrade NILM performance additively or interactively. A sequence-to-point
NILM model is trained on clean data, frozen, then evaluated under eight
factorial disturbance conditions.

FIXED DECISIONS
1.  Dataset: UK-DALE. Load from CSV directly. Do NOT use NILMTK.
2.  Model: Seq2Point CNN (Zhang et al., AAAI 2018). Only this model.
3.  Appliances: fridge first, then kettle. Washing machine only later.
4.  Primary training arm: clean data (S0) only.
5.  Secondary training arm ("augmentation"): S0 + single-stressor
    conditions S1, S2, S3 only.
6.  NEVER train the augmentation arm on S4-S7. Those must remain unseen.
7.  Test conditions: all of S0-S7, for both arms.
8.  Voltage disturbance modifies appliance TARGETS through a ZIP model.
9.  Under voltage disturbance the ground-truth target is the ZIP-adjusted
    appliance power P'_a(t), NOT the original clean appliance power.
10. The UK-DALE aggregate contains unmetered residual load. That residual
    must pass through the disturbance operation UNCHANGED.
11. The aggregate is NOT the sum of monitored appliances. Never assert
    that it is. Validate injectors using deltas only:

        delta_expected = ((P_target_disturbed - P_clean).sum(axis=1)
                          + P_EV - P_PV)
        delta_actual   = P_agg_disturbed - P_agg_clean
        assert np.allclose(delta_actual, delta_expected,
                           rtol=1e-3, atol=1e-1)

12. Every results row stores: severity_index, on_threshold,
    on_state_prevalence, seed, disturbance_realisation, runtime_seconds.
13. All results append to ONE canonical file: results.csv.
14. Do not invent missing ZIP coefficients or any other physical constant.
15. If a required parameter is missing, STOP and print
    "TODO: <parameter>". NEVER substitute a default value.
16. Validate each disturbance injector independently before running the
    full factorial experiment.
17. Do not alter severity definitions, target definitions, data splits,
    or experimental conditions without explicit approval.

WORKING STYLE
- Implement exactly one file per request. Stop after that file.
- After writing a file, print how to run it and what output to expect.
- Do not create helper files, configs, or abstractions I did not ask for.
- Do not refactor code I have already accepted.
- If a spec is ambiguous, ask. Do not guess.
- Use PyTorch. Use mixed precision (torch.cuda.amp). Target: laptop
  RTX 3050, 4 GB VRAM. Prefer memory-frugal choices.
```

---

# §1 — FILE PLAN

Build in this order. Nothing is written until the previous file has been run successfully.

| Stage | File | Purpose | Gate before proceeding |
|---|---|---|---|
| 1 | `data.py` | Load + resample + window UK-DALE | Prints correct shapes and date range |
| 2 | `model.py` | Seq2Point architecture | Forward pass on random tensor returns right shape |
| 3 | `train.py` | Training loop + logging | **Smoke test: loss decreases** |
| 4 | `evaluate.py` | F1 / MAE / energy accuracy | Returns sane numbers on clean test set |
| — | — | **BASELINE CHECKPOINT** | Clean fridge F1 plausible vs published |
| 5 | `injectors.py` | PV, EV, voltage(ZIP) | All three delta-assertions pass |
| 6 | `conditions.py` | Generate S0–S7 | 8 test sets built and validated |
| 7 | `run_experiment.py` | Full factorial sweep → results.csv | results.csv populated |
| 8 | `analyse.py` | Interaction model + 3 figures | Figures render |

---

# §2 — STAGE PROMPTS

Paste §0 first, then one of these.

---

### STAGE 1 — `data.py`

```
Implement data.py only. Stop after this file.

INPUT
UK-DALE house 1 CSVs. Assume this layout (tell me if it differs):
  ukdale/house_1/channel_1.dat   <- aggregate (mains)
  ukdale/house_1/channel_N.dat   <- appliance submeters
Each .dat is whitespace-separated: unix_timestamp value_watts

REQUIREMENTS
1. load_channel(path) -> pandas Series indexed by UTC DatetimeIndex.
2. Resample to 6 seconds using BLOCK-AVERAGING (.resample('6s').mean()).
   Do NOT decimate or take instantaneous samples. This mimics what a
   real load-profile register records.
3. Align aggregate and appliance series on a common time index.
   Forward-fill gaps up to 3 samples only; drop longer gaps.
4. Build sliding windows:
     window_length = 599
     stride        = 1
     X[i] = aggregate[i : i+599]              shape (599,)
     y[i] = appliance[i + 299]                scalar (midpoint target)
   This is the standard seq2point formulation.
5. Normalisation: z-score using TRAIN-SPLIT statistics only.
   Save mean/std to a JSON file. Never compute them on test data.
6. Split by time, not randomly:
     train 70% / val 15% / test 15%, in chronological order.
   Print the exact date range of each split.
7. Save X and y to .npy files (float32). Windowing on the fly in Python
   is 3-5x slower and will starve the GPU. Precompute once.
8. Cap total training windows at 400_000 (random subsample with a fixed
   seed if more). Print how many were dropped.
9. Provide a CLI: python data.py --appliance fridge --house 1

OUTPUT ON RUN
Print: rows loaded, date range per split, X/y shapes per split,
normalisation mean/std, number of windows, file paths written, and
the fraction of samples that were gap-filled.

If the UK-DALE channel-to-appliance mapping is not obvious from the
files, STOP and print "TODO: channel mapping" rather than guessing
which channel is the fridge.
```

---

### STAGE 3 — `train.py`

```
Implement train.py only. Stop after this file.

REQUIREMENTS
1. Args: --appliance --seed --epochs --batch-size --smoke-test
2. Seed everything: torch, numpy, random. Set
   torch.backends.cudnn.deterministic = True.
3. Optimiser Adam, lr=1e-3. Loss: MSE on normalised targets.
4. Mixed precision via torch.cuda.amp (GradScaler + autocast).
5. DataLoader: num_workers=4, pin_memory=True, persistent_workers=True.
   Load the .npy files with np.load(..., mmap_mode='r').
6. Early stopping on validation loss, patience=3. Save best checkpoint.
7. --smoke-test flag: use only 10,000 training windows and 1 epoch.
8. Log per epoch to training_log.csv:
     appliance, seed, epoch, train_loss, val_loss,
     epoch_seconds, gpu_mem_mb
9. At the end print: total runtime_seconds, best val_loss,
   peak GPU memory, and mean samples/second.
10. Checkpoint every epoch, not only at the end. Laptops sleep and crash.

SMOKE TEST IS THE GATE. It passes only if the loss DECREASES across
steps. Code that runs without crashing but shows a flat loss curve
indicates misaligned targets — that is a FAILURE, not a pass.
Print a clear PASS/FAIL line based on whether final loss < initial loss.
```

---

### STAGE 4 — `evaluate.py`

```
Implement evaluate.py only. Stop after this file.

REQUIREMENTS
1. Load a checkpoint, run inference on a given test set, de-normalise
   predictions back to watts.
2. Compute:
   - MAE (watts)
   - Energy accuracy: 1 - |sum(pred) - sum(true)| / sum(true)
   - F1, precision, recall on the ON/OFF state, where a sample is ON if
     power > on_threshold
3. on_threshold is a REQUIRED argument. Do not default it. If not
   supplied, STOP and print "TODO: on_threshold for <appliance>".
   - Fridge: 50 W
   - Kettle: 2000 W (Source: Zhang et al., "Sequence-to-Point Learning with Neural Networks for Non-Intrusive Load Monitoring" / established UK-DALE Seq2Point evaluation protocol)
4. Also compute and return on_state_prevalence = fraction of true
   samples that are ON. We need this to interpret F1.
5. Compute ANR (appliance-to-noise ratio) for the test aggregate:
       ANR = 10 * log10( var(target_appliance) /
                         var(aggregate - target_appliance) )
   This is a signal statistic computed WITHOUT the model. It must never
   use predictions.
6. Append one row to results.csv with EXACTLY these columns, in order:
     appliance, condition, pv_level, ev_level, voltage_level,
     severity_index, seed, disturbance_realisation, training_mode,
     preprocessing, on_threshold, on_state_prevalence,
     f1, precision, recall, mae, energy_accuracy, anr, runtime_seconds
   Create the file with a header if it does not exist; append otherwise.
7. Never print results for manual copying into a paper. results.csv is
   the only source of truth.
```

---

### 🛑 BASELINE CHECKPOINT — do not proceed past this

Before writing any injector, run the full clean fridge model and check the numbers are plausible against published seq2point results on UK-DALE.

If F1 is near zero, or MAE is wildly off, **the bug is in the pipeline, not the science.** Debug now. Injecting disturbances into a broken baseline wastes the rest of the sprint.

Record in a two-column table: your F1, MAE, energy accuracy vs. published reference values. This table goes in the paper.

---

### STAGE 5 — `injectors.py`

```
Implement injectors.py only. Stop after this file.

Three functions, each returning a modified aggregate AND modified
appliance targets.

--- PV INJECTOR ---
    P_agg_new = P_agg - rho * P_pv(t)
    Appliance targets UNCHANGED (PV does not alter appliance behaviour).
    rho in {0.25, 0.5, 1.0} = severity levels 1, 2, 3.
    rho scales a PV trace normalised to the household's peak load.
    PV trace source: STOP and print "TODO: PV trace source" — I will
    supply the file. Do NOT generate a smooth sine or Gaussian bell
    curve; the cloud-transient ramps are the physical mechanism under
    study and a smooth curve destroys them.

--- EV INJECTOR ---
    P_agg_new = P_agg + P_ev(t)
    Appliance targets UNCHANGED.
    CC-CV profile: constant power at rated level until 80% SoC, then
    linear taper to zero over the final 20%.
    Severity 1: 3.3 kW, one session/day
    Severity 2: 7.4 kW, one session/day
    Severity 3: 7.4 kW, two sessions/day
    Arrival time drawn from a distribution seeded by
    disturbance_realisation.

--- VOLTAGE INJECTOR (the one that changes targets) ---
    Step 1: build V(t) with sag events (depth, duration, rate).
            Cap minimum depth at 0.7 pu — below that, real equipment
            drops out and the static ZIP model is no longer credible.
    Step 2: ZIP-adjust each monitored appliance target:

        P_target_disturbed = P_clean * (
            alpha_Z * (V / V0) ** 2
            + alpha_I * (V / V0)
            + alpha_P
        )
        # alpha_Z + alpha_I + alpha_P = 1

    Step 3: apply the same delta to the aggregate, leaving the
            unmetered residual untouched:

        P_agg_new = P_agg + (P_target_disturbed - P_clean).sum(axis=1)

    ZIP coefficients:
        kettle: alpha_Z=1.0, alpha_I=0.0, alpha_P=0.0  (pure resistive)
        fridge: TODO — do not invent. Print "TODO: fridge ZIP".
        washing machine: TODO — do not invent.

--- VALIDATION (mandatory, runs in __main__) ---
For each injector, assert:

    delta_expected = ((P_target_disturbed - P_clean).sum(axis=1)
                      + P_EV - P_PV)
    delta_actual   = P_agg_disturbed - P_agg_clean
    assert np.allclose(delta_actual, delta_expected,
                       rtol=1e-3, atol=1e-1)

Also assert: no appliance target is negative. (The AGGREGATE may go
negative under PV backfeed — that is physically correct and expected.)
```

---

### STAGE 6 — `conditions.py`

```
Implement conditions.py only. Stop after this file.

Generate the eight factorial test sets. All at severity_index=2
(moderate) for the main experiment.

  ID  PV  EV  Voltage
  S0  -   -   -
  S1  Y   -   -
  S2  -   Y   -
  S3  -   -   Y
  S4  Y   Y   -
  S5  Y   -   Y
  S6  -   Y   Y
  S7  Y   Y   Y

REQUIREMENTS
1. Compose injectors in a fixed order: voltage first (it changes
   targets), then EV, then PV. Document this order in a comment —
   composition order affects reproducibility.
2. Each condition generated for disturbance_realisation in {1,2,3}.
   One realisation = one draw of (PV day segment, EV arrival times,
   sag event timings). Same severity spec, different random instance.
3. Run the delta validation from injectors.py on every generated
   condition. Fail loudly if any assertion fails.
4. Save each as .npy with a clear naming scheme:
   test_S4_sev2_real1.npy
5. Print a summary table: condition, realisation, mean aggregate,
   min aggregate, ANR, fraction of samples with negative aggregate.
   Eyeball this table before running the experiment — it is your last
   chance to catch a nonsensical injector cheaply.
```

---

### STAGE 7 — `run_experiment.py`

```
Implement run_experiment.py only. Stop after this file.

Loop over: appliance x condition(S0-S7) x realisation(1-3) x
seed(1-3) x training_mode(clean, augmented) x preprocessing(none).

For each combination: load the frozen checkpoint, evaluate on the
corresponding test set, append one row to results.csv.

REQUIREMENTS
1. This is INFERENCE ONLY. No training happens here. That is why the
   full sweep is cheap.
2. Resumable: skip any combination already present in results.csv.
   Match on all identifying columns.
3. Print progress as "42/144 complete, ~11 min remaining".
4. If a checkpoint is missing, skip and log a warning. Do not crash the
   whole sweep for one missing model.
```

---

### STAGE 8 — `analyse.py`

```
Implement analyse.py only. Stop after this file.

Read results.csv. Produce:

1. INTERACTION ANALYSIS (the headline result)
   For each pair and the triple, compute:
     observed_degradation  = F1(S0) - F1(S_combined)
     additive_prediction   = sum of individual degradations
     interaction           = observed - additive
   Report with bootstrap 95% CIs over seeds and realisations.
   Positive interaction = super-additive = stressors compound.

2. MIXED MODEL
   f1 ~ pv * ev * voltage + training_mode
   with seed and disturbance_realisation as random effects.
   Use statsmodels. Print the coefficient table with CIs.
   Seeds and realisations are a CROSSED design — they are NOT nine
   independent samples. Do not treat them as iid.

3. FIGURE 1 — interaction plot
   Grouped bars per combined condition: observed vs additive-predicted
   degradation, with error bars.

4. FIGURE 2 — appliance x condition heatmap
   Rows = appliances, columns = S0-S7, cells = delta-F1 from clean,
   diverging colormap centred at zero.

5. FIGURE 3 — ANR vs F1 scatter
   Points coloured by condition, one fitted curve overlaid. If a single
   curve fits all conditions, degradation is predictable from signal
   corruption alone, without appliance ground truth.

Figures: 300 dpi, PDF, single-column width (3.5 in). Use no colour that
fails in greyscale.
```

---

# §3 — WHAT TO DO TONIGHT, IN ORDER

1. Paste §0, then Stage 1. Run `data.py`. Check the printed shapes and date ranges look sane.
2. Stage 2. Run `model.py`. Confirm the parameter count and that it fits in VRAM.
3. Stage 3. Run **the smoke test**: `python train.py --appliance fridge --seed 1 --smoke-test`. Five minutes. **Loss must decrease.**
4. Stage 4. Run `evaluate.py` on the smoke-test checkpoint just to confirm it returns numbers at all.
5. Only now: `python train.py --appliance fridge --seed 1` — the real run. **Record the runtime.** That single number tells you how many runs fit in your remaining days.
6. If it looks right, launch seeds 2 and 3 in the background and sleep.

**Do not** write the introduction, polish the abstract, or run a literature search while the pipeline is unstable. The only useful parallel work is collecting and verifying references into BibTeX.

# §4 — WHEN THINGS GO WRONG

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss flat from step 1 | Targets misaligned with windows | Check `y[i] = appliance[i+299]`, the midpoint |
| Loss = NaN | LR too high, or unnormalised targets | Confirm z-scoring applied to `y` too |
| GPU util < 50% | Data loader starving the GPU | Confirm `.npy` memmap, raise `num_workers` |
| CUDA OOM | Batch too large for 4 GB | batch 128 → 64. **Never shorten the 599 window** |
| F1 = 0 | Threshold above the appliance's max power | Print the target distribution and re-check |
| Delta assertion fails | Residual load being scaled, or wrong target used | Re-read protocol rules 9, 10, 11 |
| Runtime > 90 min/model | Loader bottleneck, or no mixed precision | Check `nvidia-smi` during training |

**Never let the agent "fix" a failing assertion by loosening the tolerance or deleting the check.** If the delta assertion fails, the injector is wrong. That check is the only thing standing between you and a paper full of silently corrupted voltage results.
