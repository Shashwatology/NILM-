$ErrorActionPreference = "Stop"

Write-Host "Starting Seed 1 Training"
.\.venv\Scripts\python.exe train.py --appliance kettle --seed 1 --num-workers 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Copying log for Seed 1"
Copy-Item checkpoints\training_log.csv results\kettle_clean_seed1_training_log.csv -Force

Write-Host "Evaluating Seed 1"
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints\kettle_seed1_clean_best.pt --on-threshold 2000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Starting Seed 2 Training"
.\.venv\Scripts\python.exe train.py --appliance kettle --seed 2 --num-workers 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Copying log for Seed 2"
Copy-Item checkpoints\training_log.csv results\kettle_clean_seed2_training_log.csv -Force

Write-Host "Evaluating Seed 2"
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints\kettle_seed2_clean_best.pt --on-threshold 2000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Starting Seed 3 Training"
.\.venv\Scripts\python.exe train.py --appliance kettle --seed 3 --num-workers 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Copying log for Seed 3"
Copy-Item checkpoints\training_log.csv results\kettle_clean_seed3_training_log.csv -Force

Write-Host "Evaluating Seed 3"
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints\kettle_seed3_clean_best.pt --on-threshold 2000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "All seeds completed successfully."
