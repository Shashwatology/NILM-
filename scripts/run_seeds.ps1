$ErrorActionPreference = "Stop"

Write-Host "Starting Seed 2 Training"
.\.venv\Scripts\python.exe train.py --appliance fridge --seed 2 --num-workers 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Copying log for Seed 2"
Copy-Item checkpoints\training_log.csv results\fridge_clean_seed2_training_log.csv -Force

Write-Host "Evaluating Seed 2"
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints\fridge_seed2_clean_best.pt --on-threshold 50
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Starting Seed 3 Training"
.\.venv\Scripts\python.exe train.py --appliance fridge --seed 3 --num-workers 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Copying log for Seed 3"
Copy-Item checkpoints\training_log.csv results\fridge_clean_seed3_training_log.csv -Force

Write-Host "Evaluating Seed 3"
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints\fridge_seed3_clean_best.pt --on-threshold 50
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "All seeds completed successfully."
