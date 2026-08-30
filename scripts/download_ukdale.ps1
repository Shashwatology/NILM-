$url = "http://data.ukedc.rl.ac.uk/simplebrowse/edc/efficiency/residential/EnergyConsumption/Domestic/UK-DALE-2017/UK-DALE-FULL-disaggregated/ukdale.zip"
$outfile = "C:\Users\BLACK MAMBA\Downloads\NILM\data\ukdale.zip"
$success = $false

# Ensure data directory exists
if (-not (Test-Path "C:\Users\BLACK MAMBA\Downloads\NILM\data")) {
    New-Item -ItemType Directory -Path "C:\Users\BLACK MAMBA\Downloads\NILM\data" | Out-Null
}

while (-not $success) {
    if (Test-Path $outfile) { Remove-Item $outfile -Force }
    Write-Output "Starting download of UK-DALE..."
    try {
        # Using curl.exe with retries for connection issues, but we restart if the file drops
        curl.exe --retry 5 --retry-connrefused -L -o $outfile $url
        if ($LASTEXITCODE -eq 0) {
            $success = $true
            Write-Output "Download completed successfully."
        } else {
            Write-Output "Download failed with exit code $LASTEXITCODE. Retrying in 10 seconds..."
            Start-Sleep -Seconds 10
        }
    } catch {
        Write-Output "Exception occurred. Retrying in 10 seconds..."
        Start-Sleep -Seconds 10
    }
}
