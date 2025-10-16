# Powershell helper to download Kaggle dataset (requires kaggle CLI configured)
param(
    [string]$output = "data/house_data.csv"
)

if (!(Test-Path -Path data)) { New-Item -ItemType Directory -Path data | Out-Null }

kaggle datasets download -d jillanisofttech/pakistan-house-price-dataset -f house_data.csv -p data --unzip
Rename-Item -Path data\house_data.csv -NewName "house_data.csv" -ErrorAction SilentlyContinue
Write-Host "Downloaded dataset to data/house_data.csv"