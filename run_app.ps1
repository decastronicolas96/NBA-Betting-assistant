# Change to the script directory
Set-Location $PSScriptRoot

# Activate virtual environment if it exists
if (Test-Path "venv\Scripts\Activate.ps1") {
    & "venv\Scripts\Activate.ps1"
} elseif (Test-Path "..\venv\Scripts\Activate.ps1") {
    & "..\venv\Scripts\Activate.ps1"
} elseif (Test-Path "..\..\venv\Scripts\Activate.ps1") {
    & "..\..\venv\Scripts\Activate.ps1"
}

# Run Streamlit app
streamlit run app.py
