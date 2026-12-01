# Retrain the model whenever you change the dataset or settings in config.py
Set-Location $PSScriptRoot
.\venv\Scripts\python.exe -m ml.train
