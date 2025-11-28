Setup and run instructions

1) Ensure Conda is installed and available in PowerShell (you can run `conda --version`).
2) From the project root open PowerShell and run:

```powershell
# Create environment and run notebook
./run_notebook.ps1
```

Notes and troubleshooting
- If `conda activate` fails, run `conda init powershell` then restart PowerShell.
- Creating the environment and installing TensorFlow may take several minutes and requires internet access.
- If you prefer to create the environment manually:
  - `conda env create -f environment.yml -n salary_env`
  - `conda activate salary_env`
  - `pip install -r requirements.txt`
  - `papermill "Salary.ipynb" "Salary_executed.ipynb" -f`
