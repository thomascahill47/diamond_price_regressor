================================================================================
  DIAMONDS PROJECT - README
  CSCI 484 | diamonds_project/
================================================================================

PROJECT STRUCTURE
-----------------
diamonds_project/
  code/                        <-- All scripts + wrangled dataset live here
    diamonds/                  <-- Raw original dataset
     diamonds.csv
    diamonds_wrangled.csv      <-- Cleaned/wrangled dataset (used by most scripts)
    eda_diamonds.py
    wrangle_diamonds.py
    linear_regression_baseline.py
    rfr_model.py
    rfr_model_raw.py
    rfr_sweep.py
    rfr_raw_sweep.py
  results/                     <-- All script outputs are saved here automatically
    eda_results_diamonds/
    linear_regression_results_.../
    rfr_results_.../
    rfr_phase2_results_.../
    ...
  presentation/
  report/


--------------------------------------------------------------------------------
HOW TO RUN EACH SCRIPT
--------------------------------------------------------------------------------
NOTE: Run all commands from inside the code/ folder.
      Open a terminal, then:   cd path\to\diamonds_project\code

--------------------------------------------------------------------------------
1. WRANGLE (run first if starting from scratch)
--------------------------------------------------------------------------------
   python wrangle_diamonds.py diamonds/diamonds.csv

   Input  : diamonds/diamonds.csv
   Output : diamonds_wrangled.csv (created in code/)

--------------------------------------------------------------------------------
2. EDA (Exploratory Data Analysis)
--------------------------------------------------------------------------------
   python eda_diamonds.py diamonds/diamonds.csv

   Input  : diamonds.csv
   Output : results/eda_results_diamonds/

--------------------------------------------------------------------------------
3. LINEAR REGRESSION BASELINE
--------------------------------------------------------------------------------
   python linear_regression_baseline.py diamonds/diamonds.csv

   Input  : diamonds.csv
   Output : results/linear_regression_results_<timestamp>/

--------------------------------------------------------------------------------
4. RANDOM FOREST - WRANGLED DATA (Phase 1 Baseline)
--------------------------------------------------------------------------------
   python rfr_model.py diamonds_wrangled.csv

   Input  : diamonds_wrangled.csv
   Output : results/rfr_results_<timestamp>/
            - 01_val_predicted_vs_actual.png
            - 02_val_residuals.png
            - 03_val_and_test_predicted_vs_actual.png
            - 04_feature_importance.png
            - 05_residuals_vs_predicted.png
            - metrics_summary.txt
            - run_config.txt

--------------------------------------------------------------------------------
5. RANDOM FOREST - RAW DATA
--------------------------------------------------------------------------------
   python rfr_model_raw.py diamonds/diamonds.csv

   Input  : diamonds/diamonds.csv  (raw dataset)
   Output : results/rfr_results_raw_<timestamp>/

--------------------------------------------------------------------------------
6. RFR HYPERPARAMETER SWEEP - WRANGLED DATA (Phase 2)
--------------------------------------------------------------------------------
   python rfr_sweep.py diamonds_wrangled.csv

   Input  : diamonds_wrangled.csv
   Output : results/rfr_phase2_results_<timestamp>/

--------------------------------------------------------------------------------
7. RFR HYPERPARAMETER SWEEP - RAW DATA (Phase 2)
--------------------------------------------------------------------------------
   python rfr_raw_sweep.py diamonds/diamonds.csv

   Input  : diamonds/diamonds.csv  (raw dataset)
   Output : results/rfr_phase2_results_raw_<timestamp>/


--------------------------------------------------------------------------------
DEPENDENCIES
--------------------------------------------------------------------------------
   pip install scikit-learn pandas numpy matplotlib tqdm

================================================================================