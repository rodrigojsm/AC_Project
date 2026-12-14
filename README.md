# Diabetes Risk Prediction

## How to reproduce the results

1. Install the requirements:

   ```
   pip install -r requirements.txt
   ```

2. Run `exploratory_analysis.ipynb` (exploratory analysis, results in `outputs/exploratory_analysis/`).
3. Run `AC_project.ipynb` (feature selection, reduction and classifier tuning, results in `outputs/feature_selection/`).
4. Run the final comparison on the test set:

   ```
   python compare_models.py
   ```

   The figures and tables are saved in `Final_Results/`.
