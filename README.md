# Diabetes Risk Prediction

## How to reproduce the results

1. Install the requirements:

   ```
   pip install -r requirements.txt
   ```

2. Run `exploratory_analysis.ipynb` (exploratory analysis, results in `outputs/exploratory_analysis/`).
3. Run `AC_project.ipynb` (feature selection, reduction and classifier tuning, results in `outputs/feature_selection_reduction/`).
4. Run the final comparison on the test set:

   ```
   python compare_models.py
   ```

   The figures and tables are saved in `outputs/final_results/`.


## Generative AI Disclosure

Generative AI tools were used during the development of this project to support both programming and report writing. In the programming component, AI agents were used to optimize and automate implementations, review code, help identify bugs or errors, and suggest possible corrections. In the report, AI was used to improve grammar, clarity, phrasing, keep the report in line with its format and summarize our ideas. All ideas, methodological decisions, analyses, interpretations, and conclusions presented in this project were made by the authors. The authors reviewed and validated all AI-assisted outputs and take full responsibility for the final content