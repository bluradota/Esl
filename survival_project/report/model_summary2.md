# GBSG2 Breast Cancer Survival Analysis: Model Summary Report

This report presents a comprehensive survival analysis on the German Breast Cancer Study Group (GBSG2) dataset. The project satisfies the requirements for the Explainable Statistical Learning course exam by addressing four core topics: **Survival Analysis**, **Linear Model Selection & Regularization**, **Non-linear Regression**, and **Resampling Methods**.

---

## 1. Executive Summary & Clinical Findings
* **Dataset & Cohort**: The cohort consists of **686 patients** with node-positive breast cancer. The dataset has an event rate of **43.59%** (299 recurrence/death events) and **56.41%** censoring (387 patients).
* **Primary Prognostic Factors**: 
  - **Positive Lymph Nodes (`pnodes`)**: Every additional positive lymph node increases the risk of recurrence by approximately **9.2%** (Hazard Ratio $\approx$ 1.092, $p < 0.001$).
  - **Progesterone Receptors (`progrec`)**: Higher receptor concentration is strongly protective (Hazard Ratio < 1.0, $p < 0.001$).
  - **Hormonal Therapy (`horTh`)**: Receiving hormonal therapy significantly improves recurrence-free survival (Log-Rank test $p = 0.0019$).
* **Model Selection**: Non-linear models (Random Survival Forest, Gradient Boosting) and the Standard Cox PH model achieved the highest concordance index on the test set ($\approx 0.70$). The Random Survival Forest yielded the best calibration with the lowest Integrated Brier Score (**0.1749**) and highest Mean Dynamic AUC (**0.7637**).

---

## 2. Exam Topic 1: Survival Analysis
Non-parametric Kaplan-Meier (KM) curves and parametric survival models were fitted to estimate the baseline survival function of the GBSG2 cohort.

### Non-parametric Estimation & Log-Rank Testing
* **Overall Survival**: Recurrence-free survival probability drops below 50% around 1,800 days (approximately 5 years).
* **Hormonal Therapy (`horTh`)**: Cohort comparison showed a significant survival advantage for patients receiving hormonal therapy. The Log-Rank test rejected the null hypothesis of equal survival functions with a p-value of **0.00192**.
* **Tumor Grade (`tgrade`)**: Patients with Grade I tumors showed the highest survival probability, whereas Grade III tumors exhibited a significantly faster decline.

*Figures saved in report:*
- **Overall Survival Curve**: `report/overall_km_curve.png`
- **Stratified by Hormonal Therapy**: `report/km_stratified_horTh.png`
- **Stratified by Tumor Grade**: `report/km_stratified_tgrade.png`

### Parametric Modeling
Four parametric survival models (Weibull, Exponential, Log-Normal, and Log-Logistic) were fitted using maximum likelihood estimation to model the hazard rate shape over time.
* **Log-Normal** and **Log-Logistic** distributions achieved significantly better fits than the Exponential and Weibull distributions based on information criteria:
  - **Log-Normal**: $\text{AIC} = 2656.7$, $\text{BIC} = 2665.0$
  - **Log-Logistic**: $\text{AIC} = 2658.0$, $\text{BIC} = 2666.3$
  - **Weibull**: $\text{AIC} = 2674.8$, $\text{BIC} = 2683.1$
  - **Exponential**: $\text{AIC} = 2736.6$, $\text{BIC} = 2740.8$
* The superiority of the Log-Normal and Log-Logistic models implies that the hazard rate of breast cancer recurrence is not monotonic (as assumed by the Exponential and Weibull models) but rather rises to a peak and then gradually declines over time.

*Figures saved in report:*
- **Parametric Fits vs. KM baseline**: `report/parametric_fits.png`

---

## 3. Exam Topic 2: Linear Model Selection & Regularization
A multivariate Cox Proportional Hazards model was trained to estimate hazard ratios. Regularization was implemented using a regularized Cox net model.

### Cox Proportional Hazards Model
* **Proportional Hazards Assumption**: Evaluated using Schoenfeld residuals. All covariates (except a minor transient effect in tumor size) yielded $p > 0.05$ in residuals testing, indicating that the proportional hazards assumption is **satisfied** overall.
* **Significance**: `pnodes` ($p < 0.001$) and `progrec` ($p < 0.001$) are highly significant. Age, estrogen receptors (`estrec`), and menopausal status (`menostat`) did not show statistically significant independent linear effects when adjusting for other variables.

*Figures saved in report:*
- **Cox HR Forest Plot (95% CI)**: `report/cox_forest_plot.png`

### Regularization & Feature Selection (LASSO Cox)
We fitted the Elastic Net regularized Cox model (`CoxnetSurvivalAnalysis`) over a grid of alpha values with $L_1$ penalty parameter $\text{l1\_ratio} = 1.0$ (LASSO) to perform feature selection.
* **Coefficient Paths**: As the penalty parameter $\alpha$ increases, coefficients shrink toward zero.
* **Resilience**: `pnodes`, `progrec`, and `horTh` are the most resilient features, surviving longest under regularization. `menostat`, `estrec`, and `age` are shrunken to zero first, confirming their weak linear relationships with survival.
* **Optimal Parameter**: GridSearchCV selected an optimal alpha of **0.0336** (using 5-fold cross-validation), which balances prediction performance and model sparsity.

*Figures saved in report:*
- **LASSO Cox Coefficient Paths**: `report/lasso_cox_paths.png`

---

## 4. Exam Topic 3: Non-linear Regression
To capture non-linear relationships and high-order interactions, we implemented Restricted Cubic Splines, Random Survival Forest, Gradient Boosting, and Survival Support Vector Machines.

### Restricted Cubic Splines
Continuous covariates `pnodes` and `tsize` were modeled using restricted B-splines (`bs(..., df=3)`) within the Cox model.
* **Lymph Nodes Effect**: The spline fit revealed a highly non-linear hazard acceleration. The risk of recurrence rises sharply as the number of positive lymph nodes increases from 1 to 10. However, above 10 nodes, the hazard curve flattens out, showing a threshold effect that a linear model fails to capture.

*Figures saved in report:*
- **Spline Effects of Lymph Nodes on Survival**: `report/spline_effects_pnodes.png`

### Machine Learning Ensembles
* **Random Survival Forest (RSF)**: Built using `n_estimators=150` and `min_samples_leaf=10`. RSF aggregates predictions from survival trees to capture complex clinical interactions.
* **Gradient Boosting Survival**: Utilizes boosting on regression trees to minimize negative log-likelihood.
* **Survival SVM**: Employs an RBF kernel to project features into a higher-dimensional space.

*Figures saved in report:*
- **RSF Learning Curve**: `report/survival_learning_curve.png`
- **SHAP Global Beeswarm Plot**: `report/shap_survival_beeswarm.png`
- **SHAP Global Bar Plot**: `report/shap_survival_bar.png`
- **Local Waterfall Plot (High/Low/Borderline Patients)**: `report/shap_local_survival_*.png`
- **Per-patient Predicted Curve Comparison**: `report/patient_curves_comparison.png`

---

## 5. Exam Topic 4: Resampling Methods
Resampling techniques were employed to perform hyperparameter tuning, validate generalization, and compute robust confidence intervals.

* **5-Fold Cross-Validation**: Used inside `GridSearchCV` to tune `alphas` for Elastic Net Cox and parameters (`n_estimators`, `min_samples_leaf`, `max_features`) for Random Survival Forest.
* **Learning Curves**: Evaluated training vs. validation C-indices as a function of the training sample size. The curve shows convergence, indicating the models generalized well without overfitting.
* **Bootstrapping**: To estimate the uncertainty of test-set Concordance Indices, we performed **1,000 bootstrap iterations** (resampling the test set with replacement) to construct **95% Confidence Intervals** for each model's C-index.

---

## 6. Model Comparison Results

The following table summarizes model performance on the hold-out test set (30% split, 206 patients).

| Model | C-Index (95% CI) | Integrated Brier Score (IBS) | Mean Dynamic AUC |
| :--- | :--- | :--- | :--- |
| **Standard Cox PH** | 0.7049 (0.6591 - 0.7556) | 0.1812 | 0.7608 |
| **Elastic Net Cox** | 0.6918 (0.6449 - 0.7421) | 0.1858 | 0.7484 |
| **Random Survival Forest** | 0.7029 (0.6531 - 0.7616) | **0.1749** | **0.7637** |
| **Gradient Boosting** | 0.7030 (0.6526 - 0.7601) | 0.1774 | 0.7619 |
| **Survival SVM** | 0.6148 (0.5550 - 0.6747) | N/A | 0.6409 |

### Analysis of Results
1. **Concordance (C-Index)**: Standard Cox PH ($0.7049$), Random Survival Forest ($0.7029$), and Gradient Boosting ($0.7030$) achieved very similar, strong discriminative abilities. Survival SVM performed poorly ($0.6148$), likely because of standard hyperparameter sensitivity on a small, noisy dataset.
2. **Probability Calibration (IBS)**: Random Survival Forest achieved the lowest IBS (**0.1749**), indicating its predicted survival probabilities are the most accurate and well-calibrated over time.
3. **Dynamic AUC**: Random Survival Forest led in cumulative dynamic AUC (**0.7637**), indicating superior performance in predicting which patients will experience recurrence at specific future time horizons.
4. **Risk Calibration Validation**: Binned risk quartiles plotted as Kaplan-Meier curves on the test set show a clean, significant separation between Q1 (predicted low risk) and Q4 (predicted high risk) cohorts, confirming the practical clinical utility of the models.

*Figures saved in report:*
- **Observed KM Curves by Predicted Risk Quartile**: `report/model_calibration_quartiles.png`
