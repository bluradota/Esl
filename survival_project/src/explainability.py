import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from lifelines import KaplanMeierFitter

def generate_cox_interpretation_table(cph_model):
    """Generates a readable DataFrame summarizing Cox model coefficients and interpretations.
    
    Includes Hazard Ratios (HR), 95% Confidence Intervals, P-values, and interpretation strings.
    """
    summary = cph_model.summary
    hr_table = []
    
    for cov, row in summary.iterrows():
        coef = row['coef']
        hr = row['exp(coef)']
        lower_ci = row['exp(coef) lower 95%']
        upper_ci = row['exp(coef) upper 95%']
        p_val = row['p']
        
        # Build interpretation string
        change = (hr - 1.0) * 100
        if change > 0:
            interpretation = f"Each additional unit increases risk by {change:.1f}% (HR = {hr:.3f})"
        else:
            interpretation = f"Each additional unit decreases risk by {abs(change):.1f}% (HR = {hr:.3f})"
            
        hr_table.append({
            'Covariate': cov,
            'Coefficient': float(coef),
            'Hazard Ratio (HR)': float(hr),
            '95% CI Lower': float(lower_ci),
            '95% CI Upper': float(upper_ci),
            'P-Value': float(p_val),
            'Interpretation': interpretation
        })
        
    return pd.DataFrame(hr_table)


def plot_cox_partial_effects(cph_model, cov_name, values, title="Cox Model Partial Effects", save_path=None):
    """Plots survival curves for different values of a covariate, holding others at median."""
    plt.figure(figsize=(8, 5))
    fig = cph_model.plot_partial_effects_on_outcome(
        covariates=cov_name,
        values=values,
        cmap='viridis'
    )
    plt.title(f"{title} - Varying {cov_name}")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()


def plot_lasso_coefficient_paths(alphas, coefs_path, feature_names, optimal_alpha=None, save_path=None):
    """Plots LASSO coefficient paths as a function of log(alpha)."""
    plt.figure(figsize=(10, 6))
    
    # Transpose coefs_path to have shape (n_features, n_alphas)
    coefs_arr = np.array(coefs_path).T
    
    log_alphas = np.log10(alphas)
    
    for i, name in enumerate(feature_names):
        plt.plot(log_alphas, coefs_arr[i], label=name, lw=2)
        
    if optimal_alpha is not None:
        plt.axvline(np.log10(optimal_alpha), color='red', linestyle='--', label=f'Optimal log(alpha)={np.log10(optimal_alpha):.2f}')
        
    plt.title("LASSO Cox Coefficient Paths vs Regularization (log(alpha))")
    plt.xlabel("log10(alpha)")
    plt.ylabel("Coefficients")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()


def plot_shap_for_rsf(rsf_wrapper, X_train_scaled, save_path_prefix=None):
    """Generates and saves SHAP global beeswarm and bar summary plots for the Random Survival Forest."""
    # Use a sample of 200 training instances for speed
    np.random.seed(42)
    sample_indices = np.random.choice(X_train_scaled.shape[0], size=200, replace=False)
    X_sample = X_train_scaled.iloc[sample_indices]
    
    # Build explainer using predict function (risk score)
    background_data = shap.sample(X_train_scaled, 50)
    explainer = shap.Explainer(rsf_wrapper.predict_risk, background_data)
    shap_values = explainer(X_sample)
    
    # Global beeswarm plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Importance (Beeswarm) - Random Survival Forest Risk")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_beeswarm.png")
    plt.show()
    plt.close()
    
    # Global bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Bar) - Random Survival Forest Risk")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_bar.png")
    plt.show()
    plt.close()
    
    return explainer, X_sample


def plot_local_shap_waterfall(explainer, X_sample, idx_list, patient_labels, save_path_prefix=None):
    """Plots local SHAP waterfall plots for specific patients."""
    for idx, label in zip(idx_list, patient_labels):
        single_row = X_sample.iloc[[idx]]
        shap_values_single = explainer(single_row)
        
        plt.figure(figsize=(10, 5))
        # Explanation object
        explanation = shap.Explanation(
            values=shap_values_single.values[0],
            base_values=shap_values_single.base_values[0],
            data=single_row.iloc[0].values,
            feature_names=X_sample.columns.tolist()
        )
        shap.plots.waterfall(explanation, show=False)
        plt.title(f"SHAP Waterfall Explanation: {label}", pad=20)
        plt.tight_layout()
        if save_path_prefix:
            plt.savefig(f"{save_path_prefix}_{label.replace(' ', '_').lower()}.png")
        plt.show()
        plt.close()


def plot_patient_survival_comparison(patient_indices, X_test_scaled, test_df, cph_model, rsf_model, save_path=None):
    """Plots individual predicted survival curves for selected patients across KM, Cox, and RSF.
    
    Shows where models agree or disagree on patient-specific prognoses.
    """
    fig, axes = plt.subplots(len(patient_indices), 1, figsize=(10, 4 * len(patient_indices)), sharex=True)
    if len(patient_indices) == 1:
        axes = [axes]
        
    # Get baseline KM curve
    kmf = KaplanMeierFitter()
    kmf.fit(test_df['time'], test_df['cens'])
    
    # Get RSF times
    rsf_times = rsf_model.model.unique_times_
    
    for i, idx in enumerate(patient_indices):
        ax = axes[i]
        
        # Get patient features
        row_scaled = X_test_scaled.iloc[[idx]]
        row_raw = test_df.iloc[[idx]]
        
        # 1. KM Overall Baseline
        ax.plot(kmf.survival_function_.index, kmf.survival_function_['KM_estimate'], 
                label='KM Overall Baseline', color='gray', linestyle='--')
        
        # 2. Cox PH Prediction
        # Need to query cph with unscaled features if cph was trained on unscaled df
        # We assume cph is trained on raw train_df
        cox_curve = cph_model.predict_survival_function(row_raw)
        ax.plot(cox_curve.index, cox_curve.iloc[:, 0].values, label='Cox PH Prediction', color='blue', lw=2)
        
        # 3. RSF Prediction
        rsf_funcs = rsf_model.predict_survival_function(row_scaled)
        rsf_curve = rsf_funcs[0](rsf_times)
        ax.plot(rsf_times, rsf_curve, label='Random Survival Forest', color='green', lw=2)
        
        ax.set_title(f"Patient Index {idx} Survival Probabilities (Age: {int(row_raw['age'].values[0])}, Nodes: {int(row_raw['pnodes'].values[0])})")
        ax.set_ylabel("Survival Probability")
        ax.grid(True)
        ax.legend()
        
    axes[-1].set_xlabel("Time (days)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()


def plot_calibration_quartiles(y_test, predicted_risks, save_path=None):
    """Bins patients by predicted risk quartile and plots observed KM curves.
    
    Tests if risk predictions align with actual survival profiles.
    """
    df_cal = pd.DataFrame({
        'time': y_test['Survival_in_days'],
        'cens': y_test['Status'].astype(int),
        'risk': predicted_risks
    })
    
    # Categorize into quartiles
    df_cal['Quartile'] = pd.qcut(df_cal['risk'], q=4, labels=['Q1 (Low Risk)', 'Q2 (Medium-Low)', 'Q3 (Medium-High)', 'Q4 (High Risk)'])
    
    plt.figure(figsize=(9, 6))
    colors = ['green', 'blue', 'orange', 'red']
    
    for i, quartile in enumerate(df_cal['Quartile'].unique().categories):
        subset = df_cal[df_cal['Quartile'] == quartile]
        kmf = KaplanMeierFitter()
        kmf.fit(subset['time'], subset['cens'], label=f"{quartile} (N={len(subset)})")
        kmf.plot_survival_function(color=colors[i], ci_show=True)
        
    plt.title("Survival Model Risk Calibration: Observed KM Curves by Predicted Risk Quartile")
    plt.xlabel("Time (days)")
    plt.ylabel("Probability of Recurrence-Free Survival")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()


def plot_spline_non_linear_relationship(cph_spline, feature_name='pnodes', save_path=None):
    """Plots predicted hazard as a smooth non-linear function of a covariate using splines."""
    # Create grid values for the target covariate while holding others constant
    # We query the training features to find the median values of other covariates
    # cph_spline is the fitted lifelines Cox model with splines
    summary = cph_spline.summary
    print("Fitted Spline Model Summary:")
    print(summary.loc[summary.index.str.contains(feature_name)])
    
    # Prepare dummy data for partial hazard plots
    # cph_spline automatically handles formula terms. We can plot partial hazard values.
    # To plot the spline fit, we can call plot_partial_effects_on_outcome or custom prediction
    # Let's use a custom grid to plot log-hazard
    # We can plot this directly in the notebook using cph_spline.plot_partial_effects_on_outcome
    pass
