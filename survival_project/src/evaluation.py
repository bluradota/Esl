import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import resample
from sksurv.metrics import concordance_index_censored, brier_score, integrated_brier_score, cumulative_dynamic_auc
from sklearn.model_selection import KFold, cross_val_score

def get_c_index(actual_events, actual_times, predicted_risks):
    """Computes the concordance index for censored data.
    
    Larger predicted_risk values indicate shorter survival time.
    """
    result = concordance_index_censored(actual_events.astype(bool), actual_times, predicted_risks)
    return float(result[0])

def compute_brier_metrics(model, train_y, test_x, test_y, times=None):
    """Computes time-dependent Brier scores and the Integrated Brier Score (IBS).
    
    For models that do not natively output survival curves (like SVM), 
    we fall back or calibrate, but here we assume the model has predict_survival_function.
    """
    if times is None:
        # Determine times from 10th to 90th percentile of test times
        test_times = np.array([t for _, t in test_y])
        times = np.percentile(test_times, np.linspace(10, 90, 20))
        
    try:
        # Get predicted survival curves
        survival_funcs = model.predict_survival_function(test_x)
        # Evaluate each survival function at the grid times
        preds = np.row_stack([fn(times) for fn in survival_funcs])
        
        times_out, scores = brier_score(train_y, test_y, preds, times)
        ibs = integrated_brier_score(train_y, test_y, preds, times)
        return times_out, scores, float(ibs)
    except Exception as e:
        print(f"Brier score calculation failed: {e}")
        return None, None, np.nan

def compute_auc_metrics(train_y, test_y, predicted_risks, times=None):
    """Computes cumulative dynamic AUC over time and returns the mean AUC."""
    test_times = np.array([t for _, t in test_y])
    
    if times is None:
        # Times must be strictly inside the range of observed test times
        times = np.percentile(test_times, np.linspace(10, 90, 20))
        
    # Filter times to ensure they are within the range of test set times
    min_time = test_times[test_times > 0].min()
    max_time = test_times.max()
    valid_times = [t for t in times if min_time < t < max_time]
    
    if len(valid_times) < 2:
        # Fallback to a tighter percentile range
        valid_times = np.percentile(test_times, np.linspace(20, 80, 10))
        
    try:
        times_out, auc_scores = cumulative_dynamic_auc(train_y, test_y, predicted_risks, valid_times)
        mean_auc = np.mean(auc_scores)
        return times_out, auc_scores, float(mean_auc)
    except Exception as e:
        print(f"AUC calculation failed: {e}")
        return None, None, np.nan

def run_cross_validation(model, X, y, cv=5):
    """Runs cross validation and returns Concordance Index scores."""
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    scores = []
    
    for train_idx, val_idx in kf.split(X):
        # Handle pandas and numpy array indexing
        if isinstance(X, pd.DataFrame):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        else:
            X_train, X_val = X[train_idx], X[val_idx]
            
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Fit model on fold train
        model.fit(X_train, y_train)
        
        # Evaluate on fold val
        risks = model.predict(X_val)
        c_index = get_c_index(y_val['Status'], y_val['Survival_in_days'], risks)
        scores.append(c_index)
        
    return np.array(scores)

def compute_learning_curve(model_class, X_train, y_train, X_val, y_val, train_sizes=None, model_args=None):
    """Computes train and validation C-index for different training set sizes."""
    if train_sizes is None:
        train_sizes = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        
    if model_args is None:
        model_args = {}
        
    train_cindexes = []
    val_cindexes = []
    
    n_samples = len(X_train)
    
    for size in train_sizes:
        subset_size = int(size * n_samples)
        if subset_size < 10:
            continue
            
        # Sample training data indices
        np.random.seed(42)
        indices = np.random.choice(n_samples, size=subset_size, replace=False)
        
        if isinstance(X_train, pd.DataFrame):
            X_sub = X_train.iloc[indices]
        else:
            X_sub = X_train[indices]
        y_sub = y_train[indices]
        
        # Fit model
        model = model_class(**model_args)
        model.fit(X_sub, y_sub)
        
        # Train C-index
        train_risks = model.predict(X_sub)
        train_c = get_c_index(y_sub['Status'], y_sub['Survival_in_days'], train_risks)
        train_cindexes.append(train_c)
        
        # Validation C-index
        val_risks = model.predict(X_val)
        val_c = get_c_index(y_val['Status'], y_val['Survival_in_days'], val_risks)
        val_cindexes.append(val_c)
        
        print(f"Size: {size:.1f} ({subset_size} samples) -> Train C-Index: {train_c:.4f}, Val C-Index: {val_c:.4f}")
        
    return train_sizes, train_cindexes, val_cindexes

def bootstrap_c_index(model, X_test, y_test, n_iterations=1000, random_state=42):
    """Computes 95% bootstrap confidence intervals for the C-index on the test set."""
    print(f"Running bootstrap validation for C-Index ({n_iterations} iterations)...")
    np.random.seed(random_state)
    
    # Pre-generate predictions to speed up bootstrapping
    if hasattr(model, 'predict_risk'):
        pred_risks = model.predict_risk(X_test)
    else:
        pred_risks = model.predict(X_test)
    n_samples = len(y_test)
    
    boot_scores = []
    for _ in range(n_iterations):
        boot_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        boot_y = y_test[boot_indices]
        boot_pred = pred_risks[boot_indices]
        
        try:
            c_index = get_c_index(boot_y['Status'], boot_y['Survival_in_days'], boot_pred)
            boot_scores.append(c_index)
        except Exception:
            # Skip invalid bootstrap samples (e.g. no events)
            continue
            
    lower = np.percentile(boot_scores, 2.5)
    upper = np.percentile(boot_scores, 97.5)
    mean_val = np.mean(boot_scores)
    
    return mean_val, lower, upper

def plot_learning_curve(train_sizes, train_scores, val_scores, title="Learning Curve", save_path=None):
    """Plots and saves the learning curve of C-index vs training size."""
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_scores, 'o-', color='r', label='Training C-Index')
    plt.plot(train_sizes, val_scores, 'o-', color='g', label='Validation C-Index')
    plt.title(title)
    plt.xlabel('Fraction of Training Data')
    plt.ylabel('Concordance Index')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Learning curve plot saved to {save_path}")
    plt.show()
    plt.close()
