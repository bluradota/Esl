import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, WeibullFitter, ExponentialFitter, LogNormalFitter, LogLogisticFitter, CoxPHFitter
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.svm import FastKernelSurvivalSVM

def fit_km_estimator(df, time_col='time', event_col='cens', entry_col=None):
    """Fits the standard Kaplan-Meier Estimator on overall data."""
    kmf = KaplanMeierFitter()
    entry = df[entry_col] if entry_col is not None else None
    kmf.fit(durations=df[time_col], event_observed=df[event_col], entry=entry)
    return kmf

def fit_parametric_models(df, time_col='time', event_col='cens'):
    """Fits and returns Weibull, Exponential, Log-Normal, and Log-Logistic parametric models."""
    results = {}
    
    # 1. Weibull
    wf = WeibullFitter()
    wf.fit(durations=df[time_col], event_observed=df[event_col])
    results['Weibull'] = wf
    
    # 2. Exponential
    ef = ExponentialFitter()
    ef.fit(durations=df[time_col], event_observed=df[event_col])
    results['Exponential'] = ef
    
    # 3. Log-Normal
    lnf = LogNormalFitter()
    lnf.fit(durations=df[time_col], event_observed=df[event_col])
    results['LogNormal'] = lnf
    
    # 4. Log-Logistic
    llf = LogLogisticFitter()
    llf.fit(durations=df[time_col], event_observed=df[event_col])
    results['LogLogistic'] = llf
    
    return results

class CoxPHWrapper:
    """Wrapper around lifelines CoxPHFitter for convenience."""
    def __init__(self, formula=None, penalizer=0.0):
        self.formula = formula
        self.penalizer = penalizer
        self.model = CoxPHFitter(penalizer=self.penalizer)
        
    def fit(self, df, time_col='time', event_col='cens'):
        if self.formula:
            # Fit using formula interface (e.g. for splines bs(age, df=3))
            self.model.fit(df, duration_col=time_col, event_col=event_col, formula=self.formula)
        else:
            # Fit with all columns other than time and event
            self.model.fit(df, duration_col=time_col, event_col=event_col)
        return self

    def predict_survival_function(self, X_new, times=None):
        return self.model.predict_survival_function(X_new, times=times)
        
    def predict_risk(self, X_new):
        """Predicts partial hazard (risk score)."""
        return self.model.predict_partial_hazard(X_new)

class sksurvModelWrapper:
    """Helper to wrap scikit-survival models and provide predictions in a unified interface."""
    def __init__(self, model_type='rsf', **kwargs):
        self.model_type = model_type
        self.kwargs = kwargs
        self.model = None
        
        # Instantiate correct model
        if self.model_type == 'lasso_cox':
            self.model = CoxnetSurvivalAnalysis(l1_ratio=1.0, **kwargs)
        elif self.model_type == 'ridge_cox':
            self.model = CoxnetSurvivalAnalysis(l1_ratio=0.0, **kwargs)
        elif self.model_type == 'elastic_cox':
            self.model = CoxnetSurvivalAnalysis(l1_ratio=0.5, **kwargs)
        elif self.model_type == 'rsf':
            # Default: n_estimators=100, min_samples_leaf=10
            n_est = kwargs.pop('n_estimators', 100)
            min_leaf = kwargs.pop('min_samples_leaf', 10)
            self.model = RandomSurvivalForest(
                n_estimators=n_est,
                min_samples_leaf=min_leaf,
                random_state=42,
                **kwargs
            )
        elif self.model_type == 'gb_survival':
            n_est = kwargs.pop('n_estimators', 100)
            lr = kwargs.pop('learning_rate', 0.05)
            self.model = GradientBoostingSurvivalAnalysis(
                n_estimators=n_est,
                learning_rate=lr,
                random_state=42,
                **kwargs
            )
        elif self.model_type == 'survival_svm':
            alpha = kwargs.pop('alpha', 1.0)
            self.model = FastKernelSurvivalSVM(
                alpha=alpha,
                kernel="rbf",
                random_state=42,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_risk(self, X):
        """Predicts risk score (larger values indicate shorter survival time)."""
        return self.model.predict(X)

    def predict_survival_function(self, X):
        """Predicts survival curves for each sample in X.
        
        Returns an array of StepFunction objects or functions representing survival curves.
        (Only works for models that support it: Coxnet, RSF, GradientBoosting).
        """
        if hasattr(self.model, 'predict_survival_function'):
            return self.model.predict_survival_function(X)
        else:
            raise NotImplementedError(f"Model {self.model_type} does not support predicting survival function.")
