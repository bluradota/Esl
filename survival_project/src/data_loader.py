import os
import numpy as np
import pandas as pd
from pathlib import Path
from lifelines.datasets import load_gbsg2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def load_and_preprocess_data():
    """Loads GBSG2 breast cancer dataset and preprocesses the covariates."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load from lifelines
    df = load_gbsg2()
    print(f"Loaded GBSG2 raw dataset: {df.shape}")
    
    # Save a raw copy to data directory for completeness
    raw_data_path = DATA_DIR / "gbsg2_raw.csv"
    if not raw_data_path.exists():
        df.to_csv(raw_data_path, index=False)
        print(f"Saved raw data to {raw_data_path}")
        
    processed_df = df.copy()
    
    # Preprocess categorical features:
    # 1. horTh (Hormonal therapy): "yes" -> 1, "no" -> 0
    if processed_df['horTh'].dtype == object or isinstance(processed_df['horTh'].iloc[0], str):
        processed_df['horTh'] = processed_df['horTh'].map({'yes': 1, 'no': 0})
    
    # 2. menostat (Menopausal status): "Post" -> 1, "Pre" -> 0
    if processed_df['menostat'].dtype == object or isinstance(processed_df['menostat'].iloc[0], str):
        processed_df['menostat'] = processed_df['menostat'].map({'Post': 1, 'Pre': 0})
        
    # 3. tgrade (Tumor grade): "I" -> 1, "II" -> 2, "III" -> 3 (or already numeric)
    # GBSG2 tgrade is categorical with values "I", "II", "III"
    if processed_df['tgrade'].dtype == object or isinstance(processed_df['tgrade'].iloc[0], str):
        processed_df['tgrade'] = processed_df['tgrade'].map({'I': 1, 'II': 2, 'III': 3})
        
    # Fill any NaNs just in case (GBSG2 usually has no missing values)
    processed_df = processed_df.dropna()
    print(f"Preprocessed dataset size: {processed_df.shape}")
    
    return processed_df

def get_train_test_splits(df, test_size=0.3, random_state=42):
    """Splits preprocessed GBSG2 data into 70/30 train/test sets stratified by event indicator cens.
    
    Fits StandardScaler on the training covariates and transforms the test covariates.
    Returns:
    - X_train_scaled, X_test_scaled: Standardized feature DataFrames
    - y_train_struct, y_test_struct: Structured target arrays for scikit-survival
    - train_df, test_df: complete unscaled DataFrames for lifelines compatibility
    """
    # Features & Targets
    covariates = ['age', 'tsize', 'tgrade', 'pnodes', 'progrec', 'estrec', 'horTh', 'menostat']
    X = df[covariates]
    
    # Stratify by 'cens' (event indicator)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['cens'],
        random_state=random_state
    )
    
    X_train_raw = train_df[covariates]
    X_test_raw = test_df[covariates]
    
    # Standardize continuous features
    scaler = StandardScaler()
    # Fit ONLY on train to avoid data leakage
    X_train_scaled_arr = scaler.fit_transform(X_train_raw)
    X_test_scaled_arr = scaler.transform(X_test_raw)
    
    # Re-create DataFrames to retain column names
    X_train_scaled = pd.DataFrame(X_train_scaled_arr, columns=covariates, index=train_df.index)
    X_test_scaled = pd.DataFrame(X_test_scaled_arr, columns=covariates, index=test_df.index)
    
    # Prepare structured targets for scikit-survival
    # Format: list of (event_indicator, survival_time)
    y_train_struct = np.array(
        list(zip(train_df['cens'].astype(bool), train_df['time'])),
        dtype=[('Status', '?'), ('Survival_in_days', '<f8')]
    )
    y_test_struct = np.array(
        list(zip(test_df['cens'].astype(bool), test_df['time'])),
        dtype=[('Status', '?'), ('Survival_in_days', '<f8')]
    )
    
    print(f"Train size: {train_df.shape[0]}, Test size: {test_df.shape[0]}")
    print(f"Train events: {train_df['cens'].sum()} ({train_df['cens'].mean():.1%})")
    print(f"Test events: {test_df['cens'].sum()} ({test_df['cens'].mean():.1%})")
    
    return X_train_scaled, X_test_scaled, y_train_struct, y_test_struct, train_df, test_df

if __name__ == "__main__":
    df = load_and_preprocess_data()
    X_tr, X_te, y_tr, y_te, tr, te = get_train_test_splits(df)
