import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.utils import resample
import matplotlib.pyplot as plt

def compute_rating_metrics(predictions, actuals):
    """Computes RMSE and MAE between predictions and actual ratings."""
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)
    return {'RMSE': float(rmse), 'MAE': float(mae)}

def compute_top_n_metrics(model, train_df, test_df, all_movie_ids, n_options=[5, 10, 20], classification_model=False, users_df=None, items_df=None):
    """Computes Precision@N, Recall@N, F1@N, NDCG@N, and Coverage for various N.
    
    This is implemented manually on the held-out test set.
    """
    # Group test items by user
    test_grouped = test_df.groupby('user_id')
    
    # Store results for each N
    metrics_by_n = {n: {'precisions': [], 'recalls': [], 'ndcgs': [], 'recommended_items': set()} for n in n_options}
    
    # Get all unique users in test set
    test_users = test_df['user_id'].unique()
    
    for user_id in test_users:
        user_test = test_grouped.get_group(user_id)
        # Liked items are those with rating >= 4 in test set
        liked_items = set(user_test[user_test['rating'] >= 4]['item_id'].values)
        
        # If user has no liked items in test set, skip this user for ranking metrics
        if len(liked_items) == 0:
            continue
            
        # Get recommendations
        if classification_model:
            recs = model.recommend(user_id, train_df, users_df, items_df, top_n=max(n_options))
        else:
            recs = model.recommend(user_id, train_df, top_n=max(n_options))
            
        rec_ids = [r['item_id'] for r in recs]
        
        for n in n_options:
            rec_n = rec_ids[:n]
            
            # Record recommended items for coverage
            metrics_by_n[n]['recommended_items'].update(rec_n)
            
            # Precision@N
            n_rel_in_rec = len(set(rec_n).intersection(liked_items))
            precision = n_rel_in_rec / n
            metrics_by_n[n]['precisions'].append(precision)
            
            # Recall@N
            recall = n_rel_in_rec / len(liked_items)
            metrics_by_n[n]['recalls'].append(recall)
            
            # NDCG@N
            dcg = 0.0
            for rank_idx, item_id in enumerate(rec_n):
                if item_id in liked_items:
                    dcg += 1.0 / np.log2(rank_idx + 2) # rank starts at 0, so rank+2 maps to rank 1 -> log2(2), rank 2 -> log2(3)
                    
            idcg = 0.0
            for rank_idx in range(min(n, len(liked_items))):
                idcg += 1.0 / np.log2(rank_idx + 2)
                
            ndcg = (dcg / idcg) if idcg > 0 else 0.0
            metrics_by_n[n]['ndcgs'].append(ndcg)
            
    # Final aggregation
    final_results = {}
    total_catalog_size = len(all_movie_ids)
    
    for n in n_options:
        avg_prec = np.mean(metrics_by_n[n]['precisions']) if metrics_by_n[n]['precisions'] else 0.0
        avg_rec = np.mean(metrics_by_n[n]['recalls']) if metrics_by_n[n]['recalls'] else 0.0
        
        if (avg_prec + avg_rec) > 0:
            f1 = 2 * (avg_prec * avg_rec) / (avg_prec + avg_rec)
        else:
            f1 = 0.0
            
        avg_ndcg = np.mean(metrics_by_n[n]['ndcgs']) if metrics_by_n[n]['ndcgs'] else 0.0
        coverage = len(metrics_by_n[n]['recommended_items']) / total_catalog_size
        
        final_results[f'Precision@{n}'] = float(avg_prec)
        final_results[f'Recall@{n}'] = float(avg_rec)
        final_results[f'F1@{n}'] = float(f1)
        final_results[f'NDCG@{n}'] = float(avg_ndcg)
        final_results[f'Coverage@{n}'] = float(coverage)
        
    return final_results


def compute_classification_metrics(y_true, y_pred_prob):
    """Computes classification report metrics: AUC, AP, and Confusion Matrix."""
    y_pred = (y_pred_prob >= 0.5).astype(int)
    
    auc = roc_auc_score(y_true, y_pred_prob)
    ap = average_precision_score(y_true, y_pred_prob)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'ROC-AUC': float(auc),
        'Average_Precision': float(ap),
        'Confusion_Matrix': cm
    }


def compute_learning_curve(model_class, train_df, items_df, test_df, train_sizes=None, model_args=None):
    """Computes train and validation RMSE for different sizes of training set to plot learning curves."""
    if train_sizes is None:
        train_sizes = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        
    if model_args is None:
        model_args = {}
        
    train_rmses = []
    val_rmses = []
    
    n_samples = len(train_df)
    
    for size in train_sizes:
        subset_size = int(size * n_samples)
        # Sample training data
        subset_train = train_df.sample(n=subset_size, random_state=42)
        
        # Instantiate and fit model
        model = model_class(**model_args)
        model.fit(subset_train, items_df)
        
        # Train predictions
        train_preds = [model.predict_rating(row['user_id'], row['item_id']) for _, row in subset_train.iterrows()]
        train_rmse = np.sqrt(mean_squared_error(subset_train['rating'].values, train_preds))
        train_rmses.append(train_rmse)
        
        # Validation predictions (using holdout test set as validation)
        val_preds = [model.predict_rating(row['user_id'], row['item_id']) for _, row in test_df.iterrows()]
        val_rmse = np.sqrt(mean_squared_error(test_df['rating'].values, val_preds))
        val_rmses.append(val_rmse)
        
        print(f"Size: {size:.1f} ({subset_size} samples) -> Train RMSE: {train_rmse:.4f}, Val RMSE: {val_rmse:.4f}")
        
    return train_sizes, train_rmses, val_rmses


def plot_learning_curve(train_sizes, train_rmses, val_rmses, title="Learning Curve", save_path=None):
    """Plots and saves the learning curve."""
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_rmses, 'o-', color='r', label='Training RMSE')
    plt.plot(train_sizes, val_rmses, 'o-', color='g', label='Validation RMSE')
    plt.title(title)
    plt.xlabel('Fraction of Training Data')
    plt.ylabel('RMSE')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Learning curve plot saved to {save_path}")
    plt.show()
    plt.close()


def bootstrap_confidence_intervals(model, train_df, test_df, all_movie_ids, n_iterations=1000, random_state=42, classification_model=False, users_df=None, items_df=None):
    """Computes 95% bootstrap confidence intervals for final test metrics.
    
    Resamples the test set 1000 times, computes the metrics, and takes the 2.5th and 97.5th percentiles.
    """
    print(f"Running bootstrap validation with {n_iterations} iterations...")
    np.random.seed(random_state)
    
    # Store list of results for each metric
    boot_rmse = []
    boot_mae = []
    boot_prec = []
    boot_rec = []
    boot_ndcg = []
    
    # Pre-generate predictions on the complete test set to speed up bootstrapping
    actuals = test_df['rating'].values
    if classification_model:
        # For classification, we use the probability of liked (rating >= 4)
        y_true = (actuals >= 4).astype(int)
        y_prob = model.predict_proba(test_df, users_df, items_df)
        preds = 1.0 + 4.0 * y_prob # Map back to 1-5 for regression metric computation
    else:
        preds = np.array([model.predict_rating(row['user_id'], row['item_id']) for _, row in test_df.iterrows()])
        
    n_samples = len(test_df)
    
    # For Top-N recommendations, we need user-level groupings
    test_users = test_df['user_id'].unique()
    n_users = len(test_users)
    
    # Pre-compute top-10 recommended movie IDs for each test user to avoid calling recommend() inside the loop
    print("Pre-computing Top-10 recommendations for all test users...")
    precomputed_recs = {}
    for user_id in test_users:
        if classification_model:
            recs = model.recommend(user_id, train_df, users_df, items_df, top_n=10)
        else:
            recs = model.recommend(user_id, train_df, top_n=10)
        precomputed_recs[user_id] = [r['item_id'] for r in recs]
    print("Pre-computation done.")
    
    # Cache user test data for fast access in bootstrap
    user_test_cache = {}
    for user_id in test_users:
        user_test = test_df[test_df['user_id'] == user_id]
        liked_items = set(user_test[user_test['rating'] >= 4]['item_id'].values)
        user_test_cache[user_id] = liked_items
        
    for i in range(n_iterations):
        if (i + 1) % 200 == 0:
            print(f"Bootstrap progress: {i + 1}/{n_iterations}")
            
        # 1. Bootstrap rating metrics (RMSE/MAE)
        boot_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        boot_y_true = actuals[boot_indices]
        boot_preds = preds[boot_indices]
        
        rmse = np.sqrt(mean_squared_error(boot_y_true, boot_preds))
        mae = mean_absolute_error(boot_y_true, boot_preds)
        boot_rmse.append(rmse)
        boot_mae.append(mae)
        
        # 2. Bootstrap Top-N metrics (Precision, Recall, NDCG)
        # Resample users with replacement
        boot_users = np.random.choice(test_users, size=n_users, replace=True)
        
        # We compute the metrics on this resampled set of users
        precisions_iter = []
        recalls_iter = []
        ndcgs_iter = []
        
        for user_id in boot_users:
            liked_items = user_test_cache[user_id]
            if len(liked_items) == 0:
                continue
                
            rec_ids = precomputed_recs[user_id]
            
            # Precision@10
            n_rel = len(set(rec_ids).intersection(liked_items))
            prec = n_rel / 10.0
            precisions_iter.append(prec)
            
            # Recall@10
            rec = n_rel / len(liked_items)
            recalls_iter.append(rec)
            
            # NDCG@10
            dcg = 0.0
            for rank_idx, item_id in enumerate(rec_ids):
                if item_id in liked_items:
                    dcg += 1.0 / np.log2(rank_idx + 2)
            idcg = sum(1.0 / np.log2(r + 2) for r in range(min(10, len(liked_items))))
            ndcg = (dcg / idcg) if idcg > 0 else 0.0
            ndcgs_iter.append(ndcg)
            
        boot_prec.append(np.mean(precisions_iter) if precisions_iter else 0.0)
        boot_rec.append(np.mean(recalls_iter) if recalls_iter else 0.0)
        boot_ndcg.append(np.mean(ndcgs_iter) if ndcgs_iter else 0.0)
        
    # Get percentiles
    metrics = {
        'RMSE': (np.percentile(boot_rmse, 2.5), np.percentile(boot_rmse, 97.5)),
        'MAE': (np.percentile(boot_mae, 2.5), np.percentile(boot_mae, 97.5)),
        'Precision@10': (np.percentile(boot_prec, 2.5), np.percentile(boot_prec, 97.5)),
        'Recall@10': (np.percentile(boot_rec, 2.5), np.percentile(boot_rec, 97.5)),
        'NDCG@10': (np.percentile(boot_ndcg, 2.5), np.percentile(boot_ndcg, 97.5))
    }
    
    print("Bootstrap confidence intervals computed.")
    return metrics
