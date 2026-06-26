import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import shap

def explain_knn_user(algo, user_id, item_id, train_df, items_df, k=3):
    """Generates a human-readable neighborhood explanation for a user-item prediction.
    
    For a (user, movie) pair, shows the similarity of nearest neighbors and their ratings.
    """
    try:
        inner_uid = algo.trainset.to_inner_uid(user_id)
        inner_iid = algo.trainset.to_inner_iid(item_id)
    except ValueError:
        return f"Cannot explain: User {user_id} or Item {item_id} not in training set."
    
    # In user-based CF, neighbors of the user are found
    neighbors_inner = algo.get_neighbors(inner_uid, k=50) # Get larger pool to find those who rated item_id
    
    neighbors_who_rated = []
    for n_inner in neighbors_inner:
        n_raw = algo.trainset.to_raw_uid(n_inner)
        # Check if they rated this movie in the training set
        rating_row = train_df[(train_df['user_id'] == n_raw) & (train_df['item_id'] == item_id)]
        if not rating_row.empty:
            sim_val = algo.sim[inner_uid, n_inner]
            rating_val = rating_row['rating'].values[0]
            neighbors_who_rated.append((n_raw, sim_val, rating_val))
            if len(neighbors_who_rated) >= k:
                break
                
    if not neighbors_who_rated:
        return f"Recommended '{items_df[items_df['movie_id'] == item_id]['movie_title'].values[0]}' because it matches your overall preferences."
        
    sim_strs = [f"{sim:.2f}" for _, sim, _ in neighbors_who_rated]
    rating_strs = [f"{r:.1f}" for _, _, r in neighbors_who_rated]
    avg_rating = np.mean([r for _, _, r in neighbors_who_rated])
    
    movie_title = items_df[items_df['movie_id'] == item_id]['movie_title'].values[0]
    
    explanation = (
        f"Recommended '{movie_title}' because users similar to you (similarity: {', '.join(sim_strs)}) "
        f"also rated this movie {', '.join(rating_strs)} on average ({avg_rating:.1f})."
    )
    return explanation


def explain_content_based(user_id, item_id, train_df, items_df, top_k=2):
    """Generates a content-based text justification for a recommendation.
    
    Finds liked movies from the user's history and shows their overlapping genres.
    """
    user_ratings = train_df[train_df['user_id'] == user_id]
    liked_ratings = user_ratings[user_ratings['rating'] >= 4]
    
    genre_cols = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
    ]
    
    rec_movie = items_df[items_df['movie_id'] == item_id].iloc[0]
    rec_genres = set([g for g in genre_cols if rec_movie[g] == 1])
    
    if liked_ratings.empty or not rec_genres:
        return f"Recommended '{rec_movie['movie_title']}' because of its overall alignment with your tastes."
        
    liked_movies_details = items_df[items_df['movie_id'].isin(liked_ratings['item_id'])]
    
    overlap_counts = []
    for _, movie in liked_movies_details.iterrows():
        movie_genres = set([g for g in genre_cols if movie[g] == 1])
        shared = rec_genres.intersection(movie_genres)
        if shared:
            overlap_counts.append((movie['movie_title'], len(shared), shared))
            
    # Sort by number of shared genres
    overlap_counts = sorted(overlap_counts, key=lambda x: x[1], reverse=True)
    
    top_matches = overlap_counts[:top_k]
    
    if not top_matches:
        return f"Recommended '{rec_movie['movie_title']}' because it matches your preferred content categories."
        
    titles = [f"'{x[0]}'" for x in top_matches]
    shared_genres = set()
    for x in top_matches:
        shared_genres.update(x[2])
        
    shared_genres_str = ", ".join(sorted(list(shared_genres)))
    
    explanation = (
        f"Recommended '{rec_movie['movie_title']}' because you liked "
        f"{' and '.join(titles)} which share the genres: {shared_genres_str}."
    )
    return explanation


def inspect_nmf_factors(nmf_model, items_df, top_k=5):
    """Inspects the top movies associated with each latent factor in the NMF model."""
    H = nmf_model.H # latent factors * items
    item_ids = nmf_model.item_ids
    movie_titles = nmf_model.movie_titles
    
    factors_summary = {}
    
    for factor_idx in range(nmf_model.n_factors):
        # Sort item indices by their weight in this factor
        factor_weights = H[factor_idx, :]
        top_indices = np.argsort(factor_weights)[::-1][:top_k]
        
        top_movies = []
        for idx in top_indices:
            item_id = item_ids[idx]
            title = movie_titles.get(item_id, f"Item {item_id}")
            weight = factor_weights[idx]
            
            # Find genres of this movie
            movie_row = items_df[items_df['movie_id'] == item_id]
            genres = []
            if not movie_row.empty:
                genre_cols = [
                    'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
                    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
                    'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
                ]
                genres = [g for g in genre_cols if movie_row[g].values[0] == 1]
                
            top_movies.append(f"{title} ({'/'.join(genres)}) [{weight:.2f}]")
            
        factors_summary[f"Factor {factor_idx + 1}"] = top_movies
        
    return pd.DataFrame(factors_summary)


def plot_nmf_heatmaps(nmf_model, sample_users=15, sample_items=15, save_path_prefix=None):
    """Plots heatmaps of user-factor and item-factor matrices from the NMF model."""
    # User-factor heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(nmf_model.W[:sample_users, :], annot=True, fmt=".2f", cmap="YlGnBu", 
                xticklabels=[f"F{i+1}" for i in range(nmf_model.n_factors)],
                yticklabels=[f"User {uid}" for uid in nmf_model.user_ids[:sample_users]])
    plt.title("User-Factor Latent Weights (W) - First 15 Users")
    plt.xlabel("Latent Factors")
    plt.ylabel("Users")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_users.png")
    plt.show()
    plt.close()
    
    # Item-factor heatmap (first 15 items)
    item_titles = [nmf_model.movie_titles[iid][:20] for iid in nmf_model.item_ids[:sample_items]]
    plt.figure(figsize=(10, 6))
    sns.heatmap(nmf_model.H[:, :sample_items].T, annot=True, fmt=".2f", cmap="OrRd",
                xticklabels=[f"F{i+1}" for i in range(nmf_model.n_factors)],
                yticklabels=item_titles)
    plt.title("Item-Factor Latent Weights (H) - First 15 Items")
    plt.xlabel("Latent Factors")
    plt.ylabel("Movies")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_items.png")
    plt.show()
    plt.close()


def plot_shap_explanations(class_recommender, train_df, users_df, items_df, save_path_prefix=None):
    """Generates SHAP TreeExplainer plots on the Random Forest classifier."""
    X_train, y_train, _ = class_recommender._prepare_features(train_df, users_df, items_df, is_train=True)
    
    # Use a sample of the training set to construct explainer (for speed)
    np.random.seed(42)
    sample_indices = np.random.choice(X_train.shape[0], size=500, replace=False)
    X_sample = X_train[sample_indices]
    
    explainer = shap.TreeExplainer(class_recommender.model)
    shap_values = explainer.shap_values(X_sample)
    
    # Note: shap_values is a list for multi-class/binary (class 0 and class 1)
    # class 1 (liked) is index 1. If output is 2D array, select index 1.
    if isinstance(shap_values, list):
        shap_val_class1 = shap_values[1]
    else:
        shap_val_class1 = shap_values
        
    # Global beeswarm plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_val_class1, X_sample, feature_names=class_recommender.feature_names, show=False)
    plt.title("SHAP Feature Importance (Beeswarm) - Class 1 (Liked)")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_beeswarm.png")
    plt.show()
    plt.close()
    
    # Global bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_val_class1, X_sample, feature_names=class_recommender.feature_names, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Bar) - Mean |SHAP| Value")
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_bar.png")
    plt.show()
    plt.close()
    
    return explainer, X_sample


def explain_local_shap(explainer, class_recommender, single_row_df, users_df, items_df, save_path=None):
    """Generates local SHAP waterfall/force plot for a specific prediction."""
    X_local, _, _ = class_recommender._prepare_features(single_row_df, users_df, items_df, is_train=False)
    
    shap_values_local = explainer(X_local)
    
    # Extract values for class 1 (liked)
    # Waterfall plot
    plt.figure(figsize=(10, 5))
    if len(shap_values_local.shape) == 3: # shape is (num_samples, num_features, num_classes)
        # Select class 1
        explanation = shap.Explanation(
            values=shap_values_local.values[0, :, 1],
            base_values=shap_values_local.base_values[0, 1],
            data=X_local[0],
            feature_names=class_recommender.feature_names
        )
    else:
        explanation = shap.Explanation(
            values=shap_values_local.values[0],
            base_values=shap_values_local.base_values[0],
            data=X_local[0],
            feature_names=class_recommender.feature_names
        )
        
    shap.plots.waterfall(explanation, show=False)
    plt.title(f"SHAP Local Explanation Waterfall Plot", pad=20)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    plt.close()


def kmeans_clustering_on_factors(nmf_model, items_df, k=8, random_state=42, save_path_prefix=None):
    """Applies K-Means clustering on item latent factors (from NMF).
    
    Includes Silhouette analysis and Elbow method plot.
    """
    H_factors = nmf_model.H.T # Transpose: shape (items, factors)
    
    # 1. Elbow Method & Silhouette Scores
    distortions = []
    silhouette_scores = []
    k_range = range(2, 15)
    
    for k_val in k_range:
        kmeans = KMeans(n_clusters=k_val, random_state=random_state, n_init=10)
        kmeans.fit(H_factors)
        distortions.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(H_factors, kmeans.labels_))
        
    # Plot Elbow & Silhouette
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia (Elbow)', color=color)
    ax1.plot(k_range, distortions, 'o-', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(k_range, silhouette_scores, 's-', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title("K-Means Clustering Analysis: Elbow & Silhouette Score")
    fig.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_kmeans_metrics.png")
    plt.show()
    plt.close()
    
    # Fit selected K-Means (default k=8)
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_transform(H_factors)
    labels = kmeans.labels_
    
    # Analyze clusters
    item_ids = nmf_model.item_ids
    genre_cols = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
    ]
    
    cluster_summaries = []
    
    for cluster_id in range(k):
        # Find item ids in this cluster
        in_cluster_indices = [idx for idx, label in enumerate(labels) if label == cluster_id]
        in_cluster_movie_ids = [item_ids[idx] for idx in in_cluster_indices]
        
        # Get details of these movies
        movies_in_cluster = items_df[items_df['movie_id'].isin(in_cluster_movie_ids)]
        
        # Count dominant genres
        genre_sums = movies_in_cluster[genre_cols].sum()
        dominant_genres = genre_sums.sort_values(ascending=False).head(3)
        genres_str = ", ".join([f"{g} ({int(dominant_genres[g])})" for g in dominant_genres.index])
        
        # Top 3 movies closest to cluster centroid
        distances = cluster_labels[in_cluster_indices, cluster_id]
        closest_indices = np.argsort(distances)[:3]
        closest_movies = []
        for c_idx in closest_indices:
            orig_idx = in_cluster_indices[c_idx]
            movie_id = item_ids[orig_idx]
            title = nmf_model.movie_titles.get(movie_id, f"Movie {movie_id}")
            closest_movies.append(title)
            
        cluster_summaries.append({
            'Cluster': f"Cluster {cluster_id + 1}",
            'Size': len(in_cluster_indices),
            'Dominant Genres': genres_str,
            'Representative Movies': ", ".join(closest_movies)
        })
        
    return pd.DataFrame(cluster_summaries), labels


def plot_dimensionality_reduction(nmf_model, items_df, labels, save_path_prefix=None):
    """Plots 2D t-SNE / PCA projections of movies and users."""
    H_factors = nmf_model.H.T # shape (items, factors)
    W_factors = nmf_model.W   # shape (users, factors)
    
    # 1. 2D PCA of movies
    pca = PCA(n_components=2, random_state=42)
    movies_pca = pca.fit_transform(H_factors)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(movies_pca[:, 0], movies_pca[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="K-Means Clusters")
    plt.title("2D PCA of Movie Latent Factors colored by K-Means Cluster")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.grid(True)
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_movies_pca.png")
    plt.show()
    plt.close()
    
    # 2. 2D t-SNE of movies
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    movies_tsne = tsne.fit_transform(H_factors)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(movies_tsne[:, 0], movies_tsne[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="K-Means Clusters")
    plt.title("2D t-SNE of Movie Latent Factors colored by K-Means Cluster")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True)
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_movies_tsne.png")
    plt.show()
    plt.close()
    
    # 3. 2D PCA of users (colored by user average rating or a demographic feature if users_df is merged)
    users_pca = pca.fit_transform(W_factors)
    
    # Let's check user's latent representation
    plt.figure(figsize=(8, 6))
    plt.scatter(users_pca[:, 0], users_pca[:, 1], color='purple', alpha=0.6)
    plt.title("2D PCA of User Latent Factors")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.grid(True)
    plt.tight_layout()
    if save_path_prefix:
        plt.savefig(f"{save_path_prefix}_users_pca.png")
    plt.show()
    plt.close()
