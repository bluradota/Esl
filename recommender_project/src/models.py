import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from surprise import Dataset, Reader, KNNWithMeans, SVD, SVDpp

class PopularityRecommender:
    """Popularity-based recommender system.
    
    Recommends the top-N globally most rated movies.
    Predicts rating for any user-item pair as the historical mean rating of the item 
    (or global average if the item is unseen).
    """
    def __init__(self, min_ratings=10):
        self.min_ratings = min_ratings
        self.item_popularity = None
        self.item_means = None
        self.global_mean = None
        self.movie_titles = None

    def fit(self, train_df, items_df):
        # Calculate popularity (count of ratings)
        self.item_popularity = train_df.groupby('item_id').size().reset_index(name='rating_count')
        self.item_means = train_df.groupby('item_id')['rating'].mean().reset_index(name='mean_rating')
        self.global_mean = train_df['rating'].mean()
        self.movie_titles = dict(zip(items_df['movie_id'], items_df['movie_title']))
        
        # Merge popularity with means and titles
        self.popularity_df = self.item_popularity.merge(self.item_means, on='item_id')
        self.popularity_df['movie_title'] = self.popularity_df['item_id'].map(self.movie_titles)
        
    def predict_rating(self, user_id, item_id):
        """Predicts rating based on the movie's mean rating in the training set."""
        if self.item_means is not None and item_id in self.item_means['item_id'].values:
            return self.item_means.loc[self.item_means['item_id'] == item_id, 'mean_rating'].values[0]
        return self.global_mean

    def recommend(self, user_id, train_df, top_n=10):
        """Recommends top-N movies that the user has not rated yet, sorted by rating count."""
        rated_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
        unrated_pop = self.popularity_df[~self.popularity_df['item_id'].isin(rated_items)]
        # Sort by rating count descending, then mean rating descending
        recommendations = unrated_pop.sort_values(by=['rating_count', 'mean_rating'], ascending=False).head(top_n)
        return recommendations[['item_id', 'movie_title', 'rating_count', 'mean_rating']].to_dict('records')


class ContentBasedRecommender:
    """Content-Based recommender system.
    
    Uses movie genres and release year as features.
    Applies PCA optionally for dimensionality reduction.
    Builds user profiles as the average of the features of movies they liked (rating >= 4).
    Recommends based on cosine similarity between the user profile and item feature vectors.
    """
    def __init__(self, use_pca=False, n_components=5, random_state=42):
        self.use_pca = use_pca
        self.n_components = n_components
        self.random_state = random_state
        self.item_features = None
        self.user_profiles = {}
        self.movie_titles = None
        self.scaler = StandardScaler()
        self.pca = None

    def _prepare_item_features(self, items_df):
        # Extract release year from release_date
        years = []
        for idx, row in items_df.iterrows():
            date_str = str(row['release_date'])
            if pd.notna(date_str) and len(date_str) > 4:
                try:
                    years.append(float(date_str.split('-')[-1]))
                except ValueError:
                    years.append(1996.0) # Median/Default year for MovieLens 100k
            else:
                years.append(1996.0)
        
        items_features_df = items_df.copy()
        items_features_df['release_year'] = years
        
        genre_cols = [
            'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
            'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
            'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
        ]
        
        # Build features matrix: 19 genres + normalized release year
        X_genres = items_features_df[genre_cols].values
        X_years = items_features_df[['release_year']].values
        
        # Scale the years
        X_years_scaled = self.scaler.fit_transform(X_years)
        X_features = np.hstack((X_genres, X_years_scaled))
        
        if self.use_pca:
            self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
            X_features = self.pca.fit_transform(X_features)
            
        self.item_features = X_features
        self.movie_titles = dict(zip(items_df['movie_id'], items_df['movie_title']))
        self.items_df_clean = items_features_df

    def fit(self, train_df, items_df):
        self._prepare_item_features(items_df)
        
        # Build user profile for each user
        liked_ratings = train_df[train_df['rating'] >= 4]
        
        # Group by user and find the average feature vector of the items they liked
        for user_id, group in liked_ratings.groupby('user_id'):
            item_indices = group['item_id'].values - 1 # item_id starts at 1, indexes start at 0
            # Ensure valid indices
            item_indices = [idx for idx in item_indices if 0 <= idx < len(self.item_features)]
            if item_indices:
                liked_vectors = self.item_features[item_indices]
                self.user_profiles[user_id] = np.mean(liked_vectors, axis=0)
                
        # Default profile for cold-start users (mean of all movie features)
        self.default_profile = np.mean(self.item_features, axis=0)

    def predict_rating(self, user_id, item_id):
        """Predicts rating by mapping cosine similarity to a 1-5 scale."""
        profile = self.user_profiles.get(user_id, self.default_profile)
        item_idx = item_id - 1
        if 0 <= item_idx < len(self.item_features):
            item_vector = self.item_features[item_idx]
            sim = cosine_similarity(profile.reshape(1, -1), item_vector.reshape(1, -1))[0, 0]
            # Map cosine similarity [-1, 1] to ratings [1, 5]
            # (sim + 1) * 2 + 1
            return float((sim + 1) * 2 + 1)
        return 3.0

    def recommend(self, user_id, train_df, top_n=10):
        """Recommends top-N movies using cosine similarity to the user's profile."""
        profile = self.user_profiles.get(user_id, self.default_profile)
        rated_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
        
        similarities = cosine_similarity(profile.reshape(1, -1), self.item_features)[0]
        
        recommendations = []
        for item_idx, sim in enumerate(similarities):
            item_id = item_idx + 1
            if item_id not in rated_items and item_id in self.movie_titles:
                recommendations.append({
                    'item_id': item_id,
                    'movie_title': self.movie_titles[item_id],
                    'similarity': float(sim)
                })
                
        recommendations = sorted(recommendations, key=lambda x: x['similarity'], reverse=True)
        return recommendations[:top_n]


class SurpriseCFWrapper:
    """Wrapper for models from the Surprise library (KNN, SVD, SVD++).
    
    Provides fit, predict_rating, and recommend methods consistent with other recommenders.
    """
    def __init__(self, algo, random_state=42):
        self.algo = algo
        self.random_state = random_state
        self.movie_titles = None
        self.trainset = None

    def fit(self, train_df, items_df):
        self.movie_titles = dict(zip(items_df['movie_id'], items_df['movie_title']))
        
        # Load data into Surprise format
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(train_df[['user_id', 'item_id', 'rating']], reader)
        self.trainset = data.build_full_trainset()
        
        # Fix random state if supported
        if hasattr(self.algo, 'random_state'):
            self.algo.random_state = self.random_state
            
        self.algo.fit(self.trainset)

    def predict_rating(self, user_id, item_id):
        pred = self.algo.predict(user_id, item_id)
        return float(pred.est)

    def recommend(self, user_id, train_df, top_n=10):
        rated_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
        unrated_items = [i for i in self.movie_titles.keys() if i not in rated_items]
        
        predictions = []
        for item_id in unrated_items:
            pred = self.predict_rating(user_id, item_id)
            predictions.append({
                'item_id': item_id,
                'movie_title': self.movie_titles[item_id],
                'predicted_rating': pred
            })
            
        predictions = sorted(predictions, key=lambda x: x['predicted_rating'], reverse=True)
        return predictions[:top_n]


class NMFRecommender:
    """Non-negative Matrix Factorization Recommender using scikit-learn NMF.
    
    Decomposes the user-item rating matrix into user-factor (W) and item-factor (H).
    Imputes missing values with user/item average ratings to form a complete matrix.
    Connects to UNSUPERVISED LEARNING.
    """
    def __init__(self, n_factors=15, max_iter=200, random_state=42):
        self.n_factors = n_factors
        self.max_iter = max_iter
        self.random_state = random_state
        self.W = None # User-factor matrix
        self.H = None # Item-factor matrix
        self.model = None
        self.movie_titles = None
        self.ratings_matrix_imputed = None
        self.user_ids = None
        self.item_ids = None
        self.user_id_to_idx = {}
        self.item_id_to_idx = {}

    def fit(self, train_df, items_df):
        self.movie_titles = dict(zip(items_df['movie_id'], items_df['movie_title']))
        
        # Build pivot table
        pivot_df = train_df.pivot(index='user_id', columns='item_id', values='rating')
        self.user_ids = pivot_df.index.tolist()
        self.item_ids = pivot_df.columns.tolist()
        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        
        # Impute missing values with row (user) means, or column (item) means if user has no ratings
        row_means = pivot_df.mean(axis=1)
        col_means = pivot_df.mean(axis=0)
        global_mean = train_df['rating'].mean()
        
        # Fill missing items
        filled_df = pivot_df.copy()
        for u_idx, u_id in enumerate(self.user_ids):
            u_mean = row_means.get(u_id, global_mean)
            if pd.isna(u_mean):
                u_mean = global_mean
            filled_df.iloc[u_idx] = filled_df.iloc[u_idx].fillna(u_mean)
            
        # Fit NMF model
        self.model = NMF(
            n_components=self.n_factors,
            max_iter=self.max_iter,
            random_state=self.random_state,
            init='random'
        )
        self.ratings_matrix_imputed = filled_df.values
        self.W = self.model.fit_transform(self.ratings_matrix_imputed)
        self.H = self.model.components_

    def predict_rating(self, user_id, item_id):
        # Fallback to mean rating if user or item not seen in training
        if user_id not in self.user_id_to_idx or item_id not in self.item_id_to_idx:
            return 3.0
        
        u_idx = self.user_id_to_idx[user_id]
        i_idx = self.item_id_to_idx[item_id]
        
        pred_rating = np.dot(self.W[u_idx], self.H[:, i_idx])
        return float(np.clip(pred_rating, 1.0, 5.0))

    def recommend(self, user_id, train_df, top_n=10):
        if user_id not in self.user_id_to_idx:
            # Fallback to popularity
            pop = PopularityRecommender()
            pop.item_popularity = train_df.groupby('item_id').size().reset_index(name='rating_count')
            pop.item_means = train_df.groupby('item_id')['rating'].mean().reset_index(name='mean_rating')
            pop.global_mean = train_df['rating'].mean()
            pop.movie_titles = self.movie_titles
            pop.popularity_df = pop.item_popularity.merge(pop.item_means, on='item_id')
            pop.popularity_df['movie_title'] = pop.popularity_df['item_id'].map(self.movie_titles)
            return pop.recommend(user_id, train_df, top_n)
            
        u_idx = self.user_id_to_idx[user_id]
        rated_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
        
        # Multiply user vector by components matrix to get all ratings
        predicted_ratings = np.dot(self.W[u_idx], self.H)
        
        recommendations = []
        for i_idx, item_id in enumerate(self.item_ids):
            if item_id not in rated_items and item_id in self.movie_titles:
                recommendations.append({
                    'item_id': item_id,
                    'movie_title': self.movie_titles[item_id],
                    'predicted_rating': float(predicted_ratings[i_idx])
                })
                
        recommendations = sorted(recommendations, key=lambda x: x['predicted_rating'], reverse=True)
        return recommendations[:top_n]


class ClassificationRecommender:
    """Classification framing recommender.
    
    Reframes rating prediction as binary classification: Liked (rating >= 4) vs Not Liked (< 4).
    Uses demographics, item genres, means, and interaction terms.
    Enables AUC, Precision, Recall metrics.
    """
    def __init__(self, classifier_name='random_forest', random_state=42):
        self.classifier_name = classifier_name
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.user_means = None
        self.item_means = None
        self.global_mean = None
        self.movie_titles = None

    def _prepare_features(self, ratings_df, users_df, items_df, is_train=True):
        # Calculate/Merge means based on training data
        if is_train:
            self.user_means = ratings_df.groupby('user_id')['rating'].mean().rename('user_mean')
            self.item_means = ratings_df.groupby('item_id')['rating'].mean().rename('item_mean')
            self.global_mean = ratings_df['rating'].mean()
            self.movie_titles = dict(zip(items_df['movie_id'], items_df['movie_title']))
            
        # Merge ratings with user demographics and item details
        df = ratings_df.merge(users_df, on='user_id', how='left')
        df = df.merge(items_df, left_on='item_id', right_on='movie_id', how='left')
        
        # Merge pre-calculated means
        df = df.join(self.user_means, on='user_id', how='left')
        df = df.join(self.item_means, on='item_id', how='left')
        
        # Fill missing means with global mean
        df['user_mean'] = df['user_mean'].fillna(self.global_mean)
        df['item_mean'] = df['item_mean'].fillna(self.global_mean)
        
        # Engineer interaction features
        df['mean_interaction'] = df['user_mean'] * df['item_mean']
        df['mean_diff'] = df['user_mean'] - df['item_mean']
        df['user_item_age_ratio'] = df['age'] / (df['user_mean'] + 1.0)
        
        # Targets
        y = (df['rating'] >= 4).astype(int).values if 'rating' in df.columns else None
        
        genre_cols = [
            'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
            'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
            'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
        ]
        
        # Feature columns
        demo_cols = ['age', 'gender', 'occupation']
        num_cols = ['user_mean', 'item_mean', 'mean_interaction', 'mean_diff', 'user_item_age_ratio']
        
        # Preprocessor (if training)
        if is_train:
            categorical_features = ['gender', 'occupation']
            numeric_features = ['age'] + num_cols
            
            categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            numeric_transformer = StandardScaler()
            
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ('num', numeric_transformer, numeric_features),
                    ('cat', categorical_transformer, categorical_features)
                ],
                remainder='passthrough' # For genres which are already binary (0/1)
            )
            
            # Combine all features to transform
            feature_cols = demo_cols + num_cols + genre_cols
            self.feature_names_raw = feature_cols
            X_raw = df[feature_cols]
            X = self.preprocessor.fit_transform(X_raw)
            
            # Store column names for SHAP and explainability
            cat_encoder = self.preprocessor.named_transformers_['cat']
            cat_features = cat_encoder.get_feature_names_out(categorical_features).tolist()
            self.feature_names = numeric_features + cat_features + genre_cols
        else:
            feature_cols = demo_cols + num_cols + genre_cols
            X_raw = df[feature_cols]
            X = self.preprocessor.transform(X_raw)
            
        return X, y, df

    def fit(self, train_df, users_df, items_df):
        X_train, y_train, _ = self._prepare_features(train_df, users_df, items_df, is_train=True)
        
        # Initialize Classifier
        if self.classifier_name == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, random_state=self.random_state)
        elif self.classifier_name == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=self.random_state)
        elif self.classifier_name == 'gradient_boosting':
            self.model = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=self.random_state)
        else:
            raise ValueError(f"Unknown classifier: {self.classifier_name}")
            
        print(f"Training {self.classifier_name} classifier...")
        self.model.fit(X_train, y_train)

    def predict_rating(self, user_id, item_id, users_df, items_df):
        """Helper to predict 'rating' as a probability of liking the movie (scaled 1-5)."""
        single_row = pd.DataFrame([{
            'user_id': user_id,
            'item_id': item_id
        }])
        
        X_test, _, _ = self._prepare_features(single_row, users_df, items_df, is_train=False)
        prob = self.model.predict_proba(X_test)[0, 1]
        
        # Map probability [0, 1] to ratings [1, 5]
        return float(1.0 + 4.0 * prob)

    def predict_proba(self, test_df, users_df, items_df):
        """Predicts probability of 'liked' (class 1) on a DataFrame."""
        X_test, _, _ = self._prepare_features(test_df, users_df, items_df, is_train=False)
        return self.model.predict_proba(X_test)[:, 1]

    def recommend(self, user_id, train_df, users_df, items_df, top_n=10):
        rated_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
        unrated_items = [i for i in self.movie_titles.keys() if i not in rated_items]
        
        # Create a dataframe for predictions
        pred_df = pd.DataFrame({
            'user_id': [user_id] * len(unrated_items),
            'item_id': unrated_items
        })
        
        probs = self.predict_proba(pred_df, users_df, items_df)
        
        recommendations = []
        for idx, item_id in enumerate(unrated_items):
            recommendations.append({
                'item_id': item_id,
                'movie_title': self.movie_titles[item_id],
                'predicted_prob': float(probs[idx])
            })
            
        recommendations = sorted(recommendations, key=lambda x: x['predicted_prob'], reverse=True)
        return recommendations[:top_n]
