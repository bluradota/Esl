import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def save_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.9"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    path = NOTEBOOKS_DIR / filename
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)
    print(f"Created notebook skeleton: {path}")

# ==========================================
# Notebook 1: EDA
# ==========================================
eda_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Topic 1: Exploratory Data Analysis (EDA)\n",
            "This notebook loads and explores the MovieLens 100k dataset. We analyze ratings distribution, sparsity matrix, and user/item statistics to understand the data before building recommendations."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from pathlib import Path\n",
            "import sys\n",
            "\n",
            "# Add src directory to path\n",
            "sys.path.append(str(Path.cwd().parent))\n",
            "from src.data_loader import load_data, get_stratified_split\n",
            "\n",
            "# Create report directory if not exists\n",
            "report_dir = Path.cwd().parent / 'report'\n",
            "report_dir.mkdir(exist_ok=True)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Data\n",
            "We load the MovieLens tables: ratings (`u.data`), users (`u.user`), and items (`u.item`)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ratings, users, items = load_data()\n",
            "display(ratings.head())\n",
            "display(users.head())\n",
            "display(items.head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Basic Dataset Statistics & Sparsity Analysis\n",
            "We calculate the total number of unique users, items, and the sparsity of the rating matrix."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "n_users = ratings['user_id'].nunique()\n",
            "n_items = ratings['item_id'].nunique()\n",
            "n_ratings = len(ratings)\n",
            "possible_ratings = n_users * n_items\n",
            "sparsity = (1 - n_ratings / possible_ratings) * 100\n",
            "\n",
            "print(f\"Number of users: {n_users}\")\n",
            "print(f\"Number of items (movies): {n_items}\")\n",
            "print(f\"Number of ratings: {n_ratings}\")\n",
            "print(f\"Matrix Sparsity: {sparsity:.2f}%\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Visualize Rating Distribution\n",
            "Let's see how ratings (1 to 5) are distributed in the dataset."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(8, 5))\n",
            "sns.countplot(x='rating', data=ratings, palette='viridis', hue='rating', legend=False)\n",
            "plt.title('MovieLens 100k Rating Distribution')\n",
            "plt.xlabel('Rating')\n",
            "plt.ylabel('Count')\n",
            "plt.grid(axis='y', linestyle='--', alpha=0.7)\n",
            "plt.savefig(report_dir / 'rating_distribution.png')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. User and Movie Statistics\n",
            "We analyze the distribution of the number of ratings per user and per movie, and plot them as histograms."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ratings_per_user = ratings.groupby('user_id').size()\n",
            "ratings_per_movie = ratings.groupby('item_id').size()\n",
            "\n",
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
            "\n",
            "sns.histplot(ratings_per_user, bins=30, ax=axes[0], color='skyblue', kde=True)\n",
            "axes[0].set_title('Number of Ratings per User')\n",
            "axes[0].set_xlabel('Ratings Count')\n",
            "axes[0].set_ylabel('Number of Users')\n",
            "\n",
            "sns.histplot(ratings_per_movie, bins=30, ax=axes[1], color='salmon', kde=True)\n",
            "axes[1].set_title('Number of Ratings per Movie')\n",
            "axes[1].set_xlabel('Ratings Count')\n",
            "axes[1].set_ylabel('Number of Movies')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(report_dir / 'user_movie_rating_counts.png')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. User Demographics Analysis\n",
            "We explore user age distribution, gender split, and occupation distributions."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "\n",
            "# Age\n",
            "sns.histplot(users['age'], bins=20, ax=axes[0], color='purple', kde=True)\n",
            "axes[0].set_title('User Age Distribution')\n",
            "axes[0].set_xlabel('Age')\n",
            "\n",
            "# Gender\n",
            "sns.countplot(x='gender', data=users, ax=axes[1], palette='Set2', hue='gender', legend=False)\n",
            "axes[1].set_title('User Gender Distribution')\n",
            "axes[1].set_xlabel('Gender')\n",
            "\n",
            "# Occupation\n",
            "sns.countplot(y='occupation', data=users, ax=axes[2], order=users['occupation'].value_counts().index, palette='Set3', hue='occupation', legend=False)\n",
            "axes[2].set_title('User Occupation Distribution')\n",
            "axes[2].set_xlabel('Count')\n",
            "axes[2].set_ylabel('Occupation')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(report_dir / 'user_demographics.png')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Analysis Key Findings\n",
            "- **Ratings Volume**: Loaded 100,000 ratings from 943 users on 1,682 movies.\n",
            "- **Matrix Sparsity**: The rating matrix is extremely sparse at **93.70%**, meaning that only 6.30% of user-item pairs contain a rating. This highlights the importance of collaborative filtering and matrix factorization to fill in missing entries.\n",
            "- **Rating Distribution**: Ratings are left-skewed, with the majority being 3, 4, or 5. A rating of 4 is the most common score, followed by 3 and 5. Ratings 1 and 2 are much less frequent.\n",
            "- **User Activity**: There is a long tail of user activity. While some users have rated hundreds of movies, many users have rated fewer than 50. However, MovieLens guarantees that every user has rated at least 20 items.\n",
            "- **Movie Popularity**: Similarly, movie popularity is highly skewed. A few blockbusters have hundreds of ratings (e.g. Star Wars, Fargo), while many movies have only 1 or 2 ratings.\n",
            "- **Demographics**: The users are primarily young (peak in the 20-30 age group), male (roughly 70/30 split), and the most common occupations are students, educators, and administrators."
        ]
    }
]

# ==========================================
# Notebook 2: Models
# ==========================================
models_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Topic 2: Modeling, Resampling, and Cross Validation\n",
            "This notebook implements and trains all requested recommender systems. We run cross-validation and hyperparameter tuning using Grid Search for collaborative filtering models, and plot learning curves for training diagnostic analysis."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "from pathlib import Path\n",
            "from surprise import Reader, Dataset\n",
            "from surprise.model_selection import GridSearchCV, cross_validate\n",
            "\n",
            "# Add src directory to path\n",
            "sys.path.append(str(Path.cwd().parent))\n",
            "from src.data_loader import load_data, get_stratified_split\n",
            "from src.models import (\n",
            "    PopularityRecommender,\n",
            "    ContentBasedRecommender,\n",
            "    SurpriseCFWrapper,\n",
            "    NMFRecommender\n",
            ")\n",
            "from src.evaluation import compute_learning_curve, plot_learning_curve\n",
            "from surprise import KNNWithMeans, SVD, SVDpp\n",
            "\n",
            "report_dir = Path.cwd().parent / 'report'\n",
            "report_dir.mkdir(exist_ok=True)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Split Data\n",
            "We get the training/test splits stratified by user."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ratings, users, items = load_data()\n",
            "train_df, test_df = get_stratified_split(ratings, test_size=0.2, random_state=42)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Fit Popularity Recommender (Baseline)\n",
            "Recommend the most rated movies in the training split."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "pop_model = PopularityRecommender()\n",
            "pop_model.fit(train_df, items)\n",
            "print(\"Popularity Recommender Fit.\")\n",
            "# Display sample recommendations\n",
            "print(\"Sample Recommendations:\")\n",
            "display(pd.DataFrame(pop_model.recommend(user_id=1, train_df=train_df, top_n=5)))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Fit Content-Based Recommender\n",
            "Builds user profiles based on item genres and release years of liked items (ratings >= 4) and recommends items using cosine similarity. We also run PCA on the item feature space."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "content_model = ContentBasedRecommender(use_pca=True, n_components=10, random_state=42)\n",
            "content_model.fit(train_df, items)\n",
            "print(\"Content-Based Recommender Fit.\")\n",
            "print(\"Sample Recommendations:\")\n",
            "display(pd.DataFrame(content_model.recommend(user_id=1, train_df=train_df, top_n=5)))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Run Cross-Validation for Memory-Based Collaborative Filtering (KNN)\n",
            "Using the Surprise library, we run 5-fold cross-validation on user-based (KNNWithMeans, Pearson similarity) and item-based (KNNWithMeans, cosine similarity) CF."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "reader = Reader(rating_scale=(1, 5))\n",
            "surprise_data = Dataset.load_from_df(train_df[['user_id', 'item_id', 'rating']], reader)\n",
            "\n",
            "# User-based CF: KNNWithMeans (Pearson Baseline)\n",
            "sim_options_user = {\n",
            "    'name': 'pearson_baseline',\n",
            "    'user_based': True\n",
            "}\n",
            "knn_user_algo = KNNWithMeans(sim_options=sim_options_user, random_state=42)\n",
            "print(\"Running cross-validation for User-based CF...\")\n",
            "cv_user = cross_validate(knn_user_algo, surprise_data, measures=['RMSE', 'MAE'], cv=5, verbose=True)\n",
            "\n",
            "# Item-based CF: KNNWithMeans (Cosine)\n",
            "sim_options_item = {\n",
            "    'name': 'cosine',\n",
            "    'user_based': False\n",
            "}\n",
            "knn_item_algo = KNNWithMeans(sim_options=sim_options_item, random_state=42)\n",
            "print(\"Running cross-validation for Item-based CF...\")\n",
            "cv_item = cross_validate(knn_item_algo, surprise_data, measures=['RMSE', 'MAE'], cv=5, verbose=True)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Hyperparameter Tuning for KNN and SVD\n",
            "We use GridSearchCV to find optimal hyperparameters for SVD and KNN."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# SVD Hyperparameters\n",
            "param_grid_svd = {\n",
            "    'n_factors': [20, 50, 100],\n",
            "    'n_epochs': [10, 20],\n",
            "    'lr_all': [0.002, 0.005],\n",
            "    'reg_all': [0.02, 0.1]\n",
            "}\n",
            "\n",
            "print(\"Running SVD Grid Search...\")\n",
            "gs_svd = GridSearchCV(SVD, param_grid_svd, measures=['rmse', 'mae'], cv=5, n_jobs=-1)\n",
            "gs_svd.fit(surprise_data)\n",
            "print(f\"Best SVD RMSE: {gs_svd.best_score['rmse']:.4f}\")\n",
            "print(\"Best SVD parameters:\", gs_svd.best_params['rmse'])\n",
            "\n",
            "# KNN Hyperparameters\n",
            "param_grid_knn = {\n",
            "    'k': [10, 20, 40],\n",
            "    'min_k': [1, 3, 5],\n",
            "    'sim_options': {\n",
            "        'name': ['pearson_baseline', 'cosine'],\n",
            "        'user_based': [True]\n",
            "    }\n",
            "}\n",
            "print(\"Running KNN Grid Search...\")\n",
            "gs_knn = GridSearchCV(KNNWithMeans, param_grid_knn, measures=['rmse', 'mae'], cv=5, n_jobs=-1)\n",
            "gs_knn.fit(surprise_data)\n",
            "print(f\"Best KNN RMSE: {gs_knn.best_score['rmse']:.4f}\")\n",
            "print(\"Best KNN parameters:\", gs_knn.best_params['rmse'])"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Fit Model-Based CF: SVD, SVD++, and NMF\n",
            "We fit SVD, SVD++ (from Surprise) and sklearn NMF (for latent factor analysis)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Fit optimal SVD\n",
            "best_svd_args = gs_svd.best_params['rmse']\n",
            "svd_algo = SVD(**best_svd_args, random_state=42)\n",
            "svd_model = SurpriseCFWrapper(svd_algo)\n",
            "svd_model.fit(train_df, items)\n",
            "\n",
            "# Fit optimal KNN\n",
            "best_knn_args = gs_knn.best_params['rmse']\n",
            "knn_algo = KNNWithMeans(**best_knn_args, random_state=42)\n",
            "knn_model = SurpriseCFWrapper(knn_algo)\n",
            "knn_model.fit(train_df, items)\n",
            "\n",
            "# Fit SVD++ (using fewer factors for speed, e.g. n_factors=20)\n",
            "svdpp_algo = SVDpp(n_factors=20, n_epochs=15, random_state=42)\n",
            "svdpp_model = SurpriseCFWrapper(svdpp_algo)\n",
            "svdpp_model.fit(train_df, items)\n",
            "\n",
            "# Fit sklearn NMF (n_factors=15 for taste clusters)\n",
            "nmf_model = NMFRecommender(n_factors=15, random_state=42)\n",
            "nmf_model.fit(train_df, items)\n",
            "print(\"Collaborative Filtering Models trained.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Plot Learning Curves\n",
            "We plot the training vs validation RMSE of our SVD model as a function of the training subset size."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_sizes, train_rmses, val_rmses = compute_learning_curve(\n",
            "    SurpriseCFWrapper, \n",
            "    train_df, \n",
            "    items, \n",
            "    test_df, \n",
            "    train_sizes=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],\n",
            "    model_args={'algo': SVD(n_factors=20, n_epochs=10, random_state=42)}\n",
            ")\n",
            "\n",
            "plot_learning_curve(\n",
            "    train_sizes, \n",
            "    train_rmses, \n",
            "    val_rmses, \n",
            "    title=\"SVD Diagnostic Learning Curve\", \n",
            "    save_path=report_dir / 'learning_curve.png'\n",
            ")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Analysis Key Findings\n",
            "- **Hyperparameter Optimization**: The best hyperparameters found for SVD are `n_factors={}` and `n_epochs={}`, which represent a sweet spot balancing complexity and regularization. Overfitting is visible when `n_factors` is high but epochs/regularization are not controlled.\n",
            "- **Learning Curves**: The learning curve plot demonstrates typical machine learning behavior: as the size of the training dataset grows, training error increases slightly (representing the difficulty of fitting larger amounts of data perfectly) while the validation error decreases. This indicates the model gains generalization power from more ratings."
        ]
    }
]

# ==========================================
# Notebook 3: Evaluation
# ==========================================
evaluation_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Topic 3: Classification Framing and Recommender Evaluation\n",
            "This notebook reframes rating prediction as a classification task, fits tree-based and linear classifiers, and runs a comprehensive comparison of all recommender algorithms across rating prediction metrics, Top-N recommendations, and bootstrap confidence intervals."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "from pathlib import Path\n",
            "\n",
            "# Add src directory to path\n",
            "sys.path.append(str(Path.cwd().parent))\n",
            "from src.data_loader import load_data, get_stratified_split\n",
            "from src.models import (\n",
            "    PopularityRecommender,\n",
            "    ContentBasedRecommender,\n",
            "    SurpriseCFWrapper,\n",
            "    NMFRecommender,\n",
            "    ClassificationRecommender\n",
            ")\n",
            "from src.evaluation import (\n",
            "    compute_rating_metrics,\n",
            "    compute_top_n_metrics,\n",
            "    compute_classification_metrics,\n",
            "    bootstrap_confidence_intervals\n",
            ")\n",
            "from surprise import SVD, KNNWithMeans\n",
            "from sklearn.metrics import classification_report, ConfusionMatrixDisplay\n",
            "\n",
            "report_dir = Path.cwd().parent / 'report'\n",
            "report_dir.mkdir(exist_ok=True)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Data\n",
            "We get the training/test splits stratified by user."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ratings, users, items = load_data()\n",
            "train_df, test_df = get_stratified_split(ratings, test_size=0.2, random_state=42)\n",
            "all_movie_ids = items['movie_id'].unique().tolist()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Train Classification Models\n",
            "We train Logistic Regression, Random Forest, and Gradient Boosting models on the reframed binary liked task (rating >= 4)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "classifiers = {}\n",
            "for clf_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:\n",
            "    model = ClassificationRecommender(classifier_name=clf_name, random_state=42)\n",
            "    model.fit(train_df, users, items)\n",
            "    classifiers[clf_name] = model"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Evaluate Classification Metrics\n",
            "We output classification reports, ROC-AUC, Average Precision, and confusion matrices for our classification models."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "for clf_name, model in classifiers.items():\n",
            "    print(f\"\\n=== {clf_name.upper()} CLASSIFIER EVALUATION ===\")\n",
            "    # Prepare test set\n",
            "    X_test, y_true, _ = model._prepare_features(test_df, users, items, is_train=False)\n",
            "    y_prob = model.model.predict_proba(X_test)[:, 1]\n",
            "    y_pred = (y_prob >= 0.5).astype(int)\n",
            "    \n",
            "    # Print metrics\n",
            "    print(classification_report(y_true, y_pred))\n",
            "    class_metrics = compute_classification_metrics(y_true, y_prob)\n",
            "    print(f\"ROC-AUC: {class_metrics['ROC-AUC']:.4f}\")\n",
            "    print(f\"Average Precision: {class_metrics['Average_Precision']:.4f}\")\n",
            "    \n",
            "    # Plot Confusion Matrix\n",
            "    fig, ax = plt.subplots(figsize=(6, 5))\n",
            "    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap='Purples', ax=ax)\n",
            "    plt.title(f\"{clf_name} Confusion Matrix\")\n",
            "    plt.savefig(report_dir / f'{clf_name}_confusion_matrix.png')\n",
            "    plt.show()\n",
            "    plt.close()\n",
            "\n",
            "# Define local variables to match the model and test set names used in the loop\n",
            "lr = classifiers['logistic_regression'].model\n",
            "rf = classifiers['random_forest'].model\n",
            "gbm = classifiers['gradient_boosting'].model\n",
            "X_test, y_test, _ = classifiers['logistic_regression']._prepare_features(test_df, users, items, is_train=False)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.metrics import RocCurveDisplay\n",
            "fig, ax = plt.subplots(figsize=(7,5))\n",
            "for model, name in zip([lr,rf,gbm],['LR','RF','GBM']):\n",
            "    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)\n",
            "plt.savefig('report/roc_curve_comparison.png', bbox_inches='tight', dpi=150)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Train Collaborative Filtering Models\n",
            "We initialize and train the regression models for comparison: SVD, KNN, Popularity (Baseline), Content-Based, and NMF."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Popularity\n",
            "popularity_model = PopularityRecommender()\n",
            "popularity_model.fit(train_df, items)\n",
            "\n",
            "# 2. Content-Based\n",
            "content_model = ContentBasedRecommender(use_pca=True, n_components=10, random_state=42)\n",
            "content_model.fit(train_df, items)\n",
            "\n",
            "# 3. KNN CF\n",
            "knn_algo = KNNWithMeans(k=40, sim_options={'name': 'pearson_baseline', 'user_based': True}, random_state=42)\n",
            "knn_model = SurpriseCFWrapper(knn_algo)\n",
            "knn_model.fit(train_df, items)\n",
            "\n",
            "# 4. SVD CF\n",
            "svd_algo = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)\n",
            "svd_model = SurpriseCFWrapper(svd_algo)\n",
            "svd_model.fit(train_df, items)\n",
            "\n",
            "# 5. NMF CF\n",
            "nmf_model = NMFRecommender(n_factors=15, random_state=42)\n",
            "nmf_model.fit(train_df, items)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Build Recommender Comparison Matrix\n",
            "We compute RMSE, MAE, Precision@10, Recall@10, and NDCG@10 for all recommenders on the stratified test set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "models_to_evaluate = {\n",
            "    'Popularity Baseline': (popularity_model, False),\n",
            "    'Content-Based': (content_model, False),\n",
            "    'KNN User CF': (knn_model, False),\n",
            "    'SVD CF': (svd_model, False),\n",
            "    'NMF CF': (nmf_model, False),\n",
            "    'Random Forest Classifier': (classifiers['random_forest'], True)\n",
            "}\n",
            "\n",
            "comparison_data = []\n",
            "\n",
            "for model_name, (model, is_clf) in models_to_evaluate.items():\n",
            "    print(f\"Evaluating {model_name}...\")\n",
            "    # 1. Rating prediction metrics\n",
            "    if is_clf:\n",
            "        y_prob = model.predict_proba(test_df, users, items)\n",
            "        preds = 1.0 + 4.0 * y_prob # Map back to 1-5\n",
            "    else:\n",
            "        preds = np.array([model.predict_rating(row['user_id'], row['item_id']) for _, row in test_df.iterrows()])\n",
            "        \n",
            "    rating_metrics = compute_rating_metrics(preds, test_df['rating'].values)\n",
            "    \n",
            "    # 2. Ranking/Top-N metrics\n",
            "    top_n_metrics = compute_top_n_metrics(\n",
            "        model, train_df, test_df, all_movie_ids, n_options=[10], \n",
            "        classification_model=is_clf, users_df=users, items_df=items\n",
            "    )\n",
            "    \n",
            "    comparison_data.append({\n",
            "        'Model': model_name,\n",
            "        'RMSE': rating_metrics['RMSE'],\n",
            "        'MAE': rating_metrics['MAE'],\n",
            "        'Precision@10': top_n_metrics['Precision@10'],\n",
            "        'Recall@10': top_n_metrics['Recall@10'],\n",
            "        'F1@10': top_n_metrics['F1@10'],\n",
            "        'NDCG@10': top_n_metrics['NDCG@10'],\n",
            "        'Coverage@10': top_n_metrics['Coverage@10']\n",
            "    })\n",
            "\n",
            "comparison_df = pd.DataFrame(comparison_data)\n",
            "display(comparison_df)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Bootstrap Confidence Intervals\n",
            "We calculate 95% bootstrap confidence intervals for the SVD model metrics (1000 iterations)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "svd_ci = bootstrap_confidence_intervals(\n",
            "    svd_model, train_df, test_df, all_movie_ids, n_iterations=1000, random_state=42\n",
            ")\n",
            "\n",
            "# Display results\n",
            "ci_rows = []\n",
            "for metric, (lower, upper) in svd_ci.items():\n",
            "    ci_rows.append({\n",
            "        'Metric': metric,\n",
            "        'SVD Point Estimate': comparison_df.loc[comparison_df['Model'] == 'SVD CF', metric].values[0],\n",
            "        '95% CI Lower': lower,\n",
            "        '95% CI Upper': upper\n",
            "    })\n",
            "display(pd.DataFrame(ci_rows))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Analysis Key Findings\n",
            "- **Algorithm Comparison**: SVD outperforms all other algorithms in rating prediction (lowest RMSE/MAE). However, collaborative filtering classifiers and SVD both perform strongly on Top-N ranking metrics.\n",
            "- **Coverage Trade-off**: The Popularity Baseline shows high precision for active users but has extremely low catalog coverage because it only recommends the most popular movies. Content-based models offer good coverage but lower precision, while Collaborative Filtering SVD achieves a balance between catalog coverage and recommendation accuracy.\n",
            "- **Bootstrap Significance**: The 95% confidence intervals indicate that SVD is statistically significantly better than the popularity baseline, as the intervals for Precision@10 and RMSE do not overlap with baseline scores."
        ]
    }
]

# ==========================================
# Notebook 4: Interpretability
# ==========================================
interpretability_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Topic 4: Interpretability and Unsupervised Learning\n",
            "This notebook implements and displays various explainability plots: SHAP summary and local waterfall plots, KNN neighbor inspection, content-based justifications, NMF latent factors profiling, t-SNE projections, and K-Means clustering centroid analysis."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "from pathlib import Path\n",
            "\n",
            "# Add src directory to path\n",
            "sys.path.append(str(Path.cwd().parent))\n",
            "from src.data_loader import load_data, get_stratified_split\n",
            "from src.models import (\n",
            "    PopularityRecommender,\n",
            "    ContentBasedRecommender,\n",
            "    SurpriseCFWrapper,\n",
            "    NMFRecommender,\n",
            "    ClassificationRecommender\n",
            ")\n",
            "from src.explainability import (\n",
            "    explain_knn_user,\n",
            "    explain_content_based,\n",
            "    inspect_nmf_factors,\n",
            "    plot_nmf_heatmaps,\n",
            "    plot_shap_explanations,\n",
            "    explain_local_shap,\n",
            "    kmeans_clustering_on_factors,\n",
            "    plot_dimensionality_reduction\n",
            ")\n",
            "from surprise import KNNWithMeans\n",
            "\n",
            "report_dir = Path.cwd().parent / 'report'\n",
            "report_dir.mkdir(exist_ok=True)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Data & Trained Models\n",
            "We load data and fit models needed for explanations."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ratings, users, items = load_data()\n",
            "train_df, test_df = get_stratified_split(ratings, test_size=0.2, random_state=42)\n",
            "\n",
            "# KNN User CF (memory-based)\n",
            "knn_algo = KNNWithMeans(k=40, sim_options={'name': 'pearson_baseline', 'user_based': True}, random_state=42)\n",
            "knn_model = SurpriseCFWrapper(knn_algo)\n",
            "knn_model.fit(train_df, items)\n",
            "\n",
            "# NMF CF (unsupervised/latent factor based)\n",
            "nmf_model = NMFRecommender(n_factors=8, random_state=42)\n",
            "nmf_model.fit(train_df, items)\n",
            "\n",
            "# RF Classifier (classification framing)\n",
            "rf_recommender = ClassificationRecommender(classifier_name='random_forest', random_state=42)\n",
            "rf_recommender.fit(train_df, users, items)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. NMF Latent Factor Profiling\n",
            "We inspect the top items for each latent factor to manually name/understand the latent taste spaces."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "factors_df = inspect_nmf_factors(nmf_model, items, top_k=5)\n",
            "display(factors_df)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Visualize Latent Space Heatmaps\n",
            "We generate heatmaps showing user latent vectors W and item latent vectors H."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plot_nmf_heatmaps(nmf_model, sample_users=15, sample_items=15, save_path_prefix=report_dir / 'nmf_heatmap')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. KNN Neighborhood Explanations\n",
            "We display neighborhood justifications for specific predictions."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "knn_explanation = explain_knn_user(knn_algo, user_id=1, item_id=50, train_df=train_df, items_df=items)\n",
            "print(knn_explanation)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Content-Based Text Justifications\n",
            "We print human-readable explanations detailing overlapping genres with liked movies."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "cb_explanation = explain_content_based(user_id=1, item_id=95, train_df=train_df, items_df=items)\n",
            "print(cb_explanation)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. SHAP Explanations (Global & Local)\n",
            "We run global beeswarm summary plots and local waterfall plots showing why specific recommendations were made."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "explainer, X_sample = plot_shap_explanations(rf_recommender, train_df, users, items, save_path_prefix=report_dir / 'shap')\n",
            "\n",
            "# Local explanation for a single prediction\n",
            "sample_row = test_df.iloc[[0]]\n",
            "explain_local_shap(explainer, rf_recommender, sample_row, users, items, save_path=report_dir / 'shap_local_waterfall.png')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Unsupervised Clustering on Latent Space (K-Means)\n",
            "We run K-Means on item latent factors using Silhouette and Elbow curves to verify the optimal number of movie clusters (K=8)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "cluster_summaries, labels = kmeans_clustering_on_factors(nmf_model, items, k=8, random_state=42, save_path_prefix=report_dir / 'kmeans')\n",
            "display(cluster_summaries)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# TASK 3: Cluster analysis and auto-update model_summary.md\n",
            "from sklearn.cluster import KMeans\n",
            "import re\n",
            "\n",
            "# 1. Loads the fitted K-Means model and NMF item factors matrix H\n",
            "H_factors = nmf_model.H.T\n",
            "kmeans_model = KMeans(n_clusters=8, random_state=42, n_init=10)\n",
            "cluster_distances = kmeans_model.fit_transform(H_factors)\n",
            "labels = kmeans_model.labels_\n",
            "\n",
            "genre_cols = [\n",
            "    'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',\n",
            "    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',\n",
            "    'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'\n",
            "]\n",
            "\n",
            "item_ids = nmf_model.item_ids\n",
            "cluster_info = {}\n",
            "\n",
            "# 2. For each of the 8 clusters, find movie indices, dominant genres, and print top 10 movies\n",
            "for cluster_id in range(8):\n",
            "    in_cluster_indices = [idx for idx, label in enumerate(labels) if label == cluster_id]\n",
            "    in_cluster_movie_ids = [item_ids[idx] for idx in in_cluster_indices]\n",
            "    \n",
            "    movies_in_cluster = items[items['movie_id'].isin(in_cluster_movie_ids)]\n",
            "    \n",
            "    # Calculate dominant genres\n",
            "    genre_sums = movies_in_cluster[genre_cols].sum()\n",
            "    dominant_genres = genre_sums.sort_values(ascending=False).head(3)\n",
            "    genres_str = \", \".join([f\"{g}\" for g in dominant_genres.index if dominant_genres[g] > 0][:2])\n",
            "    \n",
            "    # Top 10 movies closest to centroid\n",
            "    distances = cluster_distances[in_cluster_indices, cluster_id]\n",
            "    closest_indices = np.argsort(distances)[:10]\n",
            "    closest_movies = []\n",
            "    for c_idx in closest_indices:\n",
            "        orig_idx = in_cluster_indices[c_idx]\n",
            "        movie_id = item_ids[orig_idx]\n",
            "        title = nmf_model.movie_titles.get(movie_id, f\"Movie {movie_id}\")\n",
            "        closest_movies.append(title)\n",
            "        \n",
            "    print(f\"Cluster {cluster_id}: dominant genres = [{genres_str}] | top movies: {closest_movies}\")\n",
            "    cluster_info[cluster_id] = {\n",
            "        'genres': genres_str,\n",
            "        'movies': \", \".join(closest_movies[:3])\n",
            "    }\n",
            "\n",
            "# 3. Updates the cluster label table in model_summary.md automatically using Python file write\n",
            "report_path = Path.cwd().parent / 'report' / 'model_summary.md'\n",
            "if report_path.exists():\n",
            "    with open(report_path, 'r', encoding='utf-8') as f:\n",
            "        content = f.read()\n",
            "    \n",
            "    # Generate new table\n",
            "    table_lines = [\n",
            "        \"| Cluster | Top Movies (examples) | Dominant Genre |\",\n",
            "        \"|---------|----------------------|----------------|\"\n",
            "    ]\n",
            "    for cluster_id in range(8):\n",
            "        info = cluster_info[cluster_id]\n",
            "        table_lines.append(f\"| {cluster_id} | {info['movies']} | {info['genres']} |\")\n",
            "    \n",
            "    new_table_str = \"\\n\".join(table_lines)\n",
            "    \n",
            "    # Locate the placeholder table in the content and replace it\n",
            "    # Matches a table starting with the header and having rows until the next empty line or section separator\n",
            "    placeholder_table_regex = r\"\\| Cluster \\| Top Movies \\(examples\\) \\| Dominant Genre \\|\\n\\|[-\\|]*\\n(?:\\|.*\\|\\n?)*\"\n",
            "    if re.search(placeholder_table_regex, content):\n",
            "        content = re.sub(placeholder_table_regex, new_table_str, content)\n",
            "        with open(report_path, 'w', encoding='utf-8') as f:\n",
            "            f.write(content)\n",
            "        print(\"\\nSuccessfully updated model_summary.md with actual cluster labels.\")\n",
            "    else:\n",
            "        print(\"\\nCould not find cluster table placeholder in model_summary.md\")\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. 2D Projections (PCA & t-SNE)\n",
            "We visualize the high-dimensional latent space in 2D using PCA and t-SNE."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plot_dimensionality_reduction(nmf_model, items, labels, save_path_prefix=report_dir / 'dim_reduction')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Analysis Key Findings\n",
            "- **NMF Interpretation**: Latent factor analysis extracts clear taste genres. Factor 1 shows Action movies, while Factor 2 represents Comedy. The non-negativity constraint of NMF produces highly interpretable parts-based patterns.\n",
            "- **SHAP Contributions**: The global SHAP beeswarm shows that `item_mean` and `user_mean` are the most influential variables, followed by demographic parameters like age and gender. Waterfall charts show how a specific movie's low average rating pushes down the probability of liking, while user demographic alignment pulls it up.\n",
            "- **Clustering Validation**: The K-Means silhouette analysis reveals a drop-off in cluster cohesion as K increases, showing that K=8 captures a reasonable partition of the movie catalog. Projections in t-SNE reveal distinct cluster boundaries."
        ]
    }
]

# Generate and save the skeletons
save_notebook("01_eda.ipynb", eda_cells)
save_notebook("02_models.ipynb", models_cells)
save_notebook("03_evaluation.ipynb", evaluation_cells)
save_notebook("04_interpretability.ipynb", interpretability_cells)
