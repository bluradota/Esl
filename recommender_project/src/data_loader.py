import os
import zipfile
import urllib.request
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Define constants
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ZIP_PATH = DATA_DIR / "ml-100k.zip"
EXTRACT_DIR = DATA_DIR / "ml-100k"

def download_and_extract_data(url=DATA_URL, target_dir=DATA_DIR):
    """Downloads and extracts MovieLens 100k zip file if not already present."""
    target_dir.mkdir(parents=True, exist_ok=True)
    
    if not ZIP_PATH.exists():
        print(f"Downloading MovieLens 100k dataset from {url}...")
        urllib.request.urlretrieve(url, ZIP_PATH)
        print("Download complete.")
    
    if not EXTRACT_DIR.exists():
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
        print("Extraction complete.")
    else:
        print("Dataset already downloaded and extracted.")

def load_data():
    """Loads ratings, items, and users tables into pandas DataFrames."""
    download_and_extract_data()
    
    # Load ratings (u.data)
    # columns: user_id, item_id, rating, timestamp
    ratings_path = EXTRACT_DIR / "u.data"
    ratings_cols = ['user_id', 'item_id', 'rating', 'timestamp']
    ratings = pd.read_csv(ratings_path, sep='\t', names=ratings_cols, engine='python')
    print(f"Loaded ratings: {ratings.shape}")
    
    # Load users (u.user)
    # columns: user_id, age, gender, occupation, zip_code
    users_path = EXTRACT_DIR / "u.user"
    users_cols = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
    users = pd.read_csv(users_path, sep='|', names=users_cols, engine='python')
    print(f"Loaded users: {users.shape}")
    
    # Load items (u.item)
    # columns: movie_id, movie_title, release_date, video_release_date, IMDb_URL, and 19 genres
    items_path = EXTRACT_DIR / "u.item"
    genre_cols = [
        'unknown', 'Action', 'Adventure', 'Animation', 'Childrens', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film_Noir', 'Horror',
        'Musical', 'Mystery', 'Romance', 'Sci_Fi', 'Thriller', 'War', 'Western'
    ]
    items_cols = [
        'movie_id', 'movie_title', 'release_date', 'video_release_date',
        'IMDb_URL'
    ] + genre_cols
    
    # Using Latin-1 (ISO-8859-1) encoding as MovieLens u.item contains non-ascii characters
    items = pd.read_csv(items_path, sep='|', names=items_cols, encoding='ISO-8859-1', engine='python')
    print(f"Loaded items (movies): {items.shape}")
    
    return ratings, users, items

def get_stratified_split(ratings, test_size=0.2, random_state=42):
    """Performs 80/20 train/test split stratified by user_id.
    
    This ensures that every user has rating instances in both train and test sets,
    which is essential for user-based evaluation metrics.
    """
    print(f"Creating stratified split (test_size={test_size})...")
    train_list = []
    test_list = []
    
    for user_id, group in ratings.groupby('user_id'):
        if len(group) >= 2:
            train_g, test_g = train_test_split(
                group,
                test_size=test_size,
                random_state=random_state,
                shuffle=True
            )
        else:
            train_g, test_g = group, group.iloc[0:0]
        train_list.append(train_g)
        test_list.append(test_g)
        
    train_df = pd.concat(train_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True)
    
    print(f"Train split size: {train_df.shape[0]}")
    print(f"Test split size: {test_df.shape[0]}")
    return train_df, test_df

if __name__ == "__main__":
    ratings, users, items = load_data()
    train_df, test_df = get_stratified_split(ratings)
