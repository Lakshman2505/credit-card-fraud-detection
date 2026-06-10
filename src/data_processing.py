import os
import zipfile
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Constants
DATASET_PATH = r"C:\Users\Lakshman\Downloads\fraudTest.csv.zip"
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# List of expected categories for one-hot encoding consistency
CATEGORIES = [
    'gas_transport', 'grocery_pos', 'home', 'shopping_pos', 
    'kids_pets', 'shopping_net', 'entertainment', 'personal_care', 
    'food_dining', 'health_fitness', 'misc_pos', 'misc_net', 
    'grocery_net', 'travel'
]

GENDERS = ['F', 'M']

# Feature lists
NUMERICAL_COLS = ['amt_log', 'distance_km', 'age', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']

def haversine_np(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points on the Earth
    in kilometers using vectorised operations.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6367 * c
    return km

def load_raw_data(nrows=None):
    """Loads raw data from zip file."""
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset zip file not found at {DATASET_PATH}")
        
    with zipfile.ZipFile(DATASET_PATH, 'r') as z:
        filename = z.namelist()[0]
        with z.open(filename) as f:
            # Load only required columns to optimize memory
            cols = ['amt', 'lat', 'long', 'merch_lat', 'merch_long', 'category', 
                    'gender', 'dob', 'trans_date_trans_time', 'is_fraud']
            df = pd.read_csv(f, usecols=cols, nrows=nrows)
            return df

def preprocess_dataframe(df):
    """Applies feature engineering to the raw dataframe."""
    df = df.copy()
    
    # 1. Distance
    df['distance_km'] = haversine_np(df['lat'], df['long'], df['merch_lat'], df['merch_long'])
    
    # Convert dates
    trans_time = pd.to_datetime(df['trans_date_trans_time'])
    dob = pd.to_datetime(df['dob'])
    
    # 2. Age
    df['age'] = trans_time.dt.year - dob.dt.year
    
    # 3. Hour and Day of Week
    df['hour'] = trans_time.dt.hour
    df['day_of_week'] = trans_time.dt.dayofweek
    
    # 4. Cyclic encoding for hour and day of week
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7.0)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7.0)
    
    # 5. Log-amount transformation
    df['amt_log'] = np.log1p(df['amt'])
    
    # 6. One-hot encoding categories manually to guarantee structure
    for cat in CATEGORIES:
        col_name = f"category_{cat}"
        df[col_name] = (df['category'] == cat).astype(int)
        
    # 7. One-hot encoding gender
    for g in GENDERS:
        col_name = f"gender_{g}"
        df[col_name] = (df['gender'] == g).astype(int)
        
    # Construct final feature matrix columns list
    feature_cols = NUMERICAL_COLS.copy()
    feature_cols += [f"category_{cat}" for cat in CATEGORIES]
    feature_cols += [f"gender_{g}" for g in GENDERS]
    
    X = df[feature_cols]
    y = df['is_fraud']
    
    return X, y, feature_cols

def get_train_test_data(sampling_strategy='downsample_10', test_size=0.2, random_state=42):
    """
    Loads data, engineers features, splits into train/test, and applies downsampling if specified.
    Returns X_train, X_test, y_train, y_test, and feature_cols.
    """
    df = load_raw_data()
    X, y, feature_cols = preprocess_dataframe(df)
    
    # Split BEFORE resampling to prevent data leakage!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Reset indices to make downsampling logic cleaner
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    
    # Apply downsampling on training set only
    if sampling_strategy == 'downsample_1':
        # 1:1 Ratio (equal fraud and legitimate)
        fraud_indices = y_train[y_train == 1].index
        legit_indices = y_train[y_train == 0].index
        
        # Sample legit indices to match fraud count
        sampled_legit_indices = np.random.choice(legit_indices, size=len(fraud_indices), replace=False)
        keep_indices = np.concatenate([fraud_indices, sampled_legit_indices])
        
        X_train = X_train.loc[keep_indices]
        y_train = y_train.loc[keep_indices]
        
    elif sampling_strategy == 'downsample_10':
        # 1:10 Ratio (1 fraud to 10 legitimate)
        fraud_indices = y_train[y_train == 1].index
        legit_indices = y_train[y_train == 0].index
        
        target_legit_count = min(len(fraud_indices) * 10, len(legit_indices))
        sampled_legit_indices = np.random.choice(legit_indices, size=target_legit_count, replace=False)
        keep_indices = np.concatenate([fraud_indices, sampled_legit_indices])
        
        X_train = X_train.loc[keep_indices]
        y_train = y_train.loc[keep_indices]
        
    # If sampling_strategy is 'full', we keep the full training dataset
    
    # Scale features
    scaler = StandardScaler()
    
    # Fit scaler on numerical columns of training set
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[NUMERICAL_COLS] = scaler.fit_transform(X_train[NUMERICAL_COLS])
    X_test_scaled[NUMERICAL_COLS] = scaler.transform(X_test[NUMERICAL_COLS])
    
    # Ensure assets directory exists
    os.makedirs(ASSETS_DIR, exist_ok=True)
    
    # Save the scaler and feature lists for prediction time
    with open(os.path.join(ASSETS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
        
    with open(os.path.join(ASSETS_DIR, "feature_metadata.pkl"), "wb") as f:
        pickle.dump({
            'feature_cols': feature_cols,
            'numerical_cols': NUMERICAL_COLS,
            'categories': CATEGORIES,
            'genders': GENDERS
        }, f)
        
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols

def preprocess_single_transaction(tx_data):
    """
    Preprocesses a single transaction dictionary for prediction.
    tx_data should contain keys:
    - 'amt': float
    - 'category': str (one of CATEGORIES)
    - 'gender': str ('F' or 'M')
    - 'age': float/int
    - 'hour': int (0-23)
    - 'day_of_week': int (0-6)
    - 'distance_km': float (calculated on the frontend or details provided)
    """
    # Load scaling and metadata assets
    scaler_path = os.path.join(ASSETS_DIR, "scaler.pkl")
    meta_path = os.path.join(ASSETS_DIR, "feature_metadata.pkl")
    
    if not os.path.exists(scaler_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("Preprocessing assets not found. Please train a model first.")
        
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
        
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
        
    # Build raw dictionary matching what preprocess_dataframe expects
    tx_df = pd.DataFrame([tx_data])
    
    # Compute cyclic variables
    tx_df['hour_sin'] = np.sin(2 * np.pi * tx_df['hour'] / 24.0)
    tx_df['hour_cos'] = np.cos(2 * np.pi * tx_df['hour'] / 24.0)
    tx_df['day_sin'] = np.sin(2 * np.pi * tx_df['day_of_week'] / 7.0)
    tx_df['day_cos'] = np.cos(2 * np.pi * tx_df['day_of_week'] / 7.0)
    
    # Log transformation
    tx_df['amt_log'] = np.log1p(tx_df['amt'])
    
    # One-hot encode category
    for cat in meta['categories']:
        col_name = f"category_{cat}"
        tx_df[col_name] = (tx_df['category'] == cat).astype(int)
        
    # One-hot encode gender
    for g in meta['genders']:
        col_name = f"gender_{g}"
        tx_df[col_name] = (tx_df['gender'] == g).astype(int)
        
    # Select feature columns in correct order
    X_single = tx_df[meta['feature_cols']].copy()
    
    # Scale numerical columns
    X_single[meta['numerical_cols']] = scaler.transform(X_single[meta['numerical_cols']])
    
    return X_single
