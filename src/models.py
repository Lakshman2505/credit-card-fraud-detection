import os
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, roc_curve
)

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(ASSETS_DIR, exist_ok=True)

def train_and_evaluate_model(X_train, X_test, y_train, y_test, feature_cols, algorithm, hyperparams):
    """
    Trains the chosen model, evaluates it, saves it to disk, and returns the evaluation metrics.
    """
    start_time = time.time()
    
    # Instantiate the classifier
    if algorithm == 'logistic_regression':
        C = float(hyperparams.get('C', 1.0))
        class_weight = hyperparams.get('class_weight', None)
        if class_weight == 'none':
            class_weight = None
            
        model = LogisticRegression(
            C=C, 
            class_weight=class_weight, 
            random_state=42, 
            max_iter=1000,
            n_jobs=-1
        )
        
    elif algorithm == 'decision_tree':
        max_depth = hyperparams.get('max_depth', 10)
        if max_depth == 'none' or max_depth is None:
            max_depth = None
        else:
            max_depth = int(max_depth)
            
        min_samples_split = int(hyperparams.get('min_samples_split', 2))
        
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        
    elif algorithm == 'random_forest':
        n_estimators = int(hyperparams.get('n_estimators', 100))
        max_depth = hyperparams.get('max_depth', 10)
        if max_depth == 'none' or max_depth is None:
            max_depth = None
        else:
            max_depth = int(max_depth)
            
        class_weight = hyperparams.get('class_weight', None)
        if class_weight == 'none':
            class_weight = None
            
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
        
    # Train
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Generate ROC Curve and downsample it to max 100 points
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    if len(fpr) > 100:
        indices = np.linspace(0, len(fpr) - 1, 100, dtype=int)
        fpr = fpr[indices]
        tpr = tpr[indices]
    roc_points = [{'fpr': float(f), 'tpr': float(t)} for f, t in zip(fpr, tpr)]
    
    # Feature Importances
    feature_importances = []
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        for name, imp in zip(feature_cols, importances):
            feature_importances.append({
                'feature': name,
                'importance': float(imp),
                'direction': 1 # strictly positive for tree splits
            })
    elif hasattr(model, 'coef_'):
        coefs = model.coef_[0]
        for name, coef in zip(feature_cols, coefs):
            feature_importances.append({
                'feature': name,
                'importance': float(abs(coef)),
                'direction': 1 if coef >= 0 else -1
            })
            
    # Sort by absolute importance and take top 15
    feature_importances = sorted(feature_importances, key=lambda x: x['importance'], reverse=True)[:15]
    
    # Save the model to disk
    model_path = os.path.join(ASSETS_DIR, "active_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    # Save training metadata
    metadata = {
        'algorithm': algorithm,
        'hyperparams': hyperparams,
        'training_time': training_time,
        'metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'roc_auc': float(roc_auc)
        },
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'roc_curve': roc_points,
        'feature_importances': feature_importances,
        'timestamp': time.time()
    }
    
    metadata_path = os.path.join(ASSETS_DIR, "model_metadata.pkl")
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)
        
    return metadata

def get_active_model_details():
    """Returns metadata for the currently trained active model."""
    metadata_path = os.path.join(ASSETS_DIR, "model_metadata.pkl")
    if not os.path.exists(metadata_path):
        return None
        
    with open(metadata_path, "rb") as f:
        return pickle.load(f)

def load_active_model():
    """Loads the active model binary from disk."""
    model_path = os.path.join(ASSETS_DIR, "active_model.pkl")
    if not os.path.exists(model_path):
        return None
        
    with open(model_path, "rb") as f:
        return pickle.load(f)
