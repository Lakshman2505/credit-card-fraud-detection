import unittest
import os
import sys

# Add src folder to python path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from data_processing import load_raw_data, preprocess_dataframe, get_train_test_data, preprocess_single_transaction
from models import train_and_evaluate_model

class TestFraudDetectionPipeline(unittest.TestCase):

    def test_load_and_preprocess(self):
        """Test that data can be loaded and preprocessed without errors."""
        df = load_raw_data(nrows=1000)
        self.assertEqual(len(df), 1000)
        
        X, y, feature_cols = preprocess_dataframe(df)
        self.assertEqual(len(X), 1000)
        self.assertEqual(len(y), 1000)
        self.assertTrue('distance_km' in X.columns)
        self.assertTrue('age' in X.columns)
        self.assertTrue('hour_sin' in X.columns)
        self.assertTrue('amt_log' in X.columns)
        self.assertTrue('gender_F' in X.columns)
        self.assertTrue('gender_M' in X.columns)

    def test_downsampling_and_split(self):
        """Test that stratified split and downsampling ratios function correctly."""
        # Using a small subset of data for testing downsampling functions
        # Standard downsample_10 splits train/test and samples legit instances.
        X_train, X_test, y_train, y_test, feature_cols = get_train_test_data(
            sampling_strategy='downsample_1',
            test_size=0.2,
            random_state=42
        )
        
        # Test scaled shapes
        self.assertEqual(X_train.shape[1], len(feature_cols))
        self.assertEqual(X_test.shape[1], len(feature_cols))
        
        # Since it is 1:1 downsample, fraud count should equal legit count in train set
        fraud_train = (y_train == 1).sum()
        legit_train = (y_train == 0).sum()
        self.assertEqual(fraud_train, legit_train)

    def test_model_training_and_metrics(self):
        """Test model training and metric generation logic for Decision Trees."""
        X_train, X_test, y_train, y_test, feature_cols = get_train_test_data(
            sampling_strategy='downsample_1',
            test_size=0.2,
            random_state=42
        )
        
        hyperparams = {'max_depth': 5, 'min_samples_split': 2}
        metadata = train_and_evaluate_model(
            X_train, X_test, y_train, y_test, feature_cols, 'decision_tree', hyperparams
        )
        
        self.assertEqual(metadata['algorithm'], 'decision_tree')
        self.assertTrue('accuracy' in metadata['metrics'])
        self.assertTrue('f1' in metadata['metrics'])
        self.assertTrue('roc_auc' in metadata['metrics'])
        self.assertTrue('tn' in metadata['confusion_matrix'])
        self.assertTrue(len(metadata['roc_curve']) > 0)
        self.assertTrue(len(metadata['feature_importances']) > 0)

    def test_single_prediction(self):
        """Test preprocessing and predicting for a custom transaction record."""
        # Train a model first to generate scaler and metadata files
        X_train, X_test, y_train, y_test, feature_cols = get_train_test_data(
            sampling_strategy='downsample_1',
            test_size=0.2,
            random_state=42
        )
        train_and_evaluate_model(
            X_train, X_test, y_train, y_test, feature_cols, 'logistic_regression', {'C': 1.0, 'class_weight': 'balanced'}
        )
        
        # Fake single transaction
        tx_data = {
            'amt': 125.50,
            'category': 'shopping_net',
            'gender': 'F',
            'age': 34,
            'hour': 23,
            'day_of_week': 4,
            'distance_km': 15.6
        }
        
        X_single = preprocess_single_transaction(tx_data)
        self.assertEqual(X_single.shape[0], 1)
        self.assertEqual(X_single.shape[1], len(feature_cols))

if __name__ == '__main__':
    unittest.main()
