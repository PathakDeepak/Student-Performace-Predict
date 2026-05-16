import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model():
    try:
        # Load data
        data_path = os.path.join('..', 'data', 'student_scores.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        df = pd.read_csv(data_path)
        logging.info(f"Loaded data with {len(df)} rows.")

        # Prepare features and target
        features = ['StudyHours', 'PreviousScore', 'SleepHours']
        target = 'FinalScore'
        X = df[features]
        y = df[target]

        # Split data (though for simplicity, we'll train on all; in production, use train/test)
        # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        # For this demo, train on full data
        X_train, y_train = X, y

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        logging.info("Model trained successfully.")

        # Save model
        model_path = os.path.join('..', 'model', 'model.pkl')
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        logging.info(f"Model saved to {model_path}.")

    except Exception as e:
        logging.error(f"Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    train_model()
