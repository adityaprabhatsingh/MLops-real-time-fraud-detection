import pandas as pd
import pathlib
import mlflow
from prefect import task, flow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib

# TASK 1: Load Data (With a built-in retry mechanism!)
@task(name="Load and Preprocess Data", retries=2, retry_delay_seconds=5)
def load_data():
    current_dir = pathlib.Path(__file__).parent.resolve()
    file_path = current_dir / "creditcard.csv"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Could not find '{file_path}'")
        
    df = pd.read_csv(file_path)
    target_col = 'is_fraud' if 'is_fraud' in df.columns else 'Class'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

# TASK 2: Split Data
@task(name="Split Data")
def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

# TASK 3: Train Model & Track with MLflow
@task(name="Train and Log Model")
def train_and_log(X_train, X_test, y_train, y_test, n_estimators=100):
    mlflow.set_experiment("Fraud-Detection-Experiment")
    
    with mlflow.start_run(run_name="Prefect_Automated_Run"):
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        model.fit(X_train, y_train)

        # --- NEW CODE: Save the model to a local file ---
        current_dir = pathlib.Path(__file__).parent.resolve()
        model_path = current_dir / "model.pkl"
        joblib.dump(model, model_path)
        print(f"💾 Model saved locally to {model_path}")
        # -----------------------------------------------

        predictions = model.predict(X_test)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        return model

# THE FLOW: Orchestrating the tasks together
@flow(name="Real-Time Fraud Training Pipeline", log_prints=True)
def fraud_training_pipeline():
    print("🚀 Starting Automated Training Pipeline...")
    
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print("🤖 Training model and logging to MLflow...")
    model = train_and_log(X_train, X_test, y_train, y_test)
    
    print("✅ Pipeline executed successfully!")

if __name__ == "__main__":
    fraud_training_pipeline()