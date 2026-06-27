import pandas as pd
import pathlib
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score

def run_training():
    # 1. Set up an MLflow Experiment
    mlflow.set_experiment("Fraud-Detection-Experiment")

    print("📥 Locating local dataset...")
    current_dir = pathlib.Path(__file__).parent.resolve()
    file_path = current_dir / "creditcard.csv"
    
    if not file_path.exists():
        print(f"❌ Error: Could not find '{file_path}'")
        return

    df = pd.read_csv(file_path)
    target_col = 'is_fraud' if 'is_fraud' in df.columns else 'Class'
    
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Define hyperparameters upfront so we can log them
    test_size = 0.2
    n_estimators = 100
    random_state = 42

    print("🔀 Splitting data (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 2. Start MLflow tracking run
    with mlflow.start_run(run_name="Baseline_RandomForest"):
        print("🤖 Training Random Forest model...")
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        model.fit(X_train, y_train)

        print("📊 Evaluating performance...")
        predictions = model.predict(X_test)
        
        # Calculate specific metrics for highly imbalanced data
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        # 3. Log Hyperparameters to MLflow
        print("📝 Logging parameters and metrics to MLflow...")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("model_type", "RandomForest")

        # 4. Log Metrics to MLflow
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        print("\n✅ Training complete! Run 'mlflow ui' in your terminal to see the results.")

if __name__ == "__main__":
    run_training()