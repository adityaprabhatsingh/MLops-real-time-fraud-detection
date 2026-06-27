import pandas as pd
import pathlib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def run_baseline():
    # 1. Dynamically locate the dataset in the SAME folder as this script
    print("📥 Locating local dataset...")
    current_dir = pathlib.Path(__file__).parent.resolve()
    file_path = current_dir / "creditcard.csv"
    
    # Quick safety check
    if not file_path.exists():
        print(f"❌ Error: Could not find '{file_path}'")
        print("Please ensure 'creditcard.csv' is inside the 'fraud-detection-mlops' folder.")
        return

    print(f"✅ Found dataset at: {file_path}")

    df = pd.read_csv(file_path)

    # ADD THIS LINE TO DEBUG:
    print("Columns in dataset:", df.columns.tolist())

    # Automatically handle Kaggle's 'Class' column or synthetic 'is_fraud' column
    target_col = 'is_fraud' if 'is_fraud' in df.columns else 'Class'
    
    # 2. Separate features and target
    print("⚙️ Preparing features and target...")
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 3. Stratified Train/Test Split
    print("🔀 Splitting data (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 4. Train Model
    print("🤖 Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. Evaluate
    print("📊 Evaluating performance...")
    predictions = model.predict(X_test)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    run_baseline()