# 🛡️ MLOps Real-Time Fraud Detection


A production-grade pipeline designed to detect fraudulent credit card transactions. This project demonstrates the complete lifecycle of a Machine Learning model, from raw data processing to containerized deployment.

<img width="1015" height="553" alt="Screenshot 2026-07-24 at 4 32 04 PM" src="https://github.com/user-attachments/assets/d349324c-ca5f-47eb-a6bb-02a0c7e2bcc0" />

## 🏗️ Architecture
The project follows a modular MLOps lifecycle:

<img width="800" height="312" alt="Screenshot 2026-07-24 at 4 38 38 PM" src="https://github.com/user-attachments/assets/94e4ff5c-7eb9-42ae-a771-08606f221acb" />

1. **Experimentation:** Random Forest classifier trained on imbalanced datasets.
2. **Versioning:** MLflow for tracking parameters, metrics, and model artifacts.
3. **Orchestration:** Prefect for automated, self-healing training workflows.
4. **Serving:** High-performance FastAPI endpoint for real-time inference.
5. **Deployment:** Docker container for isolated, portable production environments.



## 🚀 Getting Started

### Prerequisites
- Docker Desktop
- Python 3.11+
- Git
  
<img width="788" height="303" alt="Screenshot 2026-07-24 at 4 41 41 PM" src="https://github.com/user-attachments/assets/1b3a634b-7918-43cf-959a-ac1b3e8e2f6c" />

### Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/adityaprabhatsingh/MLops-real-time-fraud-detection.git](https://github.com/adityaprabhatsingh/MLops-real-time-fraud-detection.git)
   cd mlops-real-time-fraud-detection
Create and activate a virtual environment:

Bash
python -m venv venv
source venv/bin/activate
Install dependencies:

Bash
pip install -r requirements.txt
## 🛠️ Usage
Training Pipeline: Run python train_pipeline.py to trigger the Prefect flow.

Track Experiments: Run mlflow ui to view metrics.

Serve Model: Build and run the Docker container:

Bash
docker build -t fraud-api:v1 .
docker run -p 8000:8000 fraud-api:v1
## 📊 Performance
The model is evaluated using Precision and Recall to account for extreme class imbalance in financial datasets.

<img width="807" height="429" alt="Screenshot 2026-07-24 at 4 38 18 PM" src="https://github.com/user-attachments/assets/1c5d4b08-b33c-4a8f-a841-7b056d12af9e" />


### 3. Final Step to Upload
Since you have already done the work, just run these commands in your terminal to push your project to GitHub:

1. **Create a new repository** on your GitHub account (do not initialize with README or License).
2. Run these commands in your project folder:
   
   git init
   git add .
   git commit -m "Initial commit: Production-grade MLOps Fraud Detection"
   git branch -M main
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/MLops-real-time-fraud-detection.git
   git push -u origin main


   <img width="834" height="428" alt="Screenshot 2026-07-24 at 4 37 41 PM" src="https://github.com/user-attachments/assets/b3719f4a-b9a8-49c8-ad07-39cf9b7cf8ca" />

