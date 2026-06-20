# 🚨 Fraud Detection API

An end-to-end **Credit Card Fraud Detection REST API**, built and deployed entirely on AWS using SageMaker, Lambda, and API Gateway. A client sends transaction data, and the API responds in real-time with a fraud prediction.

Built as part of the **AWS: Becoming a Machine Learning Engineer** certification path (Manara).

---

## 📌 Overview

This project trains a machine learning model to detect fraudulent credit card transactions and exposes it as a public REST API, with a fully serverless architecture on AWS:

```
Client (JSON request)
        │
        ▼
API Gateway (REST API)
        │
        ▼
AWS Lambda (request handler)
        │
        ▼
SageMaker Endpoint (RandomForest model)
        │
        ▼
JSON Response → { "prediction": "Fraud" | "Legit", "class": 1 | 0 }
```

---

## 🏗️ Architecture

| Layer | Service | Role |
|-------|---------|------|
| Storage | Amazon S3 | Stores the dataset and trained model artifact (`model.tar.gz`) |
| Training | Local Python (scikit-learn) | Trains the RandomForest classifier |
| Hosting | Amazon SageMaker | Hosts the model as a real-time inference endpoint |
| Compute | AWS Lambda | Bridges API requests to the SageMaker endpoint |
| Networking | Amazon API Gateway | Exposes a public REST API |
| Monitoring | Amazon CloudWatch | Logs and tracks endpoint/Lambda activity |

---

## 📊 Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Total transactions:** 284,807
- **Fraud cases:** 492 (0.17%)
- **Features:** 30 — `Time`, `Amount`, and 28 PCA-anonymized features (`V1`–`V28`)
- **Target:** `Class` (`0` = Legit, `1` = Fraud)

---

## 🤖 Model

- **Algorithm:** `RandomForestClassifier` (100 estimators, scikit-learn)
- **Train/test split:** 80/20, stratified to preserve the fraud ratio

### Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Legit (0) | 1.00 | 1.00 | 1.00 |
| Fraud (1) | 0.94 | 0.82 | 0.87 |
| **Accuracy** | | | **0.9996** |

> The model catches ~82% of fraudulent transactions while maintaining a very low false-positive rate on legitimate ones — a realistic trade-off for an imbalanced fraud dataset.

---

## 🔌 API Usage

**Endpoint:**
```
POST https://dihuvzt1fl.execute-api.us-east-1.amazonaws.com/prod/predict
```

**Request body** — a JSON array of 30 features, in order: `Time, V1, V2, ..., V28, Amount`

```json
{
  "features": [0, -1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 0.462388, 0.239599, 0.098698, 0.363787, 0.090794, -0.551600, -0.617801, -0.991390, -0.311169, 1.468177, -0.470401, 0.207971, 0.025791, 0.403993, 0.251412, -0.018307, 0.277838, -0.110474, 0.066928, 0.128539, -0.189115, 0.133558, -0.021053, 149.62]
}
```

**Response:**
```json
{
  "prediction": "Legit",
  "class": 0
}
```

### Example with curl

```bash
curl -X POST https://dihuvzt1fl.execute-api.us-east-1.amazonaws.com/prod/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0,-1.359807,-0.072781,2.536347,1.378155,-0.338321,0.462388,0.239599,0.098698,0.363787,0.090794,-0.551600,-0.617801,-0.991390,-0.311169,1.468177,-0.470401,0.207971,0.025791,0.403993,0.251412,-0.018307,0.277838,-0.110474,0.066928,0.128539,-0.189115,0.133558,-0.021053,149.62]}'
```

### Example with Python

```python
import requests

url = "https://dihuvzt1fl.execute-api.us-east-1.amazonaws.com/prod/predict"
payload = {"features": [0, -1.359807, -0.072781, 2.536347, 1.378155, -0.338321,
                         0.462388, 0.239599, 0.098698, 0.363787, 0.090794, -0.551600,
                         -0.617801, -0.991390, -0.311169, 1.468177, -0.470401, 0.207971,
                         0.025791, 0.403993, 0.251412, -0.018307, 0.277838, -0.110474,
                         0.066928, 0.128539, -0.189115, 0.133558, -0.021053, 149.62]}

response = requests.post(url, json=payload)
print(response.json())
```

---

## 📁 Project Structure

```
fraud-detection-api/
├── train.py              # Trains the RandomForestClassifier and saves model.joblib
├── upload_model.py        # Packages model.joblib into model.tar.gz and uploads to S3
├── deploy.py               # Deploys the model to a SageMaker real-time endpoint
├── inference.py            # SageMaker inference handler (model_fn, input_fn, predict_fn, output_fn)
├── lambda_function.py      # AWS Lambda handler bridging API Gateway and the SageMaker endpoint
├── test_endpoint.py        # Script to test the deployed SageMaker endpoint directly
└── README.md
```

---

## ⚙️ Setup & Reproduction

### 1. Train the model
```bash
pip install scikit-learn==1.2.2 joblib pandas numpy
python train.py
```

### 2. Package and upload to S3
```bash
pip install boto3
python upload_model.py
```

### 3. Deploy to SageMaker
```bash
pip install "sagemaker<3.0"
python deploy.py
```

### 4. Create the Lambda function
- Runtime: Python 3.11
- Set environment variable `ENDPOINT_NAME` to your deployed SageMaker endpoint name
- Attach an IAM policy granting `sagemaker:InvokeEndpoint` on your endpoint ARN

### 5. Connect API Gateway
- Create a REST API → resource `/predict` → `POST` method
- Integration type: Lambda Function (proxy integration enabled)
- Deploy to a stage (e.g. `prod`)

---

## 🛠️ Tech Stack

- **ML:** Python, scikit-learn, pandas, joblib
- **Cloud:** Amazon SageMaker, AWS Lambda, Amazon API Gateway, Amazon S3, AWS IAM, Amazon CloudWatch
- **Region:** `us-east-1` (N. Virginia)

---

## 🔮 Future Improvements

- [ ] Add CloudWatch alarms for endpoint latency and error rate
- [ ] Add API key / usage plan for rate-limiting on API Gateway
- [ ] Experiment with XGBoost or a cost-sensitive classifier to improve fraud recall
- [ ] Add a simple frontend (form) to submit transactions for testing
- [ ] CI/CD pipeline for automatic retraining and redeployment

---

## 👤 Author

**Joshua Ishak**
Project completed as part of the **AWS: Becoming a Machine Learning Engineer** path on Manara.
