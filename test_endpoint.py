"""
Test script for the deployed Fraud Detection SageMaker endpoint.
Sends a few sample rows (one legit, one fraud if available) and prints predictions.
"""

import boto3
import pandas as pd

ENDPOINT_NAME = "sagemaker-scikit-learn-2026-06-19-23-33-22-396"
REGION = "us-east-1"

runtime = boto3.client("sagemaker-runtime", region_name=REGION)

# -----------------------------
# Load a few sample rows from the dataset
# -----------------------------
df = pd.read_csv("creditcard.csv")

# Grab one legit transaction and one fraud transaction (if it exists)
legit_sample = df[df["Class"] == 0].drop(columns=["Class"]).iloc[0]
fraud_samples = df[df["Class"] == 1]

samples = [("Legit (expected 0)", legit_sample)]

# Test multiple fraud samples (up to 10) to see the real detection rate
n_fraud_to_test = min(10, len(fraud_samples))
for i in range(n_fraud_to_test):
    fraud_sample = fraud_samples.drop(columns=["Class"]).iloc[i]
    samples.append((f"Fraud #{i+1} (expected 1)", fraud_sample))

# -----------------------------
# Send each sample to the endpoint
# -----------------------------
for label, row in samples:
    csv_line = ",".join(map(str, row.values))

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="text/csv",
        Body=csv_line
    )

    result = response["Body"].read().decode("utf-8")
    print(f"{label} -> Model predicted: {result}")
