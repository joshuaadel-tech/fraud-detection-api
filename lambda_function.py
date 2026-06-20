"""
Lambda Function: Fraud Detection API Bridge
---------------------------------------------
Receives a JSON request (via API Gateway) containing transaction features,
converts it to CSV, invokes the SageMaker endpoint, and returns a JSON response.

Expected input (API Gateway proxy event body):
{
    "features": [Time, V1, V2, ..., V28, Amount]   # 30 numbers total
}

Returns:
{
    "prediction": "Fraud" | "Legit",
    "class": 1 | 0
}

Environment Variable required:
    ENDPOINT_NAME = "sagemaker-scikit-learn-2026-06-19-23-33-22-396"
"""

import json
import os
import boto3

runtime = boto3.client("sagemaker-runtime")
ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]


def lambda_handler(event, context):
    try:
        # API Gateway sends the body as a JSON string
        body = json.loads(event.get("body", "{}"))
        features = body.get("features")

        if not features or not isinstance(features, list):
            return _response(400, {"error": "Missing or invalid 'features' array"})

        if len(features) != 30:
            return _response(
                400,
                {"error": f"Expected 30 features (Time, V1-V28, Amount), got {len(features)}"}
            )

        # Convert features list to a CSV line (no header, matches inference.py)
        csv_line = ",".join(map(str, features))

        # Call the SageMaker endpoint
        sm_response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="text/csv",
            Body=csv_line
        )

        result = sm_response["Body"].read().decode("utf-8").strip()
        predicted_class = int(float(result))  # handles "0", "1", "0.0", etc.

        return _response(200, {
            "prediction": "Fraud" if predicted_class == 1 else "Legit",
            "class": predicted_class
        })

    except Exception as e:
        return _response(500, {"error": str(e)})


def _response(status_code, body_dict):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*"  # allows calling from a browser/frontend
        },
        "body": json.dumps(body_dict)
    }
