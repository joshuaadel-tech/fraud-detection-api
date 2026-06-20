import joblib
import os
import numpy as np
import pandas as pd
from io import StringIO

def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, 'model.joblib'))
    return model

def input_fn(request_body, content_type):
    if content_type == 'text/csv':
        df = pd.read_csv(StringIO(request_body), header=None)
        return df
    raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data, model):
    prediction = model.predict(input_data)
    return prediction

def output_fn(prediction, accept):
    return str(prediction[0])