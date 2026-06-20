import boto3
import sagemaker
from sagemaker.sklearn.model import SKLearnModel

role = 'arn:aws:iam::252159217982:role/sagemaker-execution-role'
bucket = 'arabic-sentiment-ml-josh'

model = SKLearnModel(
    model_data=f's3://{bucket}/model/model.tar.gz',
    role=role,
    framework_version='1.2-1',
    py_version='py3',
    entry_point='inference.py'
)

print("Deploying endpoint...")
predictor = model.deploy(
    initial_instance_count=1,
    instance_type='ml.t2.medium'
)

print(f"Endpoint: {predictor.endpoint_name}")