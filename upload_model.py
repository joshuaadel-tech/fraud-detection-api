import boto3
import tarfile
import os

print("Creating model.tar.gz...")
with tarfile.open('model.tar.gz', 'w:gz') as tar:
    tar.add('model.joblib')

s3 = boto3.client('s3', region_name='us-east-1')
bucket = 'arabic-sentiment-ml-josh'

print("Uploading model to S3...")
s3.upload_file('model.tar.gz', bucket, 'model/model.tar.gz')
print("Done! Model uploaded to S3")