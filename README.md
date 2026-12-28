# Youtube-Sentiment-Insights

## Windows setup

Use Python 3.12 for this pinned dependency set. In particular, MLflow 2.17.0 requires PyArrow below 18, and PyArrow 17 has no Python 3.14 Windows wheel, so pip tries to build it from source instead.

Install Python 3.12, then run these commands from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the pipeline

The pipeline uses local MLflow tracking and stores model artifacts in the AWS S3
bucket `s3://mlflow-bucket-d2027` by default. Configure AWS credentials before
running the pipeline:

```powershell
aws configure
dvc repro
```

Enter valid AWS credentials when prompted and use `ap-south-1` as the region.
Do not paste credentials in source files or commit them to Git.

Use `MLFLOW_TRACKING_URI` to override the tracking server and
`MLFLOW_ARTIFACT_ROOT` to override the S3 bucket. Example:

```powershell
$env:MLFLOW_TRACKING_URI = "http://<mlflow-server>:5000"
$env:MLFLOW_ARTIFACT_ROOT = "s3://your-bucket-name"
```

## Run the FastAPI service

From the project root, activate the virtual environment and start the API:

```powershell
.\.venv\Scripts\Activate.ps1
python fast_api\app.py
```

The sentiment API listens on port `8000`, separately from the MLflow server on
port `5000`. Open `http://127.0.0.1:8000/docs` to view and try the API endpoints.
For EC2, run this app on the instance with the model files available in the
project root, and allow inbound TCP port `8000` in the instance security group.