# Hair Classifier - Serverless ML with AWS Lambda

A serverless machine learning application that classifies hair styles in images using ONNX Runtime and AWS Lambda. This project demonstrates how to deploy deep learning models as serverless functions using Docker containers.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Testing](#testing)
- [Deployment](#deployment)
- [License](#license)

## 🎯 Overview

This project implements a serverless hair style classifier using:
- **ONNX Runtime** for efficient model inference
- **AWS Lambda** for serverless compute
- **Docker** for containerization
- **PIL/Pillow** for image processing

The application accepts an image URL and returns a prediction score indicating the likelihood of the image containing a specific hair style.

## ✨ Features

- 🚀 **Serverless Architecture**: Runs on AWS Lambda with automatic scaling
- ⚡ **Cold Start Optimization**: Model loaded once outside the handler function
- 🐳 **Docker Containerized**: Easy deployment and consistent environment
- 🖼️ **URL-based Input**: Accepts image URLs for classification
- 🔧 **Preprocessing Pipeline**: Includes ImageNet normalization and proper image formatting
- 📊 **ONNX Format**: Uses optimized ONNX model for fast inference

## 🏗️ Architecture

```
┌─────────────┐      ┌──────────────────┐      ┌─────────────┐
│   Client    │─────▶│  AWS Lambda      │─────▶│ ONNX Model  │
│  (API Call) │      │  (Docker)        │      │  Inference  │
└─────────────┘      └──────────────────┘      └─────────────┘
                             │
                             ▼
                     ┌──────────────┐
                     │  Return      │
                     │  Prediction  │
                     └──────────────┘
```

## 📦 Prerequisites

- Docker installed and running
- Python 3.8+ (for local testing)
- AWS account (for cloud deployment)
- Required Python packages:
  - `onnxruntime`
  - `numpy`
  - `pillow`
  - `requests` (for testing)

## 🔧 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/tnotstar/machine-learning-zoomcamp_2025_09-serverless_homework.git
   cd machine-learning-zoomcamp_2025_09-serverless_homework
   ```

2. **Build the Docker image**:
   ```bash
   docker build -t hair-classifier .
   ```

## 🚀 Usage

### Local Testing

1. **Start the Lambda container locally**:
   ```bash
   ./deploy-local.sh
   ```
   Or manually:
   ```bash
   docker run -it --rm -p 8080:8080 hair-classifier
   ```

2. **Test the endpoint**:
   ```bash
   python test.py
   ```

   Or use curl:
   ```bash
   curl -X POST http://localhost:8080/2015-03-31/functions/function/invocations \
     -H "Content-Type: application/json" \
     -d '{"url": "http://bit.ly/mlbookcamp-pants"}'
   ```

### AWS Lambda Deployment

1. **Push to AWS ECR**:
   ```bash
   # Authenticate Docker to ECR
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

   # Tag and push
   docker tag hair-classifier:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/hair-classifier:latest
   docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/hair-classifier:latest
   ```

2. **Create Lambda function** from the ECR image in AWS Console

3. **Configure Lambda**:
   - Memory: 1024 MB (recommended)
   - Timeout: 30 seconds
   - Environment: Container image

## 📁 Project Structure

```
.
├── lambda_function.py      # Main Lambda handler and prediction logic
├── Dockerfile              # Container definition
├── deploy-local.sh         # Local deployment script
├── test.py                 # Testing script
├── test.ipynb             # Jupyter notebook for exploration
├── README.md              # Project documentation
└── LICENSE                # License file
```

### Key Files

- **`lambda_function.py`**: Contains the Lambda handler, image preprocessing, and ONNX inference logic
- **`Dockerfile`**: Defines the container with ONNX Runtime and dependencies
- **`test.py`**: Simple test script to verify the Lambda function works locally
- **`deploy-local.sh`**: Bash script to build and run the container locally

## 🔍 How It Works

### Image Preprocessing Pipeline

1. **Download**: Fetches image from provided URL
2. **Resize**: Resizes to 200x200 pixels (target size)
3. **RGB Conversion**: Ensures image is in RGB format
4. **Normalization**: Applies ImageNet normalization:
   - Mean: [0.485, 0.456, 0.406]
   - Std: [0.229, 0.224, 0.225]
5. **Format Conversion**: Transforms from HWC to CHW (PyTorch format)
6. **Batch Dimension**: Adds batch dimension for model input

### Model Inference

The ONNX model (`hair_classifier_empty.onnx`) processes the preprocessed image and returns a prediction score between 0 and 1, indicating the confidence of the classification.

### Lambda Handler

```python
def lambda_handler(event, context):
    url = event['url']
    result = predict(url)
    return result
```

The handler expects an event with a `url` field containing the image URL to classify.

## 🧪 Testing

### Test with Sample Image

```python
import requests

url = 'http://localhost:8080/2015-03-31/functions/function/invocations'
request = {"url": "http://bit.ly/mlbookcamp-pants"}
result = requests.post(url, json=request).json()
print(result)
```

### Expected Output

The function returns a float value representing the prediction score (e.g., `0.8234567`).

## 🌐 Deployment

### Prerequisites for AWS Deployment

1. AWS CLI configured with appropriate credentials
2. ECR repository created
3. IAM role with Lambda execution permissions

### Steps

1. Build and push Docker image to ECR
2. Create Lambda function from container image
3. Configure API Gateway (optional) for HTTP access
4. Set up appropriate IAM policies

### Environment Variables (Optional)

You can configure the following environment variables:
- `MODEL_NAME`: Path to the ONNX model file (default: `hair_classifier_empty.onnx`)

## 🎓 Learning Objectives

This project demonstrates:
- Deploying ML models as serverless functions
- Optimizing Lambda cold starts by loading models outside handlers
- Using ONNX Runtime for cross-platform model deployment
- Containerizing ML applications with Docker
- Image preprocessing for deep learning models
- Working with AWS Lambda and container images

## 📝 Notes

- The model is loaded once during container initialization to optimize cold starts
- Image preprocessing follows PyTorch/ImageNet conventions
- The target image size is 200x200 pixels
- The model returns a single float value as prediction

## 🤝 Contributing

This project is part of the Machine Learning Zoomcamp 2025 (Module 9 - Serverless). Feel free to fork and experiment!

## 📄 License

See [LICENSE](LICENSE) file for details.

## 🔗 Related Resources

- [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- [ONNX Runtime Documentation](https://onnxruntime.ai/)
- [AWS Lambda Container Images](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html)

---

**Project**: Machine Learning Zoomcamp 2025 - Module 9 (Serverless)  
**Repository**: [machine-learning-zoomcamp_2025_09-serverless_homework](https://github.com/tnotstar/machine-learning-zoomcamp_2025_09-serverless_homework)
