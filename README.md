# 👁️ AetherVision

### End-to-End Computer Vision System for Cat vs Dog Image Classification

AetherVision is an end-to-end Computer Vision project that takes an image from dataset validation all the way to real-time inference through a **FastAPI backend** and an interactive **Streamlit dashboard**.

The project demonstrates how a deep-learning model can be transformed from a training experiment into a complete ML application.

---

## 🚀 Project Overview

AetherVision uses **EfficientNet-B0** with transfer learning to classify images into:

- 🐱 Cat
- 🐶 Dog

The complete pipeline includes:

```text
Raw Dataset
     ↓
Dataset Validation
     ↓
Preprocessing & Transforms
     ↓
EfficientNet-B0
     ↓
Training
     ↓
Validation
     ↓
Checkpoint Management
     ↓
Model Evaluation
     ↓
Inference
     ↓
FastAPI
     ↓
Streamlit Dashboard
✨ Key Features
🧹 Dataset validation and corrupted-image detection
🖼️ Image preprocessing and augmentation
🧠 EfficientNet-B0 transfer learning
⚡ Apple MPS acceleration for local training/inference
💾 Best and latest model checkpointing
📊 Training and validation metrics
🔍 Single-image inference
🚀 FastAPI prediction API
📚 Automatic Swagger/OpenAPI documentation
🎨 Interactive Streamlit dashboard
🧪 Python module and pipeline testing
🔐 Git repository hygiene and security checks
🧠 Model
EfficientNet-B0

AetherVision uses EfficientNet-B0 as the image classification backbone.

The pretrained classification head is replaced with a custom layer for the two target classes:

EfficientNet-B0
      ↓
Feature Extraction
      ↓
Custom Classification Layer
      ↓
2 Classes
      ↓
Cat / Dog

Transfer learning allows the project to start from a pretrained visual representation rather than learning every visual feature from scratch.

📊 Model Performance
Metric	Result
Model	EfficientNet-B0
Task	Binary Image Classification
Classes	Cat / Dog
Validation Accuracy	97.08%
Test Accuracy	97.72%
Training Device	Apple MPS
Framework	PyTorch

Performance values are based on the completed local evaluation run.

⚡ Hardware Acceleration

The project was developed and tested locally using Apple's MPS backend through PyTorch.

CPU
 ↓
PyTorch
 ↓
MPS
 ↓
Apple GPU acceleration
 ↓
EfficientNet-B0

For portable deployment, the application can also run using CPU-based inference.

🏗️ Project Architecture
                    AETHERVISION
                         │
                         ▼
                  Dataset Pipeline
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
         Train Dataset        Validation Dataset
              │                     │
              └──────────┬──────────┘
                         ▼
                  Preprocessing
                         │
                         ▼
                  EfficientNet-B0
                         │
                         ▼
                     Training
                         │
                         ▼
                  Checkpoint Manager
                    │          │
                    ▼          ▼
               Best Model   Latest Model
                    │
                    ▼
                  Evaluation
                    │
                    ▼
                 Inference
                    │
             ┌──────┴──────┐
             ▼             ▼
          FastAPI       Streamlit
             │             │
             └──────┬──────┘
                    ▼
             Final Prediction
📁 Project Structure
AetherVision/
│
├── api/
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
│
├── augmentation/
│
├── configs/
│   ├── dashboard.yaml
│   ├── dataset.yaml
│   ├── inference.yaml
│   ├── model.yaml
│   └── training.yaml
│
├── dashboard/
│   ├── app.py
│   ├── assets/
│   ├── components/
│   └── pages/
│
├── datasets/
│   ├── README.md
│   ├── metadata/
│   ├── processed/
│   └── cache/
│
├── deployment/
│   ├── Dockerfile
│   └── docker-compose.yml
│
├── docs/
│   ├── api/
│   ├── architecture/
│   └── images/
│
├── evaluation/
│   ├── confusion_matrix.py
│   ├── metrics.py
│   ├── reports.py
│   └── visualization.py
│
├── inference/
│   ├── image_inference.py
│   ├── predict.py
│   ├── video_inference.py
│   └── webcam.py
│
├── models/
│   ├── classification/
│   ├── detection/
│   ├── segmentation/
│   └── model_factory.py
│
├── preprocessing/
│   ├── data_loader.py
│   ├── dataset_detector.py
│   ├── dataset_explorer.py
│   ├── dataset_loader.py
│   ├── dataset_splitter.py
│   ├── dataset_validator.py
│   ├── explorer.py
│   └── transforms.py
│
├── training/
│   ├── checkpoint_manager.py
│   └── trainer.py
│
├── utils/
│   ├── config.py
│   ├── helpers.py
│   └── logger.py
│
├── requirements.txt
├── README.md
└── LICENSE
🛠️ Tech Stack
Machine Learning
Python
PyTorch
TorchVision
EfficientNet-B0
NumPy
Pandas
Scikit-learn
Computer Vision
Pillow
Image preprocessing
Image augmentation
Dataset validation
Backend
FastAPI
Uvicorn
Pydantic
Swagger / OpenAPI
Frontend
Streamlit
Development
Git
GitHub
Virtual environments
YAML configuration
⚙️ Configuration

Training parameters are maintained through:

configs/training.yaml

Example:

training:
  epochs: 25
  batch_size: 32
  learning_rate: 0.001
  optimizer: Adam
  scheduler: CosineAnnealingLR
  early_stopping: true
  patience: 5
  num_workers: 4
  device: auto
  save_best_only: true

This keeps training configuration separate from the Python training logic.

💾 Checkpoint Management

AetherVision maintains two important checkpoints:

artifacts/checkpoints/
├── best_model.pth
└── latest_model.pth
Best Model

Stores the model that achieved the best validation performance.

Latest Model

Stores the most recently completed training checkpoint.

This allows training to be monitored and models to be restored without losing previous progress.

🔍 Inference

AetherVision can classify individual images using the trained model.

Example:

python -m inference.predict path/to/image.jpg

The system processes the image and returns the predicted class and confidence.

Example:

Prediction : DOG
Confidence : 98.42%
🚀 FastAPI

AetherVision exposes the trained model through a REST API.

Start the API:

source venv/bin/activate
uvicorn api.main:app --reload

The API runs at:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs
🔮 Prediction API
Endpoint
POST /predict

Upload an image and the API returns the model prediction.

Example response:

{
  "class_name": "dog",
  "confidence": 0.9842,
  "device": "mps"
}
🎨 Streamlit Dashboard

AetherVision includes an interactive web interface for image classification.

Start the dashboard:

source venv/bin/activate
streamlit run dashboard/app.py

Open:

http://localhost:8501

The dashboard allows users to:

Upload an image
Preview the image
Send it to the prediction API
View the predicted class
View confidence
View the inference device
🧪 Testing

The project contains tests for important components including:

test_checkpoint.py
test_config.py
test_data_loader.py
test_detector.py
test_explorer.py
test_image_integrity.py
test_model_factory.py
test_trainer.py
test_training_step.py
test_transforms.py
test_validator.py

Python syntax can also be checked with:

python -m py_compile \
api/main.py \
api/routes.py \
api/schemas.py \
inference/predict.py \
training/trainer.py \
training/checkpoint_manager.py \
dashboard/app.py
🔐 Security

AetherVision does not require API keys for its current local setup.

The project also avoids committing:

.env
venv/
datasets/
cache files
temporary files

The local FastAPI development server runs on:

127.0.0.1

For public deployment, additional security measures such as authentication, HTTPS, rate limiting, request-size limits, and production CORS configuration should be added.

📈 What I Learned

This project was designed to go beyond simply training a neural network.

Through AetherVision, the complete ML lifecycle was implemented:

Data
 ↓
Preprocessing
 ↓
Model Development
 ↓
Training
 ↓
Validation
 ↓
Checkpointing
 ↓
Evaluation
 ↓
Inference
 ↓
API
 ↓
Application
Core concepts practiced
Transfer Learning
CNN-based image classification
EfficientNet architecture
PyTorch training loops
GPU/MPS acceleration
Configuration management
Checkpoint management
Model serving
REST APIs
Swagger/OpenAPI
Streamlit applications
ML project organization
Git/GitHub workflow
Basic ML security practices
🔮 Future Improvements

Possible future extensions include:

Dockerized deployment
CI/CD pipeline
ML experiment tracking
Model registry
Automated retraining
Prediction history
Model monitoring
Authentication
Rate limiting
Cloud deployment
NVIDIA CUDA deployment
Multi-class classification
Object detection
Model performance monitoring
🎯 Project Goal

The goal of AetherVision is to demonstrate how a computer-vision model can evolve from a training experiment into a complete, usable machine-learning application.

                    MODEL
                      │
                      ▼
              ┌───────────────┐
              │   AetherVision │
              └───────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
       FastAPI                Streamlit
          │                       │
          └───────────┬───────────┘
                      ▼
                 REAL USER
📌 Status

AetherVision — Completed ✅

The complete local ML pipeline, model serving API, interactive dashboard, evaluation workflow, and GitHub repository have been implemented and tested.

👨‍💻 Author

Nikhitha

Built as a hands-on Computer Vision and Machine Learning engineering project.

⭐ If you found this project useful, consider giving the repository a star.


