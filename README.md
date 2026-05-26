# Invoice Expense Classification API

## Overview

This project is a Machine Learning-powered REST API that classifies invoice or expense text into predefined business expense categories.

The API is built using **FastAPI** and uses **TF-IDF Vectorization + Logistic Regression** for text classification.

---

# Objective

Automatically classify invoice text into categories such as:

* Logistics
* Office Supplies
* Cloud/Software
* Utilities
* Travel
* Inventory

---

# Tech Stack

* Python
* FastAPI
* Scikit-learn
* Pandas
* NumPy
* Uvicorn

---

# Machine Learning Approach

The project uses:

* **TF-IDF Vectorization**

  * Converts invoice text into numerical feature vectors.

* **Logistic Regression**

  * Performs multiclass text classification.

This approach is lightweight, fast, and effective for small to medium-sized NLP classification tasks.

---

# Project Structure

```bash
invoice-expense-classifier/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── Dockerfile
├── model.pkl
├── data/
│   └── training_data.csv
│
└── tests/
    └── test_api.py
```

---

# Supported Categories

| Category        |
| --------------- |
| Logistics       |
| Office Supplies |
| Cloud/Software  |
| Utilities       |
| Travel          |
| Inventory       |

---

# Installation

## 1. Clone Repository

```bash
git clone <your-github-repository-url>
cd invoice-expense-classifier
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\\Scripts\\activate
```

### Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Training the Model

Run the training script:

```bash
python train.py
```

This generates:

* `model.pkl`
* Trained ML model

---

# Running the API

Start FastAPI server:

```bash
uvicorn app:app --reload
```

Server will run on:

```bash
http://127.0.0.1:8000
```

---

# Swagger Documentation

FastAPI automatically provides API documentation.

Open in browser:

```bash
http://127.0.0.1:8000/docs
```

---

# API Endpoint

## POST /predict

### Request

```json
{
  "text": "AWS monthly cloud hosting bill"
}
```

---

### Response

```json
{
  "category": "Cloud/Software",
  "confidence": 0.31
}
```

---

# Example Predictions

| Invoice Text              | Predicted Category |
| ------------------------- | ------------------ |
| Blue Dart courier charges | Logistics          |
| AWS cloud hosting bill    | Cloud/Software     |
| Flight ticket booking     | Travel             |
| Printer paper purchase    | Office Supplies    |
| Electricity bill          | Utilities          |
| Warehouse stock purchase  | Inventory          |

---

# Testing API Using CURL

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d "{\"text\":\"Blue Dart courier charges for warehouse delivery\"}"
```

---

# Running Unit Tests

```bash
pytest
```

---

# Docker Setup

## Build Docker Image

```bash
docker build -t invoice-classifier .
```

## Run Docker Container

```bash
docker run -p 8000:8000 invoice-classifier
```

---

# Sample Dataset

The training dataset contains invoice text and corresponding categories.

Example:

```csv
text,category
AWS monthly cloud hosting bill,Cloud/Software
Blue Dart courier charges,Logistics
Flight tickets for business meeting,Travel
```

---

# Future Improvements

* Larger training dataset
* Transformer-based NLP models
* Database integration
* Authentication and security
* CI/CD deployment pipeline
* Cloud deployment using AWS/GCP/Azure

---

# Why TF-IDF + Logistic Regression?

This combination is:

* Lightweight
* Fast to train
* Easy to interpret
* Effective for small NLP datasets

---

# Author

Ajay Rajput

---

# License

This project is for assessment and educational purposes.
