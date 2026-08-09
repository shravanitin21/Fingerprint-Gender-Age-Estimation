# Fingerprint Gender & Age Group Estimation

A machine learning-based web application that analyzes fingerprint images to predict **gender** and estimate an **age group**. The application is built using Python, Flask, OpenCV, Scikit-image, Scikit-learn, MongoDB, and a web-based frontend. 

## Project Overview

This project provides a fingerprint analysis system where users can:

- Register and log in securely
- Upload fingerprint images
- Predict gender from fingerprint texture features
- Estimate an age group using fingerprint ridge characteristics
- View prediction confidence
- View previous prediction history
- View a personal dashboard with prediction statistics
- Generate prediction reports
- Clear prediction history

## Features

### User Authentication
- User registration and login
- Password hashing using Werkzeug
- Session-based authentication
- Sensitive credentials stored using environment variables

### Fingerprint Analysis
- Image preprocessing using OpenCV
- GLCM-based texture feature extraction
- Statistical feature extraction
- Machine learning-based gender classification
- Confidence score calculation
- Heuristic-based age-group estimation

### Prediction History
- Prediction results are stored in MongoDB
- Users can view their previous predictions
- Dashboard displays prediction statistics
- Individual prediction reports can be generated

## Machine Learning Approach

### Gender Classification

Fingerprint images are preprocessed and texture features are extracted using the **Gray-Level Co-occurrence Matrix (GLCM)**.

The following GLCM properties are used:

- Contrast
- Correlation
- Energy
- Homogeneity

Additional statistical features are also extracted, including:

- Mean
- Standard deviation
- Variance
- Median
- Minimum and maximum intensity
- 25th and 75th percentiles
- Texture energy

The extracted features are scaled using a trained scaler and passed to the trained gender classification model.

### Age Group Estimation

Age group estimation is implemented using a heuristic approach based on fingerprint ridge characteristics.

The system calculates ridge pixel density after image thresholding and assigns the fingerprint to one of the following age groups:

- 0–18
- 19–30
- 31–45
- 46+

> Note: The age-group estimation is a heuristic implementation and should not be considered a medically or scientifically validated age prediction model.

## Dataset

### SOCOFing – Sokoto Coventry Fingerprint Dataset

The project uses fingerprint images from the **SOCOFing dataset**.

- Real fingerprint images were used.
- Altered and obfuscated fingerprint samples were excluded.
- Images were categorized into Male and Female classes using the gender information available in the dataset metadata.
- The dataset was used for developing the fingerprint-based gender classification component.

The original dataset is **not included in this repository** because of its size and dataset distribution considerations.

## Technologies Used

### Backend
- Python
- Flask
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Joblib

### Database
- MongoDB
- PyMongo

### Frontend
- HTML
- CSS
- JavaScript
- Jinja2 Templates

### Machine Learning
- GLCM Texture Features
- Feature Scaling
- Machine Learning Classification
- Heuristic Age Group Estimation

## Project Structure

```text
Fingerprint-Gender-Age-Estimation/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── backend/
│   ├── __init__.py
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── train_model.py
│   │
│   └── models/
│       ├── gender_model.pkl
│       └── scaler.pkl
│
└── frontend/
    ├── static/
    │   ├── css/
    │   │   └── style.css
    │   └── js/
    │       └── main.js
    │
    └── templates/
        ├── home.html
        ├── login.html
        ├── predict.html
        ├── register.html
        ├── report.html
        └── user_dashboard.html
