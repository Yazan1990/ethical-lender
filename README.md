### Ethical Lender – AI Credit Risk Decision System

## Project Overview

Ethical Lender is an end-to-end machine learning system designed for credit risk assessment in BNPL and digital lending environments.

The system combines predictive modeling, behavioral feature engineering, explainable AI, and business decision logic to support safer and more transparent lending decisions.

## Business Problem

Lending platforms face a critical trade-off:

Approving too many users → increased default risk
Rejecting too many users → loss of revenue and customers

This project aims to balance risk control and business growth using data-driven decision-making.

## Solution Approach

The system improves traditional credit scoring by:

Engineering behavioral financial features
Training an XGBoost model for risk prediction
Optimizing decision thresholds based on business risk
Introducing a decision engine (Approve / Review / Reject)
Applying SHAP for explainable AI outputs

## System Architecture

The system is structured into modular components:

Data ingestion & preprocessing layer (SQLite)
Feature engineering pipeline
Machine learning model (XGBoost)
Business decision engine
Explainability layer (SHAP)
Interactive application (Streamlit)

## How It Works

User data → Feature Engineering → ML Model → Risk Probability → Decision Engine → Explainable Output (SHAP)

## Model Performance
Accuracy: 78%
Recall (risky customers): 52%

Focus:
Optimized for detecting high-risk customers while maintaining business balance, not just maximizing accuracy.

## Feature Engineering

Key behavioral financial indicators include:

Repayment consistency patterns
Financial stress indicators
Credit utilization ratio
Recent stress score (most influential feature)

## Decision Logic

Instead of binary classification, the system uses a 3-level decision policy:

#Approve → Low risk customers
#Review → Medium risk (manual evaluation required)
#Reject → High risk customers

This reflects real-world banking workflows.

## Explainability (SHAP)

SHAP is used to interpret model predictions by:

Identifying key drivers of credit risk
Providing transparency for business users
Supporting regulatory and compliance requirements

## Tech Stack

Python
Pandas, NumPy
Scikit-learn
XGBoost
SHAP
SQLite
Streamlit
Plotly
Docker

## Quick Start

1. Install dependencies
pip install -r requirements.txt
2. Run the application
streamlit run app.py

## Key Highlights

End-to-end ML pipeline (data → model → deployment)
Behavioral feature engineering for credit risk modeling
Explainable AI using SHAP
Real-world banking decision logic (Approve / Review / Reject)
Production-style architecture with modular design

## Docker Support

The application is fully containerized using Docker to ensure:

Reproducible environments
Easier deployment
Consistent dependency management
Portable execution across systems

## Future Improvements

Real-time API integration for scoring
Model monitoring & drift detection
Multi-market BNPL scalability
Continuous retraining pipeline (MLOps)
Cloud deployment (AWS / Azure)

## Author

Yazan Hamed
Data Science & Machine Learning – Ironhack Bootcamp Project -  16-05-2026