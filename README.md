# Credit Card Fraud Detection (XGBoost + FastAPI)

An end-to-end machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset and serves real-time predictions via a **FastAPI** REST API.

## Key Features
- **Imbalance Handling:** Uses stratified train-test splitting and class weighting (`scale_pos_weight`) to effectively detect rare fraud cases (<0.2% of transactions).
- **Imbalance-Aware Evaluation:** Evaluates model performance using **PR-AUC**, **ROC-AUC**, **Precision**, **Recall**, and **F1-Score** rather than misleading raw accuracy.
- **Model Persistence:** Exports the trained XGBoost classifier in its native JSON format (`xgb_fraud_model.json`) for fast, portable loading.
- **Real-Time Inference API:** Serves predictions through a FastAPI `/predict` endpoint with Pydantic input validation and interactive Swagger UI documentation.

## Tech Stack
- **Language:** Python
- **Machine Learning & Data:** XGBoost, Scikit-learn, Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **API & Deployment:** FastAPI, Uvicorn, Pydantic

## Project Structure
```text
├── train_xgboost.ipynb      # Data preprocessing, XGBoost training, evaluation & plots
├── xgb_fraud_model.json     # Saved XGBoost model artifact
├── app.py                   # FastAPI application for real-time fraud scoring
└── README.md


### Clone the Repository
```bash
git clone https://github.com/atulyaprasad8-spec/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```


### Sample Response
```json
{
  "is_fraud": true,
  "fraud_probability": 0.9842
}
```


## How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost fastapi uvicorn
```

### 2. Start the Server
```bash
python -m uvicorn app:app --reload
```
Open `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)` in your browser to test the API.
