# Airline Passenger Satisfaction — End-to-End ML & React Web App

An end-to-end machine learning project trained on **129,880** airline passenger survey records to predict passenger satisfaction (`Satisfied` vs. `Neutral or Dissatisfied`), served through a **FastAPI** inference backend and an interactive **React + Vite** web application.

## Project Structure

```text
Airline_website/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw dataset (129,880 rows x 24 columns)
├── notebooks/
│   └── ml_pipeline.py                       # Complete 11-step ML pipeline
├── eda_charts/                              # Saved EDA, ROC, confusion matrix & importance PNGs
├── models/                                  # Saved best model, scaler, encoders & metadata
├── backend/
│   ├── main.py                              # FastAPI prediction & health API
│   └── requirements.txt                     # Backend Python dependencies
├── frontend/                                # React + Vite interactive predictor UI
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── index.css
├── requirements.txt                         # Full project Python dependencies
└── README.md
```

## Setup & Installation

### 1. Python Environment (ML Pipeline & Backend)

From the project root:

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (Steps 1–11)

```powershell
python notebooks/ml_pipeline.py
```

This cleans the data, generates all EDA and evaluation charts in `eda_charts/`, trains all 4 classifiers, compares them, and saves the winning model (`XGBoost`) plus preprocessing artifacts into `models/`.

### 3. Run the FastAPI Backend

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- Prediction endpoint: `POST http://localhost:8000/predict`

### 4. Run the React Frontend (Vite)

If Node.js is on your `PATH`:

```powershell
cd frontend
npm install
npm run dev
```

*(If `node`/`npm` is not installed globally on this Windows machine, use the portable Node.js LTS included in `.tools\nodejs` via `npm.cmd`:)*

```powershell
$env:PATH = "D:\Airline_website\.tools\nodejs;$env:PATH"
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173` in your browser.

---

## Model Comparison (80/20 Stratified Test Set — 25,976 Rows)

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Winner)** | **0.9743** | **0.9656** | 0.0087 | **0.9743** | **0.9459** | **0.9599** | **0.9954** |
| Random Forest | 0.9677 | 0.9583 | 0.0094 | 0.9629 | 0.9404 | 0.9515 | 0.9928 |
| Decision Tree | 0.9546 | 0.9483 | 0.0063 | 0.9543 | 0.9252 | 0.9395 | 0.9864 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

- **Winner:** **XGBoost** achieved the highest test accuracy (**96.56%**) and ROC-AUC (**0.9954**).
- **Overfitting / Underfitting Check:** All four models have a train-to-test accuracy gap under 1% (max gap `0.0094`) and strong test performance (`0.8773–0.9656`), confirming no overfitting or underfitting.

---

## Top Satisfaction Drivers (Step 11 Summary)

Across both **XGBoost** (winner) and **Random Forest**, **Online Boarding** (`0.3006` importance in XGBoost; `0.1943` in Random Forest) is the single strongest driver of passenger satisfaction, reinforcing its `0.502` linear correlation in EDA. **In-flight Wifi Service** (`0.1141` in XGBoost; `0.1467` in Random Forest) and **In-flight Entertainment** (`0.0565` / `0.0689`) follow closely, showing that digital convenience and onboard connectivity strongly shape passenger sentiment. Travel context also plays a decisive role: **Type of Travel (`Personal` vs. `Business`)** (`0.1619` / `0.1191`) and **Cabin Class (`Economy` vs. `Business`)** (`0.0716` / `0.0873`) reflect the wide satisfaction gap observed in EDA (`58.37%` for Business travel vs. `10.13%` for Personal, and `69.44%` for Business class vs. `18.77%` for Economy). **Customer Type (`Returning` vs. `First-time`)** (`0.0667` / `0.0405`) is another key contextual signal, as returning flyers report nearly double the satisfaction rate of first-time passengers (`47.81%` vs. `23.97%`). Physical comfort factors—specifically **Seat Comfort**, **Cleanliness**, **Leg Room Service**, and **On-board Service**—provide secondary but meaningful lifts, while **Check-in Service** and **Ease of Online Booking** round out the pre-flight experience. Overall, improving digital boarding/booking friction, onboard Wi-Fi reliability, and in-flight entertainment yields the highest return on passenger satisfaction.
