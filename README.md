# Movie Box Office Revenue Predictor

A machine-learning application that predicts estimated movie box-office revenue from six inputs.

## Project structure

- `train.py` — trains and saves the scikit-learn preprocessing/model pipeline.
- `main.py` — FastAPI prediction backend (`/health` and `/predict`).
- `streamlit_app.py` — Streamlit frontend.
- `tmdb dataset.csv` — dataset used for training and dropdown options.
- `model.joblib` — trained model artifact.
- `requirements.txt` — Python dependencies.

## Run locally

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install packages:

```bash
pip install -r requirements.txt
```

Train the model (only needed if `model.joblib` is missing or you want to retrain):

```bash
python train.py
```

Start the FastAPI backend in terminal 1:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Check the backend:

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`

Start the Streamlit frontend in terminal 2:

```bash
streamlit run streamlit_app.py
```

Streamlit normally opens at `http://localhost:8501`.

## Deployment

Deploy the FastAPI backend and Streamlit frontend as **two separate services**.

### FastAPI backend on Render

- Create a new Render Web Service from the project repository.
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Add environment variable `FRONTEND_ORIGIN` with the deployed Streamlit app origin if you want browser-origin CORS restrictions. The Streamlit Python server makes the API request server-side, so CORS is generally not needed for that request.

### Streamlit frontend

You can deploy the frontend on Streamlit Community Cloud, connected to the same GitHub repository.

- Main file path: `streamlit_app.py`
- Add `PREDICTION_API_URL` in the Streamlit app's Secrets or environment configuration, with the full Render backend prediction URL, for example `https://YOUR-BACKEND.onrender.com/predict`.
- Ensure `tmdb dataset.csv` is included in the deployed repository because the app reads it to populate exact dataset dropdown values.

If deploying Streamlit on a separate host, configure its environment variable as:

```text
PREDICTION_API_URL=https://YOUR-BACKEND.onrender.com/predict
```

Do not include a trailing slash after `/predict`.

## Input features

- `budget`
- `runtime`
- `genre`
- `original_language`
- `production_country`
- `release_year`

The genre, language, and production-country dropdown options are loaded from the CSV dataset.
