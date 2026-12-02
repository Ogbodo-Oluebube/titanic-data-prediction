# 🚢 Titanic Survival Predictor

An end-to-end machine learning project that predicts whether a passenger would have survived the Titanic disaster. A scikit-learn pipeline is trained in a Jupyter notebook, served by a FastAPI backend, and used through a Streamlit interface.

| | Link |
|---|---|
| **Live API** | https://titanic-data-prediction.vercel.app (interactive docs at `/docs`) |
| **Web app** | _add your Streamlit Community Cloud link here_ |

<!-- Add a screenshot: save it as docs/screenshot.png and uncomment the next line -->
<!-- ![App screenshot](docs/screenshot.png) -->

## Features

- Predicts `Survived` or `Did not survive` from basic passenger details
- One saved scikit-learn pipeline, so preprocessing is identical in training and prediction
- FastAPI backend with input validation on the numeric fields and automatic interactive docs
- Streamlit form that sends passenger details to the API and shows the result

## Tech stack

Python 3.12 · pandas · scikit-learn · FastAPI · Streamlit · Vercel · Streamlit Community Cloud

## Project structure

```
.
|-- backend/
|   |-- main.py                        # FastAPI application
|   |-- models/titanic_pipeline.pkl    # Saved preprocessing + model pipeline
|   `-- requirements.txt
|-- frontend/
|   |-- app.py                         # Streamlit interface
|   `-- requirements.txt
    -- .env.example
|-- sample_data/titanic_dataset.csv
|-- titanic_survival_pred.ipynb        # Analysis and model training
`-- README.md
```

## Model and results

The notebook inspects and prepares the data, then builds a single pipeline:

- **Numeric features** (`Age`, `SibSp`, `Parch`, `Fare`): median imputation and standard scaling
- **Categorical features** (`Pclass`, `Sex`, `Embarked`): most-frequent imputation and one-hot encoding
- **Classifier:** logistic regression
- **Not used as features:** `PassengerId`, `Name`, `Ticket`, `Cabin`

Evaluation uses a stratified 80/20 train-test split plus five-fold cross-validation on the training portion.

| Metric | Result |
|---|---|
| Test accuracy | 83.24% |
| Cross-validation accuracy (mean, 5-fold) | 78.65% |
| Survivor recall (test set) | 75% |
| Non-survivor recall (test set) | 88% |

The cross-validation figure is the more conservative estimate; the test score benefits from one particular split. These results apply to this dataset only.

## Run locally

Requires Python 3.12. Commands are shown for Windows PowerShell and macOS/Linux.

### 1. Start the API

The API loads the model using a path relative to the `backend` folder, so start it from inside `backend`.

```bash
cd backend
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

The API runs at http://127.0.0.1:8000 and Swagger docs are at http://127.0.0.1:8000/docs.

### 2. Start the web app

In a second terminal from the project root:

```bash
cd frontend
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a file named `frontend/.env` containing:

```
API_URL=http://127.0.0.1:8000
```

`.env` is git-ignored, so keep it local. Then start Streamlit:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal, enter passenger details and click **Predict Survival**.

## API reference

### `GET /`

Health check. Returns `{"message": "Titanic Survival Prediction API is running!"}`.

### `POST /predict`

| Field | Type | Rules |
|---|---|---|
| `Pclass` | integer | 1, 2 or 3 |
| `Sex` | string | `male` or `female` |
| `Age` | number, optional | 0 to 100 (imputed if omitted) |
| `SibSp` | integer | 0 or more |
| `Parch` | integer | 0 or more |
| `Fare` | number | 0 or more |
| `Cabin` | string, optional | Accepted but not used by the model |
| `Embarked` | string, optional | `S`, `C` or `Q` (imputed if omitted) |

Example (macOS/Linux shells and Git Bash):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"}'
```

PowerShell:

```powershell
$body = @{
    Pclass = 3
    Sex = "male"
    Age = 22
    SibSp = 1
    Parch = 0
    Fare = 7.25
    Embarked = "S"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "prediction": 0,
  "result": "Did not survive"
}
```

`prediction` is `1` for survived and `0` for did not survive. Numeric fields outside the allowed ranges return HTTP 422 with details of the problem. `Sex` and `Embarked` are accepted as plain text, so use only the values listed above.

## Deployment

The app runs as two services. Deploy the API first, because the frontend needs its URL.

**API on Vercel**

1. Import the repository into Vercel.
2. Set **Root Directory** to `backend`.
3. Use Python 3.12 and deploy. Check `/` and `/docs` on the resulting URL.

**Web app on Streamlit Community Cloud**

1. Create an app from this repository with entrypoint `frontend/app.py` and Python 3.12.
2. In **Secrets**, add the base URL of the API (no `/predict`):

   ```toml
   API_URL = "https://titanic-data-prediction.vercel.app"
   ```

   The app reads `API_URL` from the environment first (local `.env`), then from Streamlit secrets.

3. Deploy, submit a sample passenger, and confirm a prediction appears. The first request can be slow while the API wakes up.

**Keep versions in sync:** `backend/requirements.txt` should pin the same scikit-learn version that was used to save `titanic_pipeline.pkl`. If you retrain with a different version, update the pin and re-save the pipeline.

## Dataset

The classic Titanic passenger dataset (891 records) from [Kaggle's Titanic competition](https://www.kaggle.com/c/titanic), included in `sample_data/`. It has missing values, mainly in `Age`, `Cabin` and `Embarked`.

## Limitations

- Only 891 records: fine for a learning project, but not evidence of performance on other populations.
- The API returns a class label, not a probability, so it says nothing about how confident the model is for an individual passenger.
- Survivor recall (75%) is lower than non-survivor recall (88%), so some survivors are missed.
- Cabin is collected by the interface and accepted by the API but is not used by the model. Name and ticket are not used either.
- The public API has no authentication or rate limiting.
- The model file is a pickle. Only load pickle files you created yourself.
- This is a learning project, not a production service, and should not inform consequential decisions.

## Ideas for next steps

- Return a survival probability from the API (`predict_proba`)
- Engineer features such as title from `Name`, family size, and a `HasCabin` flag
- Compare logistic regression with random forest and gradient boosting
- Add a confusion matrix and calibration plot to the notebook