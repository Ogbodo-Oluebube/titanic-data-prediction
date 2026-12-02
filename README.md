# Titanic Survival Predictor

An end-to-end machine learning project that predicts whether a passenger
would survive the Titanic disaster. The model is trained in a Jupyter
notebook, exposed through a FastAPI service, and presented through a
Streamlit interface.

## What it does

The application takes basic passenger details:

- Passenger class
- Sex
- Age
- Number of siblings or spouses aboard
- Number of parents or children aboard
- Ticket fare
- Port of embarkation
- Cabin, when available

It sends those values to the prediction API, which uses a preprocessing and
classification pipeline to return one of two outcomes:

- `Survived`
- `Did not survive`

## Project structure

```text
.
|-- backend/
|   |-- main.py                         # FastAPI application
|   |-- models/titanic_pipeline.pkl     # Saved preprocessing and model pipeline
|   `-- requirements.txt
|-- frontend/
|   |-- app.py                         # Streamlit interface
|   `-- requirements.txt
|-- sample_data/
|   `-- titanic_dataset.csv
|-- titanic_survival_pred.ipynb        # Data analysis and model training
`-- README.md
```

The local `frontend/.env` file is ignored by Git and is not part of a
deployment. The `frontend/titanic_pipeline.pkl` copy is not used by the
Streamlit app; predictions are made by the backend model.

## What was built

The notebook continues the earlier work on the Titanic data: after inspecting
and preparing the dataset, it puts the selected preprocessing and model steps
into one scikit-learn pipeline. That same fitted pipeline is saved and used by
the API, so prediction requests receive passenger data in its original form
and preprocessing stays consistent between training and inference.

The pipeline uses median imputation and standard scaling for `Age`, `SibSp`,
`Parch`, and `Fare`. It fills missing categorical values with the most
frequent category, then one-hot encodes `Pclass`, `Sex`, and `Embarked`.
Logistic regression is the classifier. `PassengerId`, `Name`, `Ticket`, and
`Cabin` are not model features.

The notebook uses a stratified 80/20 train-test split. Evaluation includes
test accuracy, a per-class precision/recall/F1 report, a training-versus-test
accuracy check, and five-fold cross-validation on the training portion. The
recorded test accuracy is **83.24%**; mean cross-validation accuracy is
**78.65%**. The report shows **75% recall for survivors** on the held-out
test set.

These are results from this dataset and split, not a promise of performance
on new populations. The notebook documents the analysis and evaluation; the
API and Streamlit app are the runnable interface to the saved pipeline.

## Run it locally

Use Python 3.12 for local development to match the default runtime on both
deployment platforms. The commands below assume Windows PowerShell and are
run from the project root.

### 1. Start the API

Create a virtual environment and install the backend dependencies:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start FastAPI:

```powershell
python -m uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive request
documentation is provided by Swagger at
`http://127.0.0.1:8000/docs`.

### 2. Start the interface

Open a second terminal at the project root:

```powershell
cd frontend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install streamlit requests python-dotenv
```

For local development, set this in `frontend/.env`:

```text
API_URL=http://127.0.0.1:8000
```

Keep `.env` local; do not commit environment-specific configuration.

Start Streamlit:

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal, enter passenger information,
and submit the form.

## API usage

### Health check

```text
GET /
```

Example:

```powershell
curl.exe http://127.0.0.1:8000/
```

### Prediction

```text
POST /predict
```

Example request:

```powershell
$body = @{
    Pclass = 3
    Sex = "male"
    Age = 22
    SibSp = 1
    Parch = 0
    Fare = 7.25
    Cabin = $null
    Embarked = "S"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/predict" `
    -ContentType "application/json" `
    -Body $body
```

Example response:

```json
{
  "prediction": 0,
  "result": "Did not survive"
}
```

Prediction values are `1` for survived and `0` for did not survive.

## Deploy

The app runs as two separate services: FastAPI on Vercel and Streamlit on
Streamlit Community Cloud. Deploy the API first so you have its public URL
before configuring the frontend.

### Before deploying

Resolve these items before treating the deployment as ready:

1. **Use a consistent scikit-learn version.** The saved pipeline was
   serialized with scikit-learn 1.9.1, while
   `backend/requirements.txt` specifies 1.7.2. Loading it with the pinned
   version produces a compatibility warning. Either retrain and save the
   pipeline using the deployment version, or update the dependency to the
   version used to train it. Then test model loading and a prediction using
   the same Python and package versions intended for deployment.
2. **Correct the frontend dependency name.**
   `frontend/requirements.txt` currently lists `dotenv`, but the code imports
   `load_dotenv` from the `python-dotenv` package. Replace `dotenv` with
   `python-dotenv` (or remove that dependency if the app no longer uses
   `.env`).
3. **Configure the API URL for Streamlit Cloud.** The local `.env` file is
   ignored by Git, and `frontend/app.py` currently reads `API_URL` through
   `os.getenv`. Streamlit Community Cloud secrets are read through
   `st.secrets`; saving a value there will not by itself make it available to
   `os.getenv`. Before deployment, update the app to read the Community Cloud
   secret (or configure an actual environment variable supported by the
   platform). Do not commit the production URL or credentials in `.env`.

### Deploy the API to Vercel

1. Import this repository into Vercel.
2. Set **Root Directory** to `backend`. Vercel can then use
   `backend/main.py` as the FastAPI entrypoint, install dependencies from
   `backend/requirements.txt`, and include the model at
   `backend/models/titanic_pipeline.pkl`.
3. Use Python 3.12, Vercel's default Python version, unless you explicitly
   configure another supported version and have verified the dependencies
   with it.
4. Deploy the project. Open the resulting URL with `/` to check the health
   response, and `/docs` to inspect the API documentation.

The API does not require `API_URL`; that setting belongs to the frontend.
The model file must remain inside the Vercel project root (`backend`) so it
is included in the deployment.

### Deploy the frontend to Streamlit Community Cloud

1. Push the project to a GitHub repository accessible to Streamlit Community
   Cloud.
2. Create an app and select the repository, branch, and entrypoint
   `frontend/app.py`.
3. Keep `frontend/requirements.txt` beside the entrypoint and make sure its
   packages are valid and match the app's imports. Select Python 3.12 in the
   app's advanced settings.
4. In the app's Secrets settings, configure the public URL of the deployed
   API, for example:

   ```toml
   API_URL = "https://your-api-name.vercel.app"
   ```

   The frontend app must read that setting through `st.secrets` for this
   configuration to work. The API URL should be the base URL only; the app
   adds `/predict` itself.
5. Deploy and submit a sample passenger through the public Streamlit page.

### Verify the live deployment

- Open the Vercel API's `/` route and confirm it returns the health message.
- Open `/docs` and submit a valid request to `POST /predict`.
- Submit the same type of request from the Streamlit app and confirm a
  prediction appears.
- If a step fails, check the Vercel function logs or Streamlit app logs
  before changing model or input data.

For platform-specific details, see the official
[Vercel FastAPI deployment guide](https://vercel.com/docs/frameworks/backend/fastapi),
[Vercel Python version guide](https://vercel.com/docs/functions/runtimes/python/python-version),
and [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Dataset

The project uses the commonly known Titanic passenger dataset. It contains
891 passenger records and includes missing values in several fields,
particularly `Age`, `Cabin`, and `Embarked`.

The notebook excludes passenger ID, name, ticket, cabin, and survival label
from the feature set used for training. The cabin value is still represented
by the API model schema, but it is not used as a model feature.

## Limitations

- The source data has 891 records. The evaluation is useful for this
  learning project, but it cannot establish how the model would perform on
  other passenger populations.
- Accuracy and cross-validation summarize groups of predictions; they do
  not express how certain the model is about an individual passenger.
- The held-out survivor recall is lower than the non-survivor recall
  (75% versus 88%), so the model misses some survivors.
- Cabin information is collected by the interface and accepted by the API,
  but it is deliberately excluded from the model features. Passenger name
  and ticket are also excluded.
- The API returns a class label, not a calibrated probability. Its output is
  a model prediction, not a historical claim about any individual.
- The pipeline and backend dependency currently use different scikit-learn
  versions. Resolve that compatibility warning and verify a prediction before
  deploying; see [Before deploying](#before-deploying).
- The prediction API has no authentication or rate limiting. Anyone who can
  reach its public URL can submit requests.
- This is a learning project, not a production prediction service. It has no
  uptime monitoring or alerting, and its predictions should not be used for
  consequential decisions.
