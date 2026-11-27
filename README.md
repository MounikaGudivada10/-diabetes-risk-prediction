# Diabetes Risk Prediction — Machine Learning Demo

A small Streamlit application demonstrating a supervised machine-learning workflow on the public Pima Indians Diabetes dataset.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

The app downloads the public CSV dataset when it first trains the model, so an internet connection is required.

## Model details

- Task: binary classification
- Algorithm: Random Forest
- Preprocessing: median imputation for zero-coded/missing clinical measurements
- Evaluation: stratified 80/20 train/test split

## Deploy and get a shareable project URL

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md`.
2. Open Streamlit Community Cloud: https://share.streamlit.io/
3. Sign in with GitHub, choose **New app**, select your repository and `app.py`.
4. Deploy. Streamlit will provide a public `*.streamlit.app` URL that you can share.

## Important limitations

This is an educational prototype, not a validated clinical tool or medical device. It must not be used for diagnosis, treatment decisions, or personal medical advice. The dataset is small and population-specific, and its results may not generalize. The model score is not a clinically calibrated personal risk probability.
