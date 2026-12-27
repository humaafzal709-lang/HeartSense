# HeartSense

An educational AI Lab project combining a Cleveland heart-disease classifier with a Gemini-powered learning studio. The classifier estimates patterns associated with existing disease in a historical dataset. It does not diagnose a person or predict future illness.

## Run locally

Use Python 3.11 or 3.12 from this directory.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

For live Gemini features, obtain a key from [Google AI Studio](https://aistudio.google.com/) and set GEMINI_API_KEY in your local environment before starting the app. Streamlit's local secrets file is also supported. The classifier and model lab work without a key. The default model is gemini-3.5-flash-lite. Set GEMINI_MODEL to an available compatible model if needed. Do not put a key in the code or share it in chat.

## Features

1. Risk explorer accepts 13 dataset features, provides preset and randomly generated synthetic examples, and displays an educational model score with a demo band. An optional fictional label stays in the current session. Profiles are not saved to a database.
2. AI learning studio generates a plain-language score explanation and a multiple-choice question using Gemini. Only a band or a preset learning topic is sent to the model.
3. Model lab displays cross-validation scores, holdout metrics and a confusion matrix.

## Test and evaluate

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe evaluate.py

The model selection uses five-fold stratified cross-validation on the training split. The selected pipeline is evaluated on a separate stratified 20% holdout. Imputation, scaling and categorical encoding are fitted within the pipeline. The display thresholds (35% and 65%) are arbitrary and have no clinical validation.

## Deployment

Publish the application files to a GitHub repository you control. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app using app.py as the entry point and Python 3.12. Add GEMINI_API_KEY to the app's secrets settings to enable live generation. Check the public URL in a signed-out browser and test both Gemini actions. API usage may incur charges or quota limits. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Data and limitations

The bundled data/processed.cleveland.data is the original Cleveland subset from the [UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X), licensed CC BY 4.0. Original target values 1–4 are mapped to 1 and 0 remains 0. The app uses the original categorical codes, not the differently encoded versions found in some Kaggle files. Missing values are imputed inside training. The dataset is small, old and not representative of all populations. No clinical validation has been performed.

## Submission checklist

- Add your registration number to the report.
- Enable Gemini and verify both live AI features.
- Capture actual interface screenshots and record a demonstration.
- Deploy and check the public link.
- Publish your own LinkedIn post using the draft in submission/linkedin-draft.md, then submit its link.
- Review and print the final PDF after filling in any remaining evidence.
## Gemini in Streamlit

For local use, obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). In the project folder, edit `.streamlit/secrets.toml` and add the following line with your own key:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

Start Streamlit from the project folder with `.\.venv\Scripts\python.exe -m streamlit run app.py`. Restart the server after changing the secrets file. You can also set `GEMINI_API_KEY` in the shell environment before starting Streamlit.

For Streamlit Community Cloud, open the app's **Settings → Secrets**, paste the same TOML setting with your key, and save. For a new deployment, use **Advanced settings → Secrets**. Keep the key out of source control and do not share it in chat.
