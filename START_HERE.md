# HeartSense walkthrough

## 1. Open the project in VS Code

Open the HeartSense folder in VS Code. In the terminal, run the following from that folder. The local environment has already been created on this computer.

    .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1

Open the local address printed in the terminal. Stop the app with Ctrl+C. On another computer, follow the environment setup in README.md first.

## 2. Enable Gemini

In the local .streamlit folder, create a file named secrets.toml. Add the following line, replacing the example value with your own key on your computer:

    GEMINI_API_KEY = "your-key-here"

Keep that file private. It is excluded from Git by the project ignore file. Restart the app after adding the key. Never include the key in screenshots or the report.

## 3. Capture real screenshots

Use Windows Snipping Tool to capture the app area. Save PNGs in submission/screenshots. Create that folder if needed.

1. Risk explorer — select Example A and calculate the demo score. Capture the input form and score if possible. Save as risk-explorer.png.
2. AI learning studio — generate a score explanation and a practice question. Capture the actual generated text and selected answer. Save as ai-studio.png.
3. Model lab — capture the model comparison chart, metrics and confusion matrix. Save as model-lab.png.
4. Repeat with Example B and note the observed score. If a feature fails, record the failure honestly and fix it before submission.

Avoid showing keys, personal health data or unrelated browser tabs. The examples are synthetic.

## 4. Test and update documentation

From the project folder run:

    .\.venv\Scripts\python.exe run_tests.py
    .\.venv\Scripts\python.exe evaluate.py

The test runner writes observed local test results to artifacts/tests.json. The evaluation script writes metrics to artifacts/evaluation.json. Record live Gemini test results separately, since automated tests use a mock.

To regenerate the PDF after adding screenshots, use Python with reportlab installed and run submission/generate_report.py. Add your registration number and final links to the report generator before regenerating. The draft deliberately marks missing evidence as pending.

## 5. Deploy

Use your chosen GitHub account to create a repository for the application files. Include app.py, model.py, ai_features.py, requirements.txt, data/, .streamlit/config.toml and the project instructions. Keep the local virtual environment and private secrets out of the repository.

Sign in to Streamlit Community Cloud using the same GitHub account, choose Create app, select the repository and app.py, and add GEMINI_API_KEY in the app's secrets settings. Deploy and open the public URL in a signed-out browser. Test both examples and the Gemini features.

## 6. Submit

Add the public URL and your registration number to the final report. Publish your own LinkedIn post using the draft, then add the post URL. Record a short demonstration showing the problem, both example profiles, the AI explanation and quiz, and the model lab. Print the completed PDF and submit the required links and recording in Classroom.
