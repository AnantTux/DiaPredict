# DiaPredict — Diabetes Risk Prediction (Flask)

MediSense is a Flask-based web application for assessing diabetes risk using multiple machine learning models. It provides a modern, responsive UI and a simple JSON API for programmatic access. Models are pre-trained and loaded dynamically from the `models/` directory.


## Features
- Multiple ML models: Decision Tree, KNN, Naive Bayes, Random Forest, Logistic Regression, SVM
- Dynamic model loading: only available `.sav` files are loaded at runtime
- Modern UI: Tailwind-styled, dark theme with animated results and particle background
- Fast, server-side predictions with input validation and clear errors
- Web app form and JSON API endpoint


## Project Structure
```text
DiaPredict-main/
├─ app.py
├─ models/
│  ├─ diabetes_decision_tree_model.sav
│  ├─ diabetes_knn_model.sav
│  ├─ diabetes_naive_bayes_model.sav
│  ├─ diabetes_rf_model.sav
│  ├─ diabetes_logistic_regression_model.sav
│  └─ diabetes_svm_model.sav
├─ templates/
│  └─ index.html
├─ static/
│  └─ styles.css
├─ requirements.txt
└─ README.md
```


## Requirements
- Python 3.8+
- See `requirements.txt`:
  - flask, numpy, pandas, scikit-learn
  - matplotlib, seaborn (for notebooks/experiments)
  - pickle-mixin
  - flask-ngrok (optional; for Colab/public tunneling)

Install dependencies:
```bash
pip install -r requirements.txt
```


## Setup
1) Clone repository
```bash
git clone https://github.com/AnantTux/DiaPredict.git
cd DiaPredict
```

2) Place model files
- Put the `.sav` files in `models/`. Files present will be loaded automatically at startup. Missing models are logged as warnings and skipped.

3) Run the app
```bash
python app.py
```
- Open the printed URL (e.g., `http://127.0.0.1:5000/`).

Optional: expose publicly via ngrok
```bash
ngrok http 5000
```
Use the generated public URL to access the app remotely.


## Usage (Web)
1) Open the app in your browser.
2) Enter the following inputs:
   - Age
   - Smoking History (Never, No Info, Former, Current)
   - Hypertension (Yes/No)
   - Heart Disease (Yes/No)
   - BMI
   - HbA1c Level
   - Glucose Level (mg/dL)
3) Click “Analyze Risk.”
4) View animated cards showing each model’s prediction: “Diabetic” or “Not Diabetic.”

The UI (`templates/index.html`) uses Tailwind CDN and a particle background canvas for a clean, modern feel. A legacy stylesheet also exists in `static/styles.css`.


## Usage (API)
Endpoint: `POST /predict`
- Content-Type: `multipart/form-data` (as sent by HTML forms) or form-encoded
- Required fields (all numeric):
  - `age`
  - `smoking_history` (0: Never, 1: No Info, 2: Former, 3: Current)
  - `hypertension` (0 or 1)
  - `heart_disease` (0 or 1)
  - `bmi`
  - `hba1c_level`
  - `glucose_level`

Example request (curl):
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F age=55 \
  -F smoking_history=2 \
  -F hypertension=0 \
  -F heart_disease=0 \
  -F bmi=27.3 \
  -F hba1c_level=6.2 \
  -F glucose_level=140
```

Example response:
```json
{
  "Decision Tree": "Not Diabetic",
  "KNN": "Diabetic",
  "Naive Bayes": "Not Diabetic",
  "Random Forest": "Not Diabetic",
  "Logistic Regression": "Diabetic",
  "SVM": "Not Diabetic"
}
```

Error responses are informative (missing field, invalid value, incorrect feature count, no models loaded).


## Implementation Notes
- Models are loaded at startup via `load_models()` and kept in memory.
- Missing model files are warned and skipped; the API still responds with available models.
- Input is validated and converted to a NumPy array of shape `(1, 7)`.
- Inference maps class `1` → “Diabetic”, class `0` → “Not Diabetic.”


## Troubleshooting
- Flask not starting
  - Ensure dependencies are installed: `pip install -r requirements.txt`
- No models available for prediction
  - Verify `.sav` files exist in `models/` (names listed above)
- 400 errors about fields/values
  - Confirm all 7 numeric fields are provided and parseable as floats
- Exposing publicly
  - Install/configure ngrok: `ngrok --version`, `ngrok config add-authtoken <TOKEN>`


## Acknowledgements
- Built with Flask and scikit-learn
- UI uses Tailwind CSS and Google Fonts (Inter)


## License
MIT License. See `LICENSE` for details.


