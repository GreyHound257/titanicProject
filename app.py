from flask import Flask, request, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load Model & Scaler safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'titanic_survival_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get Form Data
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        fare = float(request.form['fare'])

        # 2. Encode Sex (Male -> 0, Female -> 1)
        sex_encoded = 1 if sex.lower() == 'female' else 0

        # 3. Scale Features
        # Input order must match training: [pclass, sex, age, fare, sibsp]
        features = np.array([[pclass, sex_encoded, age, fare, sibsp]])
        features_scaled = scaler.transform(features)

        # 4. Predict
        prediction = model.predict(features_scaled)[0]
        
        # 5. Format Result
        if prediction == 1:
            result_text = "SURVIVED 🟢"
            result_msg = "The passenger likely survived the disaster."
            css_class = "survived"
        else:
            result_text = "DID NOT SURVIVE 🔴"
            result_msg = "The passenger likely did not survive."
            css_class = "not-survived"

        return render_template('index.html', result_text=result_text, result_msg=result_msg, css_class=css_class)

    except Exception as e:
        return render_template('index.html', result_text="Error", result_msg=str(e), css_class="error")

if __name__ == "__main__":
    app.run(debug=True)