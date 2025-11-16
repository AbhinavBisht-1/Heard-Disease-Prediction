from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load the pipeline
pipeline = joblib.load('heart_failure_logistic_pipeline.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        inputs = [
            float(request.form['height']),
            float(request.form['weight']),
            float(request.form['ap_hi']),
            float(request.form['ap_lo']),
            float(request.form['cholesterol']),
            float(request.form['gluc']),
            int(request.form['smoke']),
            int(request.form['alco']),
            int(request.form['active']),
            float(request.form['ageYears']),
            int(request.form['gender'])  # Gender as input (0 or 1)
        ]

        

        # Convert to DataFrame
        input_df = pd.DataFrame([inputs], columns=[
            'height', 'weight', 'ap_hi', 'ap_lo',
            'cholesterol', 'gluc', 'smoke', 'alco',
            'active', 'ageYears', 'gender'
        ])

        # Make prediction
        prediction = pipeline.predict(input_df)[0]

        # Interpret prediction
        result = 'Heart Failure' if prediction == 1 else 'Healthy Heart'

        # Return JSON result
        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
