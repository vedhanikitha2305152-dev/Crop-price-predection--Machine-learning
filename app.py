from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model and preprocessor
model = pickle.load(open('optimized_xgboost_pipeline.pkl', 'rb'))

@app.route('/')
def home():
    return render_template("forest_fire.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Get form inputs
    crop = request.form.get("Crop")
    area = request.form.get("Area")
    rainfall = request.form.get("Rainfall")  # Updated from Temperature to Rainfall

    # Check for missing values
    if not all([crop, area, rainfall]):
        return render_template("forest_fire.html", pred="⚠️ Please fill in all fields before predicting.")

    # Convert inputs to the correct types
    try:
        area = float(area)
        rainfall = float(rainfall)
    except ValueError:
        return render_template("forest_fire.html", pred="⚠️ Invalid input! Area and Rainfall must be numbers.")

    # Convert Area to Log_Area
    log_area = np.log1p(area)

    # Prepare input DataFrame with EXACTLY 3 FEATURES
    input_df = pd.DataFrame([{
        'Crop': crop,
        'Log_Area': log_area,
        'Rainfall': rainfall
    }])

    # Predict using the pipeline (preprocessing + model)
    prediction = model.predict(input_df)
    output = round(prediction[0], 2)

    return render_template("forest_fire.html", pred=f'Predicted Crop Price per quintal: ₹{output}')

if __name__ == '__main__':
    app.run(debug=True)




