import pickle
from flask import Flask, render_template, request
import numpy as np

app = Flask(__name__)
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route("/")
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        try:
           
            day = float(request.form.get('day'))
            month = float(request.form.get('month'))
            year = float(request.form.get('year'))
            Temperature = float(request.form.get('Temperature'))
            RH = float(request.form.get('RH'))
            Ws = float(request.form.get('Ws'))
            Rain = float(request.form.get('Rain'))
            FFMC = float(request.form.get('FFMC'))
            DMC = float(request.form.get('DMC'))
            ISI = float(request.form.get('ISI'))
            Classes = float(request.form.get('Classes'))
            Region = float(request.form.get('Region'))

            features = [day, month, year, Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]

            features_scaled = scaler.transform([features])

            prediction = ridge_model.predict(features_scaled)

            result = round(float(prediction[0]), 2)

            return render_template('home.html', results=result)

        except Exception as e:
          
            return render_template('home.html', results=f"Error: {str(e)}")
    else:
        return render_template('home.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
