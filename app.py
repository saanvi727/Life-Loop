from flask import Flask, render_template, request, redirect
import csv
import os
from datetime import datetime
import pickle
from predict import load_model, predict_habit
from sklearn.preprocessing import LabelEncoder
import pandas as pd

app = Flask(__name__)
LOG_FILE = 'data/habit_log.csv'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/log', methods=['POST'])
def log():
    data = {
        'timestamp': datetime.now().isoformat(),
        'location': request.form['location'],
        'weather': request.form['weather'],
        'mood': request.form['mood'],
        'activity': request.form['activity'],
        'habit_triggered': request.form['habit']
    }

    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)

    return redirect('/')


# Load encoders
with open('model/habit_encoder.pkl', 'rb') as f:
    habit_encoder = pickle.load(f)

df = pd.read_csv('data/habit_log.csv')
feature_encoders = {}
for col in ['location', 'weather', 'mood', 'activity']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    feature_encoders[col] = le

model = load_model()

@app.route('/simulate')
def simulate_form():
    return render_template('simulate.html')

@app.route('/simulate', methods=['POST'])
def simulate_predict():
    context = {
        'location': request.form['location'],
        'weather': request.form['weather'],
        'mood': request.form['mood'],
        'activity': request.form['activity']
    }
    predictions = predict_habit(model, habit_encoder, context, feature_encoders)
    return render_template('simulate.html', predictions=predictions, context=context)

if __name__ == '__main__':
    app.run(debug=True)


