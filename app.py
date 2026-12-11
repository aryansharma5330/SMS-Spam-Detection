from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

pipeline = joblib.load('pipeline.pkl1')
model = joblib.load('model.pkl1')

@app.route("/")
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    msg = request.form['message']

    data = pd.DataFrame({'massage': [msg]})

    prepared = pipeline.transform(data)

    result = model.predict(prepared)[0]

    if result == 1 or str(result).lower() == 'spam':
        output = "SPAM ! "
        color = "red" 
    else:
        output = "HAM...."
        color = "green"

    return render_template('index.html', result=output, color=color, msg=msg)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
