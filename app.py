import pandas as pd
import numpy as np
from flask import Flask, request, render_template_string
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer

app = Flask(__name__)

# Load dataset
data = pd.read_csv(
    "heart.csv/processed.cleveland.data",
    header=None,
    names=[
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "target"
    ],
    na_values="?"
)

data["target"] = (data["target"] > 0).astype(int)

# Separate input and output
X = data.drop("target", axis=1)
y = data["target"]

# Handle missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions) * 100

# Website
@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    values = {}

    if request.method == "POST":
        try:
            input_values = []

            for col in X.columns:
                value = request.form.get(col, "")
                values[col] = value
                input_values.append(float(value))

            patient = pd.DataFrame([input_values], columns=X.columns)

            patient = imputer.transform(patient)
            patient = scaler.transform(patient)

            prediction = model.predict(patient)[0]

            if prediction == 1:
                result = "Higher predicted possibility of heart disease"
            else:
                result = "Lower predicted possibility of heart disease"

        except Exception as e:
            result = "Error: " + str(e)

    fields = ""

    for col in X.columns:
        fields += f'''
        <label>{col}</label>
        <input type="number" step="any"
        name="{col}" value="{values.get(col, "")}"
        required>
        '''

    return render_template_string("""
    <html>
    <head>
    <title>Heart Disease Prediction</title>
    <style>
    body {
        font-family: Arial;
        background: #eaf2f8;
        text-align: center;
        padding: 20px;
    }
    .box {
        background: white;
        padding: 25px;
        margin: auto;
        max-width: 500px;
        border-radius: 12px;
    }
    input {
        width: 90%;
        padding: 10px;
        margin: 8px;
    }
    button {
        padding: 12px 25px;
        background: blue;
        color: white;
        border: none;
        cursor: pointer;
    }
    </style>
    </head>
    <body>
    <div class="box">
    <h1>Heart Disease Prediction</h1>
    <form method="POST">
    """ + fields + """
    <button type="submit">Predict</button>
    </form>
    <h3>""" + result + """</h3>
    <p>Model Accuracy: """ + str(round(accuracy, 2)) + """%</p>
    </div>
    </body>
    </html>
    """)

if __name__ == "__main__":
    app.run(debug=True)