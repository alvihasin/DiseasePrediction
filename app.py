from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(
    open("model/disease_model.pkl", "rb")
)

encoder = pickle.load(
    open("model/symptom_encoder.pkl", "rb")
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    fever = int(request.form["fever"])
    cough = int(request.form["cough"])
    headache = int(request.form["headache"])
    fatigue = int(request.form["fatigue"])
    body_pain = int(request.form["body_pain"])

    features = np.array([
        [
            fever,
            cough,
            headache,
            fatigue,
            body_pain
        ]
    ])

    prediction = model.predict(features)

    disease = encoder.inverse_transform(prediction)[0]

    return render_template(
        "result.html",
        disease=disease
    )


if __name__ == "__main__":
    app.run(debug=True)