from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

model = joblib.load("url_model.pkl")
vectorizer = joblib.load("url_vectorizer.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Phishing Website Detector</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #eef2f7;
            text-align: center;
            margin: 0;
            padding-top: 80px;
        }

        .container {
            background: white;
            width: 550px;
            margin: auto;
            padding: 40px;
            border-radius: 20px;
            box-shadow: 0 5px 20px #bbb;
        }

        h1 {
            color: #222;
        }

        .subtitle {
            color: #666;
            margin-bottom: 25px;
        }

        input {
            width: 90%;
            padding: 15px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 16px;
        }

        button {
            margin-top: 20px;
            padding: 13px 30px;
            background: #222;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
        }

        button:hover {
            background: #444;
        }

        .result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 10px;
            background: #f5f5f5;
        }

        .safe {
            color: green;
        }

        .danger {
            color: red;
        }

        .confidence {
            font-size: 18px;
            margin-top: 10px;
        }

        .note {
            margin-top: 25px;
            font-size: 13px;
            color: #777;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>🔐 Phishing Website Detector</h1>

    <p class="subtitle">
        AI/ML based website URL classification system
    </p>

    <form method="POST">

        <input
            type="text"
            name="url"
            placeholder="Enter website URL"
            required
        >

        <br>

        <button type="submit">CHECK WEBSITE</button>

    </form>

    {% if result %}

    <div class="result">

        <h2 class="{{ result_class }}">
            {{ result }}
        </h2>

        <p class="confidence">
            Prediction Confidence: {{ confidence }}%
        </p>

    </div>

    {% endif %}

    <p class="note">
        This tool provides an ML-based prediction and should not be
        considered a guarantee of website safety.
    </p>

</div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    confidence = ""
    result_class = ""

    if request.method == "POST":

        url = request.form["url"]

        features = vectorizer.transform([url])

        prediction = model.predict(features)[0]

        probabilities = model.predict_proba(features)[0]

        confidence = round(max(probabilities) * 100, 2)

        if prediction == 1:
            result = "🟢 Legitimate Website"
            result_class = "safe"
        else:
            result = "🔴 Phishing Website"
            result_class = "danger"

    return render_template_string(
        HTML,
        result=result,
        confidence=confidence,
        result_class=result_class
    )


if __name__ == "__main__":
    app.run(debug=True)