from flask import Flask, render_template, request
from model import predict_personality

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]

    personality, full, description, strengths, weakness, career = predict_personality(text)

    return render_template(
"index.html",
result=personality,
full=full,
desc=description,
strengths=strengths,
weakness=weakness,
career=career,
user_text=text
)

if __name__ == "__main__":
    app.run(debug=True)