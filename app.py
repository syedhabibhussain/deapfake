from flask import Flask, render_template, request
import os
from predict import predict   # ✅ ONLY use predict()

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    filename = None

    if request.method == "POST":
        if "video" not in request.files:
            return "No file uploaded", 400

        file = request.files["video"]

        if file.filename == "":
            return "No file selected", 400

        filename = file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # 🔥 SMART ROUTER (image / video / audio)
        label, confidence = predict(filepath)
        result = f"{label} ({confidence:.2f}%)"

    return render_template(
        "index.html",
        result=result,
        filename=filename
    )

if __name__ == "__main__":
    app.run(debug=True)
