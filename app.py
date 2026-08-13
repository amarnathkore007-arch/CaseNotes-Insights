"""
app.py - CaseNotes Insights

Run with:
    python app.py

Then open:
    http://127.0.0.1:5000
"""

from flask import Flask, render_template, request
import markdown

from rag_pipeline import get_patient_insights, list_patients

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    try:
        patients = list_patients()
    except RuntimeError as e:
        return render_template("setup_error.html", error=str(e))

    return render_template(
        "index.html",
        patients=patients,
        result=None,
    )


@app.route("/query", methods=["POST"])
def query():
    patient_id = request.form.get("patient_id")
    question = request.form.get("question", "").strip()

    try:
        patients = list_patients()
    except RuntimeError as e:
        return render_template("setup_error.html", error=str(e))

    if not patient_id or not question:
        return render_template(
            "index.html",
            patients=patients,
            result=None,
            error="Please select a patient and enter a question.",
        )

    try:
        result = get_patient_insights(patient_id, question)

        # Convert Markdown returned by Gemini into HTML
        result["answer"] = markdown.markdown(
            result["answer"],
            extensions=["extra"],
        )

    except RuntimeError as e:
        return render_template("setup_error.html", error=str(e))

    selected_name = next(
        (
            p["patient_name"]
            for p in patients
            if p["patient_id"] == patient_id
        ),
        patient_id,
    )

    return render_template(
        "index.html",
        patients=patients,
        result=result,
        selected_patient=selected_name,
        question=question,
    )


if __name__ == "__main__":
    app.run(debug=True)