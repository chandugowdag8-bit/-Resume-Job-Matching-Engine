import os
import csv
import io
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename
from nlp_engine import extract_text, analyze_candidates
from database import init_db, save_screening, get_screenings

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-development-key")
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
os.makedirs(UPLOAD_DIR, exist_ok=True)
init_db()

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET"])
def index():
    history = get_screenings(limit=8)
    return render_template("index.html", history=history)

@app.route("/screen", methods=["POST"])
def screen():
    job_title = request.form.get("job_title", "").strip() or "Untitled role"
    job_description = request.form.get("job_description", "").strip()
    uploaded = request.files.getlist("resumes")

    if len(job_description) < 30:
        flash("Please enter a job description with at least 30 characters.", "error")
        return redirect(url_for("index"))

    candidates = []
    for file in uploaded:
        if not file or not file.filename:
            continue
        filename = secure_filename(file.filename)
        if not allowed_file(filename):
            flash(f"Skipped {filename}: only PDF and DOCX files are supported.", "error")
            continue
        # Store using a unique filename to avoid collisions.
        stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
        saved_name = f"{stamp}_{filename}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
        file.save(path)
        try:
            text = extract_text(path, filename.rsplit(".", 1)[1].lower())
            if text.strip():
                candidates.append({"filename": filename, "text": text})
            else:
                flash(f"No readable text found in {filename}. Scanned PDFs need OCR.", "error")
        except Exception as exc:
            flash(f"Could not read {filename}: {exc}", "error")
        finally:
            # Remove uploaded source after extraction; only extracted screening data is stored.
            try:
                os.remove(path)
            except OSError:
                pass

    if not candidates:
        flash("Upload at least one readable PDF or DOCX resume.", "error")
        return redirect(url_for("index"))

    results = analyze_candidates(job_description, candidates)
    batch_id = save_screening(job_title, len(results), results)
    return render_template(
        "results.html",
        job_title=job_title,
        results=results,
        batch_id=batch_id,
        job_description=job_description
    )

@app.route("/history")
def history():
    return render_template("history.html", history=get_screenings(limit=100))

@app.route("/export/<int:batch_id>")
def export_csv(batch_id):
    records = get_screenings(batch_id=batch_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Candidate file", "Match score (%)", "Matched skills", "Missing skills", "Recruiter review"])
    for row in records:
        writer.writerow([row["filename"], row["score"], row["matched_skills"], row["missing_skills"], "Human review required"])
    memory = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    memory.seek(0)
    return send_file(memory, mimetype="text/csv", as_attachment=True, download_name=f"screening_batch_{batch_id}.csv")

@app.errorhandler(413)
def too_large(_):
    flash("Each request must be under 10 MB. Try fewer or smaller resumes.", "error")
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
