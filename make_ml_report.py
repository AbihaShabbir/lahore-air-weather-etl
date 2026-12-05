"""Builds the Project 2 report (report_project2.docx) from your REAL ML results.

    python run_ml.py                  # first: creates outputs/ml/metrics.json and the charts
    python make_ml_report.py --github https://github.com/YOU/REPO --web-url https://YOUR.vercel.app

Open the .docx, read it, edit anything you like (especially the work-division table), submit.
"""
import argparse
import json
import sys
from datetime import date

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import config
from ml import ml_config as mc

GROUP = ["2025-AI-254", "2025-AI-255", "2025-AI-260"]


def set_cell(cell, text, bold=False, align=None):
    cell.text = ""
    run = cell.paragraphs[0].add_run(str(text))
    run.font.size = Pt(10)
    run.bold = bold
    if align:
        cell.paragraphs[0].alignment = align


def table(doc, header, rows, widths=None, right_from=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        set_cell(t.rows[0].cells[i], h, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            right = right_from is not None and i >= right_from
            set_cell(cells[i], v, align=WD_ALIGN_PARAGRAPH.RIGHT if right else None)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size = Pt(9)

WORK = [
    ("2025-AI-254", "Data preparation for ML: reading the database, severity classes, time-ordered split, preprocessing (ColumnTransformer)"),
    ("2025-AI-255", "Models and tuning: baseline, logistic regression, random forest, gradient boosting, GridSearchCV / RandomizedSearchCV, saving with joblib"),
    ("2025-AI-260", "Evaluation and presentation: metrics, confusion matrix, permutation importance, charts, website page"),
]
FIGURES = [
    ("01_class_distribution.png", "How often each PM2.5 severity class occurs in the training and test sets.", 5.4),
    ("02_model_comparison.png", "Macro F1 of every model: cross-validation (training data) and final test set.", 5.8),
    ("03_confusion_matrix.png", "Confusion matrix of the best model on the test set.", 4.9),
    ("04_permutation_importance.png", "Permutation importance of each input for the best model.", 5.2),
    ("05_feature_sets.png", "Test macro F1 of the best model as inputs are added step by step.", 5.4),
    ("06_test_timeline.png", "Actual and predicted severity through the test period (daily average class).", 6.0),
]


def f2(x):
    return f"{x:.2f}"


def pc(x):
    return f"{x * 100:.0f}%"


def build(args):
    mpath = mc.METRICS_PATH
    if not mpath.exists():
        raise FileNotFoundError("outputs/ml/metrics.json not found - run  python run_ml.py  first")
    r = json.loads(mpath.read_text(encoding="utf-8"))
    d = r["data"]
    best = next(m for m in r["models"] if m["name"] == r["best"])
    base = r["models"][0]

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    for lvl in ("Title", "Heading 1", "Heading 2"):
        doc.styles[lvl].font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
        doc.styles[lvl].font.name = "Calibri"
    add_page_number(sec.footer.paragraphs[0])

    doc.add_heading("Predicting PM2.5 Severity in Lahore: a scikit-learn Pipeline", level=0)
    p = doc.add_paragraph("Programming for AI, Fall 2026, Project 2 (extension of Project 1)\n"
                          f"Group: {', '.join(GROUP)}\nDate: {date.today():%d %B %Y}")
    p.runs[0].font.size = Pt(10)

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Project 1 built an ETL pipeline and an exploratory analysis of hourly air quality and weather in Lahore. "
        "Project 2 keeps the same dataset and the same database and adds a machine learning stage. The question: "
        "can the severity level of PM2.5 in a given hour be predicted from the weather and the time of day alone?")
    bullets(doc, [
        "Same data: the cleaned table from Project 1, read straight from the SQLite database.",
        "New in Project 2: severity classes, recent-weather features, a scikit-learn Pipeline with a ColumnTransformer, four compared models, "
        "time-ordered tuning, an untouched test set, error analysis, feature importance, a saved model and a new web page.",
    ])

    doc.add_heading("2. Data and prediction target", level=1)
    doc.add_paragraph(
        f"The database holds {d['rows']:,} hourly records. The target is the PM2.5 severity class, based on the US EPA "
        "Air Quality Index breakpoints for PM2.5. We merged the two cleanest and the two worst EPA categories, because "
        "'Good' and 'Hazardous' are very rare in Lahore and classes with almost no examples cannot be learned.")
    table(doc, ["Class", "PM2.5 (µg/m³)", "EPA categories", "Training hours", "Test hours"],
          [(c["name"], c["range"], c["epa"], f"{c['train']:,} ({c['train_pct']}%)", f"{c['test']:,} ({c['test_pct']}%)")
           for c in r["classes"]], widths=[1.4, 1.2, 1.9, 1.1, 1.0], right_from=3)
    doc.add_paragraph(
        "Inputs: temperature, humidity, wind speed, pressure and rain at that hour; the recent weather of the previous "
        "24-72 hours (average wind, rain totals, average and range of temperature, average humidity, pressure change); "
        "hour of day and month. The recent-weather inputs look only backwards in time. The pollutant columns "
        "(PM2.5, PM10, NO2, O3, CO, SO2) are not inputs, because they rise and fall together with PM2.5 and would let "
        "the model read the answer instead of learning from the weather.")

    doc.add_heading("3. Method", level=1)
    doc.add_heading("3.1 Splitting without leakage", level=2)
    doc.add_paragraph(
        f"The data is split by time, not at random. The oldest 80% of hours ({d['train_start']} to {d['train_end']}, "
        f"{d['train_rows']:,} rows) train the model. The newest 20% ({d['test_start']} to {d['test_end']}, "
        f"{d['test_rows']:,} rows) are the test set, used once at the end, with a {d['gap_hours']}-hour gap between them. "
        "A random split would put neighbouring hours of the same smoggy night in both sets and make the model look better than it is.")
    doc.add_heading("3.2 Features and preprocessing (ColumnTransformer inside a Pipeline)", level=2)
    doc.add_paragraph(
        "Smog in Lahore builds up over days when wind stays weak and is washed out by rain, so one hour of weather is not "
        "enough. We therefore added rolling features that summarise the previous 24 and 72 hours. They are computed from "
        "past hours only, so a row never sees the future.")
    bullets(doc, [
        "Temperature, humidity, wind, pressure and the 24-72 hour weather averages: fill missing values with the median, then standardise.",
        "Rain and the 24-72 hour rain totals: fill, apply log(1 + x) because most hours are dry and a few are very wet, then standardise.",
        "Hour of day and month: converted to sine and cosine, because they are circular (hour 23 is next to hour 0, December is next to January).",
        "All steps sit inside one scikit-learn Pipeline together with the model, so they are learned from training data only and reused unchanged on new data.",
    ])
    doc.add_heading("3.3 Models and tuning", level=2)
    doc.add_paragraph(
        f"Four models are compared with the same preprocessing: a baseline that always predicts the most common class, "
        "logistic regression, a random forest and gradient boosting. The three real models use class weights so mistakes on "
        f"rare classes count more. Settings are searched with GridSearchCV (logistic regression, random forest) and "
        f"RandomizedSearchCV (gradient boosting), scored by macro F1 with TimeSeriesSplit ({r['cv']['splits']} folds, "
        f"{r['cv']['gap']}-hour gap), so validation data is always later than training data. The best model is chosen by "
        "cross-validation, never by the test score.")
    doc.add_heading("3.4 Metrics", level=2)
    doc.add_paragraph(
        "Accuracy is easy to read but misleading when classes are unequal, so the main score is macro F1 (the average F1 of the "
        "classes, each counting equally). We also report a confusion matrix, per-class precision and recall, and permutation "
        "importance (how much macro F1 drops when one input is shuffled).")

    doc.add_heading("4. Results", level=1)
    rows = [(m["name"], f"{f2(m['cv_macro_f1'])} ± {f2(m['cv_std'])}", pc(m["test"]["accuracy"]), f2(m["test"]["macro_f1"]))
            for m in r["models"]]
    table(doc, ["Model", "CV macro F1", "Test accuracy", "Test macro F1"], rows, widths=[2.8, 1.4, 1.2, 1.2], right_from=1)
    doc.add_paragraph(f"Best model by cross-validation: {best['name']}. Chosen settings: "
                      + (", ".join(f"{k}={v}" for k, v in best["best_params"].items()) or "none") + ".")
    doc.add_heading("Per-class scores of the best model (test set)", level=2)
    table(doc, ["Class", "Precision", "Recall", "F1", "Test hours"],
          [(p["class"], f2(p["precision"]), f2(p["recall"]), f2(p["f1"]), f"{p['support']:,}") for p in best["test"]["per_class"]],
          widths=[2.2, 1.1, 1.1, 1.0, 1.1], right_from=1)
    doc.add_heading("Charts", level=2)
    for i, (fn, cap, w) in enumerate(FIGURES, 1):
        path = mc.ML_OUT / fn
        if path.exists():
            doc.add_picture(str(path), width=Inches(w))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c = doc.add_paragraph(f"Figure {i}. {cap}")
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.runs[0].italic = True
            c.runs[0].font.size = Pt(9)
    doc.add_heading("Findings", level=2)
    bullets(doc, r["findings"])

    doc.add_heading("5. Limitations", level=1)
    bullets(doc, [
        "The PM2.5 values come from a computer model (CAMS via Open-Meteo), not ground sensors, and one grid point represents the whole city.",
        "Only about one year of data exists, so each season is seen once. The test period is a season the model barely or never saw in training.",
        "Weather and time alone cannot capture emissions (traffic, industry, crop burning), so a perfect score is not possible.",
        "Permutation importance shows what the model uses, not what causes pollution.",
    ])

    doc.add_heading("6. Conclusion", level=1)
    better = best["test"]["macro_f1"] - base["test"]["macro_f1"]
    doc.add_paragraph(
        f"On the held-out newest {d['test_rows']:,} hours, the best model ({best['name']}) reaches accuracy "
        f"{pc(best['test']['accuracy'])} and macro F1 {f2(best['test']['macro_f1'])}, against {pc(base['test']['accuracy'])} and "
        f"{f2(base['test']['macro_f1'])} for the baseline ({better:+.2f} macro F1). "
        "Project 3 will extend the same data and pipeline with a neural network, systematic hyperparameter search and experiment tracking.")

    doc.add_heading("7. Project links and how to run", level=1)
    doc.add_paragraph(f"GitHub repository: {args.github}")
    if args.web_url:
        doc.add_paragraph(f"Deployed web app (model page: /model.html): {args.web_url}")
    doc.add_paragraph("Run: pip install -r requirements.txt, then python run_all.py (Project 1), then python run_ml.py (Project 2).")
    doc.add_heading("Work division", level=2)
    table(doc, ["Roll no.", "Contribution"], WORK, widths=[1.3, 5.2])

    out = args.out
    doc.save(out)
    print(f"Report written: {out}")
    print("Open it in Word, read it once, and edit the work-division table if your split was different.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", default="https://github.com/AbihaShabbir/lahore-air-weather-etl")
    ap.add_argument("--web-url", default=None, help="your .vercel.app link (optional)")
    ap.add_argument("--out", default=str(config.BASE / "report_project2.docx"))
    build(ap.parse_args())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"REPORT FAILED: {e}")
        sys.exit(1)
