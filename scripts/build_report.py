"""Build reports/Freight_Rate_Report.docx from the saved results and figures.

Run after validate.py, train_predict.py, eda.py and score.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
BLACK = RGBColor(0, 0, 0)
AUTHOR = "Pranav Thota"
EMAIL = "thotapranav24@gmail.com"
REPO_URL = "https://github.com/Pranav240/spotterai_assessment"
SOTA_CONCLUSION = (
    "Result: no challenger beat the final model. CatBoost was better on Fold 2 but worse on Fold 1. TabM matched "
    "but did not beat LightGBM on Fold 3 (1.41% vs 1.39% single-model, 1.35% ensemble), at about 12x the training time on CPU. "
    "Adding CatBoost as a fifth ensemble member changed the 3-fold mean MAPE by 0.003 points (1.590% vs 1.593%), "
    "which is noise. With the remaining error at the ~1.3% noise floor, the learner is no longer the bottleneck. "
    "The final model was kept unchanged: simpler, faster, and with fewer dependencies. TabPFN-2.5/3 was not run: "
    "the 47k-row training set is at the edge of its recommended 50k-row limit, it is only practical on a GPU at this size, and its weights require accepting a model licence."
)


def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = BLACK
        run.font.bold = True
    return h


def black_styles(doc):
    """Plain black, bold headings (no theme colours) in a consistent font."""
    for name, size in (("Heading 1", 14), ("Heading 2", 12)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        fonts = st.element.rPr.rFonts
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(attr), None)  # drop theme font so Calibri applies
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = BLACK
    for name in ("Normal", "List Bullet"):
        doc.styles[name].font.color.rgb = BLACK


def hyperlink(paragraph, url, text):
    """Clickable link rendered in black (survives the PDF export)."""
    r_id = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(color)
    props.append(underline)
    run.append(props)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(item, tuple):
            p.add_run(item[0]).bold = True
            p.add_run(item[1])
        else:
            p.add_run(item)


def table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = text
        cell.paragraphs[0].runs[0].bold = True
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
            if widths:
                cell.width = Inches(widths[i])
    return t


def main(out: Path | None = None) -> None:
    bt = pd.read_csv(REP / "backtest_results.csv")
    meta = json.loads((REP / "backtest_meta.json").read_text())
    summary = json.loads((REP / "model_summary.json").read_text())
    dq = summary["data_quality"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.8)
        section.top_margin = section.bottom_margin = Inches(0.7)

    black_styles(doc)
    title = doc.add_paragraph()
    run = title.add_run("Freight Rate Prediction: Validation Approach & Results")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = BLACK
    title.paragraph_format.space_after = Pt(2)

    who = doc.add_paragraph()
    who.add_run(f"{AUTHOR}").bold = True
    who.add_run("  |  Machine Learning Engineer assessment (Spotter)")
    who.paragraph_format.space_after = Pt(0)
    contact = doc.add_paragraph()
    contact.add_run("Email: ").bold = True
    hyperlink(contact, f"mailto:{EMAIL}", EMAIL)
    contact.add_run("   |   ")
    contact.add_run("GitHub: ").bold = True
    hyperlink(contact, REPO_URL, REPO_URL)
    rule = contact.paragraph_format
    rule.space_after = Pt(10)
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "6"), ("w:color", "000000")):
        bottom.set(qn(k), v)
    border.append(bottom)
    contact._p.get_or_add_pPr().append(border)

    # ---- headline
    final = bt[bt.model.str.startswith("FINAL")].set_index("fold")
    base = bt[bt.model.str.startswith("Baseline")].set_index("fold")
    folds = ["F1 May-Jun", "F2 Jul-Aug", "F3 Sep-Oct"]
    heading(doc, "Summary")
    bullets(doc, [
        ("Task: ", "predict posted_rate for 12,000 loads in Nov-Dec 2025 from 48,000 labelled loads "
                   "in Jan-Oct 2025. This is a forecast, so every validation split is time-based."),
        ("Model: ", "a hybrid. A linear part covers the market index, the quarter-end ramp and the time trend, "
                    "because these must extrapolate into Nov-Dec. LightGBM covers lane, distance, "
                    "equipment and weight. Four variants are averaged."),
        ("Backtest accuracy (2 months ahead, clean labels): ", "MAPE "
         + " / ".join(f"{final.loc[f, 'clean_MAPE_%']:.2f}%" for f in folds)
         + " on the three folds, against "
         + " / ".join(f"{base.loc[f, 'clean_MAPE_%']:.2f}%" for f in folds)
         + " for a $/mile baseline. Noise floor is about 1.3% (in-sample residual std 1.7%)."),
        ("Data quality: ", f"{summary['n_label_outliers_removed']} corrupted labels (1.4%), negative and "
                           "missing weights, missing market_index, and 8 cities that never appear in training. "
                           "Each was found and handled."),
    ])

    # ---- data findings
    heading(doc, "1. Key findings from the data")
    bullets(doc, [
        ("Distance drives the level. ", "Rate per mile falls with distance. Reefer > Flatbed > Dry Van "
         "(median about $2.31 / $2.22 / $2.05 per mile). Heavier loads pay more."),
        ("market_index is a daily market level. ", "The spread of daily means (std 0.17) is far larger than "
         "the spread within a day (0.025). It has a strong weekly cycle (low Sun-Mon, high Thu). "
         "Rate elasticity to it is about 0.14."),
        ("There is a time effect the features don't explain. ", "Rates climb about 4% over the last 4 weeks of "
         "each quarter (Mar, Jun, Sep), then reset. On top of that there is an upward trend of about 1.8% per 100 days. "
         "With market_index, these two terms explain the daily rate level almost perfectly (figure below)."),
        ("quote_signal is weak per load ", "(within-day correlation with the residual is 0.05), and its "
         "monthly level shifts. It is used only inside the GBM, never as a trend driver."),
        ("Regional effect is small but real: ", "Texas/Oklahoma lanes are about +0.7% and Northeast/Great Lakes about "
         "-0.9% after controlling for distance. It is learned from coordinates, so it carries over to new cities."),
        ("No holiday effects ", "were found around Jan 1, MLK Day, Presidents' Day, Memorial Day, Jul 4, "
         "Labor Day or Columbus Day."),
    ])
    doc.add_picture(str(FIG / "time_structure.png"), width=Inches(6.6))

    # ---- data quality
    heading(doc, "2. Data-quality issues and fixes")
    table(doc, ["Issue", "Evidence", "Fix"], [
        ["Corrupted labels", f"{summary['n_label_outliers_removed']} rows (1.4%) priced x2-x5 or x0.2-x0.5 "
         "of what the model predicts; clean residual std is 0.017 in log space",
         "Out-of-fold LightGBM screen: |log(actual/pred)| > log 1.5 is dropped from training. Huber loss as a second guard"],
        ["Negative weight", f"{dq['negative_weight_train']} train / {dq['negative_weight_validation']} validation; "
         "magnitudes match normal weights; residuals of |weight| look normal", "abs(weight)"],
        ["Missing weight", f"{dq['missing_weight_train']} train / {dq['missing_weight_validation']} validation",
         "Median per equipment type (fitted on training data only)"],
        ["Weight clipped", "about 2.5% of rows exactly 47,500 lb, a few at 5,000 lb", "Kept as-is, with a flag feature"],
        ["Missing market_index", f"{dq['missing_market_index_train']} train / {dq['missing_market_index_validation']} validation",
         "Same-date mean of market_index (a daily market level; feature columns only)"],
        ["Unseen cities", f"8 validation cities never appear in training ({dq['validation_loads_with_unseen_city']} loads, 12%)",
         "No city IDs used as features. Coordinates, distance, circuity and direction generalise instead"],
        ["December file lacks features", "no coordinates, market_index or quote_signal",
         "Coordinates from a city lookup. market_index / quote_signal = same-date means from validation.csv"],
    ], widths=[1.3, 2.7, 2.7])
    doc.add_picture(str(FIG / "outliers.png"), width=Inches(5.6))

    # ---- split / validation
    heading(doc, "3. How the train/test split was validated")
    doc.add_paragraph(
        "The target period (Nov-Dec) comes after all labelled data, so a random K-fold split would leak future "
        "market states and quarter-end patterns into training and overstate accuracy. Instead, train_test.csv "
        "is split by date with rolling-origin, expanding-window backtests, each 2 months ahead, the same "
        "horizon as the real task:")
    bullets(doc, [
        "Fold 1: train Jan-Apr, test May-Jun",
        "Fold 2: train Jan-Jun, test Jul-Aug",
        "Fold 3: train Jan-Aug, test Sep-Oct. Sep is a quarter-end month, like December, so this is the most "
        "representative fold.",
        f"Unseen-city check: Fold 3 rerun with 8 random cities ({', '.join(meta['held_out_cities'])}) "
        "removed from training and scored only on loads touching them. This mirrors the 12% of validation loads with new cities.",
    ])
    doc.add_picture(str(FIG / "split.png"), width=Inches(6.2))
    doc.add_paragraph(
        "Other safeguards: imputation statistics are fitted on the training window only. Outlier labels are "
        "removed from training inside each fold. Metrics are reported on clean test labels (no model can "
        "predict a corrupted label) and also on all labels. The final model is refit on all clean Jan-Oct data "
        "with exactly the configuration chosen in the backtests.")

    # ---- results
    heading(doc, "4. Model choice and backtest results")
    doc.add_paragraph(
        "A pure GBM can't extrapolate: it holds the trend at its October level and misses the quarter-end "
        "ramp, so its out-of-time errors were 1.5-3.5% with a consistent negative bias. The hybrid "
        "gives the market, ramp and trend terms to a linear model (fitted by backfitting, so they extrapolate "
        "to Nov-Dec), and gives LightGBM the nonlinear lane, weight and equipment structure (no date "
        "features, so it can't absorb the trend). Four variants, differing in how quote_signal and market "
        "context enter the GBM, are averaged in log space. That average was the most stable choice across folds.")
    nn_file = REP / "nn_results.csv"
    order = ["Baseline", "GBM only, no", "GBM only +"]
    if nn_file.exists():
        nn = pd.read_csv(nn_file)
        bt = pd.concat([bt, nn], ignore_index=True)
        order += list(nn.model.unique())
    order += ["Hybrid", "FINAL"]
    rows = []
    for key in order:
        sub = bt[bt.model.str.startswith(key)].set_index("fold")
        name = sub.model.iloc[0]
        vals = [f"{sub.loc[f, 'clean_MAPE_%']:.2f}% / ${sub.loc[f, 'clean_MAE']:.0f}" for f in folds + ["F3 unseen cities"]]
        rows.append([name] + vals)
    table(doc, ["Model", "Fold 1 May-Jun", "Fold 2 Jul-Aug", "Fold 3 Sep-Oct", "Fold 3 unseen cities"], rows,
          widths=[2.3, 1.1, 1.1, 1.1, 1.2])
    doc.add_paragraph("Cells show MAPE / MAE on clean test labels.").runs[0].italic = True
    if nn_file.exists():
        nn_mean = nn.groupby("model")["clean_MAPE_%"].apply(
            lambda s: s[nn.loc[s.index, "fold"].isin(folds)].mean())
        fin_mean = final.loc[folds, "clean_MAPE_%"].mean()
        nn_idx = nn.set_index(["model", "fold"])["clean_MAPE_%"]
        with_t = "Neural net (MLP), all features incl. trend"
        doc.add_paragraph(
            "Deep learning check: a neural network (3-layer MLP 128-64-32, ReLU, Adam, early stopping, 3 seeds "
            "averaged) was trained on the same features, folds and cleaned labels. With the time-trend input it came "
            f"close on Sep-Oct ({nn_idx[(with_t, 'F3 Sep-Oct')]:.2f}% vs {final.loc['F3 Sep-Oct', 'clean_MAPE_%']:.2f}%), "
            "but its extrapolation of the trend was unstable on the earlier folds "
            f"({nn_idx[(with_t, 'F1 May-Jun')]:.1f}% and {nn_idx[(with_t, 'F2 Jul-Aug')]:.1f}%). Without the trend "
            "input it was stable but under-forecast, like the pure GBM. Average MAPE across the three folds: "
            + " / ".join(f"{v:.2f}% ({k.split(', ')[1]})" for k, v in nn_mean.items())
            + f", against {fin_mean:.2f}% for the final hybrid. The hybrid was kept: its linear part extrapolates "
            "the trend predictably, and on 48k tabular rows with about 1.3% irreducible noise there is little "
            "left for extra model capacity (e.g. a tabular transformer) to capture.")
    sota_file = REP / "sota_results.csv"
    if sota_file.exists():
        sota = pd.read_csv(sota_file)
        heading(doc, "Check against recent research", level=2)
        doc.add_paragraph(
            "Recent benchmarks were used to pick challengers. TabArena (NeurIPS 2025) finds tuned CatBoost the "
            "strongest gradient-boosting model, with ensembled deep models (TabM, RealMLP) matching or beating it. "
            "TabPFN-2.5 and TabPFN-3 lead overall but target datasets of 50k rows or fewer and need a GPU. TabReD (ICLR 2025) "
            "shows that on time-based splits, like this task, most new architectures give no clear gain. "
            "CatBoost and TabM (ICLR 2025) were each dropped into the hybrid in place of LightGBM, with the "
            "same linear part, features, cleaning and folds:")
        srows = []
        for model in sota.model.unique():
            sub = sota[sota.model == model].set_index("fold")
            srows.append([model] + [f"{sub.loc[f, 'clean_MAPE_%']:.3f}%" if f in sub.index else "-"
                                    for f in folds + ["F3 unseen cities"]])
        table(doc, ["Model (MAPE, clean labels)", "Fold 1", "Fold 2", "Fold 3", "Fold 3 unseen"], srows,
              widths=[2.6, 1.0, 1.0, 1.0, 1.1])
        doc.add_paragraph(SOTA_CONCLUSION)
        refs = doc.add_paragraph()
        refs.add_run("References: ").bold = True
        refs.add_run(
            "Erickson et al., TabArena: A Living Benchmark for Machine Learning on Tabular Data, NeurIPS 2025 "
            "(arXiv:2506.16791). Gorishniy et al., TabM: Advancing Tabular Deep Learning with Parameter-Efficient "
            "Ensembling, ICLR 2025. Rubachev et al., TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular "
            "Deep Learning Benchmarks, ICLR 2025 (arXiv:2406.19380). Prior Labs, TabPFN-2.5: Advancing the "
            "State of the Art in Tabular Foundation Models, 2025 (arXiv:2511.08667).")
    abl = bt[bt.fold == "F3 cleaning ablation"]
    if len(abl):
        doc.add_paragraph("Label-cleaning ablation (hybrid model, Fold 3, clean test labels): " + "; ".join(
            f"{r.model}: MAPE {r['clean_MAPE_%']:.2f}%" for _, r in abl.iterrows()) + ".")
    coefs = pd.DataFrame(summary["linear_coefficients"]).mean(axis=1)
    doc.add_paragraph(
        f"Final linear terms (ensemble mean): elasticity to market_index {coefs['log_mi']:.3f}, quarter-end ramp "
        f"+{(coefs['qend_ramp'] + coefs['qend_ramp_sq']) * 100:.1f}% on the last day of the quarter, trend "
        f"+{coefs['t100'] * 100:.2f}% per 100 days.")

    # ---- december
    heading(doc, "5. Fixed December prediction chart (score.py output)")
    doc.add_picture(str(ROOT / "scorer_results" / "candidate_december.png"), width=Inches(6.6))
    dec = pd.DataFrame(summary["december_predictions"])
    doc.add_paragraph(
        f"Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb. Predicted ${dec.predicted_rate.min():.0f}-"
        f"${dec.predicted_rate.max():.0f}. Since only the date changes, the shape comes from three sources: "
        "(1) the weekly market cycle (the observed December market_index from validation.csv), with lows on "
        "Sunday-Monday and peaks on Thursday; "
        "(2) the quarter-end ramp in the last 4 weeks of Q4; (3) the slow upward trend. "
        "This lane's Dry Van loads in training priced at about $780-880, consistent with these predictions.")

    heading(doc, "6. Limitations")
    bullets(doc, [
        "The trend is extrapolated linearly 1-2 months ahead. Fold 2 shows the risk: an August dip below "
        "trend gave +1-1.5% bias there.",
        "The corrupted labels (~1.4%) presumably also exist in the hidden validation labels and can't be predicted. "
        "Predictions target the clean rate (a log-space model, i.e. close to the median).",
    ])

    heading(doc, "7. Reproduce")
    doc.add_paragraph("pip install -r requirements.txt\npython scripts/validate.py\npython scripts/train_predict.py\n"
                      "python score.py --predictions validation_predictions.csv "
                      "--december-predictions data/december_chart_inputs.csv")
    out = out or REP / "Freight_Rate_Report.docx"
    doc.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
