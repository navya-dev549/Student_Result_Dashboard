# Smart_Result_Dashboard_Pro_v3.py
"""
Smart Result Dashboard Pro - v3
Single-file app (Python 3.10+)
Dark-themed CustomTkinter GUI with:
- CSV/Excel load
- Auto-detect Name/Roll/Email/Subjects (override)
- Clean & compute Total/Average/Grade/Rank/Pass-Fail
- Generate per-student PDF reports (reportlab) with chart + optional QR
- Print Selected Record Card button
- Save analyzed results to SQLite
- Optional ML predictor (scikit-learn LinearRegression)
- SMTP email send (test, selected student, bulk)
"""

import os
import sys
import tempfile
import traceback
import json
import sqlite3
import datetime
from pathlib import Path
from typing import List, Optional, Dict

# GUI & plotting
try:
    import customtkinter as ctk
except Exception as e:
    raise Exception("customtkinter is required. Install with: pip install customtkinter") from e

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Optional libs
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

try:
    import qrcode
    from PIL import Image
    QRCODE_AVAILABLE = True
except Exception:
    QRCODE_AVAILABLE = False

try:
    from sklearn.linear_model import LinearRegression
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

# Appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

APP_TITLE = "Smart Result Dashboard Pro v3"
BASE_DIR = Path.cwd()
REPORTS_DIR = BASE_DIR / "reports"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_DIR = Path(tempfile.gettempdir()) / "smart_result_dashboard_v3"
DB_FILE = BASE_DIR / "students.db"
SMTP_CONFIG_FILE = BASE_DIR / "smtp_config.json"
GRADE_SCALE_FILE = BASE_DIR / "grade_scale.json"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

MAX_MARK_PER_SUBJECT = 100

DEFAULT_GRADE_SCALE = {
    "A+": 90,
    "A": 75,
    "B": 60,
    "C": 50,
    "D": 35,
    "F": 0
}

def load_json_file(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default

def save_json_file(path: Path, data):
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass

GRADE_SCALE: Dict[str,int] = load_json_file(GRADE_SCALE_FILE, DEFAULT_GRADE_SCALE.copy())
SMTP_CONFIG: Dict = load_json_file(SMTP_CONFIG_FILE, {
    "server": "smtp.gmail.com",
    "port": 587,
    "use_tls": True,
    "use_ssl": False,
    "user": "",
    "password": ""
})

def grade_from_avg(avg: float) -> str:
    if pd.isna(avg):
        return ""
    try:
        avg = float(avg)
    except Exception:
        return ""
    # sort grades by bound descending
    for grade, bound in sorted(GRADE_SCALE.items(), key=lambda x: -x[1]):
        if avg >= bound:
            return grade
    return "F"

def feedback_from_avg(avg: float) -> str:
    try:
        avg = float(avg)
    except Exception:
        return "No feedback"
    if avg >= 85:
        return "Outstanding performance! Keep it up."
    if avg >= 70:
        return "Very good — maintain consistency."
    if avg >= 50:
        return "Average — focus on weak areas."
    return "Needs improvement; please consult your teacher."

def save_fig_to_temp(fig, basename: str) -> str:
    path = TEMP_DIR / f"{basename}.png"
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return str(path)

def create_qr_image(text: str) -> Optional[str]:
    if not QRCODE_AVAILABLE:
        return None
    try:
        img = qrcode.make(text)
        path = TEMP_DIR / f"qr_{abs(hash(text))}.png"
        img.save(path)
        return str(path)
    except Exception:
        return None

def safe_filename(s: str) -> str:
    invalid = '<>:"/\\|?*'
    for ch in invalid:
        s = s.replace(ch, "_")
    return s

# Analyzer
class Analyzer:
    def __init__(self):
        self.df_raw: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None
        self.name_col: Optional[str] = None
        self.roll_col: Optional[str] = None
        self.email_col: Optional[str] = None
        self.subject_cols: List[str] = []

    def load_file(self, file_path: str) -> pd.DataFrame:
        if str(file_path).lower().endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        self.df_raw = df.copy()
        self.detect_columns()
        self.df = df.copy()
        return df

    def detect_columns(self):
        if self.df_raw is None:
            return
        cols = list(self.df_raw.columns)
        self.name_col = None
        self.roll_col = None
        self.email_col = None
        for c in cols:
            if "name" in c.lower() or c.lower().strip() in ("student", "studentname", "student name"):
                self.name_col = c
                break
        for c in cols:
            if any(k in c.lower() for k in ("roll", "id", "rn", "reg", "index")):
                self.roll_col = c
                break
        for c in cols:
            if "email" in c.lower() or "e-mail" in c.lower():
                self.email_col = c
                break
        numeric_candidates = []
        for c in cols:
            if c in (self.name_col, self.roll_col, self.email_col):
                continue
            try:
                sample = self.df_raw[c].dropna().astype(str).head(200)
                if sample.empty:
                    continue
                numeric_series = pd.to_numeric(sample.str.replace("[^0-9.-]", "", regex=True), errors="coerce")
                if numeric_series.dropna().empty:
                    continue
                numeric_candidates.append(c)
            except Exception:
                pass
        self.subject_cols = numeric_candidates

    def set_subjects(self, subjects: List[str]):
        self.subject_cols = subjects

    def clean_and_compute(self) -> pd.DataFrame:
        if self.df_raw is None:
            raise ValueError("No data loaded.")
        if not self.subject_cols:
            raise ValueError("Subject columns not set/detected.")
        df = self.df_raw.copy()
        for s in self.subject_cols:
            df[s] = pd.to_numeric(df[s].astype(str).str.replace("[^0-9.-]", "", regex=True), errors="coerce")
        if self.name_col and self.name_col in df.columns:
            df["Duplicate"] = df.duplicated(subset=[self.name_col], keep=False)
        else:
            df["Duplicate"] = False
        df["Absent_Subjects"] = df[self.subject_cols].apply(lambda row: int(((row.isna()) | (row == 0)).sum()), axis=1)
        df["Is_Absent"] = df["Absent_Subjects"] > 0
        df["Total"] = df[self.subject_cols].sum(axis=1, skipna=True)
        df["Average"] = df["Total"] / max(1, len(self.subject_cols))
        pass_threshold = 35
        df["Result"] = df["Average"].apply(lambda x: "Pass" if (not pd.isna(x) and x >= pass_threshold) else "Fail")
        df["Grade"] = df["Average"].apply(grade_from_avg)
        try:
            df["Weakest_Subject"] = df[self.subject_cols].idxmin(axis=1)
            df["Strongest_Subject"] = df[self.subject_cols].idxmax(axis=1)
        except Exception:
            df["Weakest_Subject"] = ""
            df["Strongest_Subject"] = ""
        df["Rank"] = df["Total"].rank(method="min", ascending=False).astype('Int64')
        df["Feedback"] = df["Average"].apply(feedback_from_avg)
        self.df = df
        return df

    def subject_summary(self):
        if self.df is None:
            return pd.Series(dtype=float)
        return self.df[self.subject_cols].mean(numeric_only=True)

    def pass_fail_counts(self):
        if self.df is None or "Result" not in self.df.columns:
            return {}
        return self.df["Result"].value_counts().to_dict()

    def top_bottom(self):
        if self.df is None:
            return [], []
        df_sorted = self.df.sort_values("Total", ascending=False)
        top = df_sorted.head(3)[self.name_col].astype(str).tolist() if self.name_col in df_sorted.columns else []
        bot = df_sorted.tail(3)[self.name_col].astype(str).tolist() if self.name_col in df_sorted.columns else []
        return top, bot

    def save_to_db(self, table_name="results"):
        if self.df is None:
            raise ValueError("No analyzed DataFrame to save.")
        conn = sqlite3.connect(str(DB_FILE))
        self.df.to_sql(table_name, conn, if_exists="replace", index=False)
        conn.close()

    def run_predictor(self):
        if not SKLEARN_AVAILABLE:
            return None
        if self.df is None:
            return None
        if len(self.df) < 5:
            return None
        X_df = self.df[self.subject_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        X = X_df.values
        y = pd.to_numeric(self.df["Total"], errors="coerce").fillna(0).values
        model = LinearRegression()
        model.fit(X, y)
        preds = model.predict(X)
        self.df["Predicted_Total"] = np.round(preds, 2)
        return self.df["Predicted_Total"]

# PDF generation
def generate_student_pdf(row: pd.Series, subject_cols: List[str], out_path: str):
    if not REPORTLAB_AVAILABLE:
        raise EnvironmentError("reportlab not installed. Install via: pip install reportlab")
    c = canvas.Canvas(out_path, pagesize=A4)
    width, height = A4
    margin = 40
    y = height - margin
    # header
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(width / 2, y, "Student Record Card")
    y -= 30
    c.setFont("Helvetica", 11)
    # try multiple possible keys for name/roll
    name_candidates = ['Name','name','Student','student']
    roll_candidates = ['Roll','roll','Roll No','Roll No.','RollNo','ID','id']
    def first_present(series, keys):
        for k in keys:
            if k in series.index:
                return series.get(k, "")
        return ""
    name_text_val = first_present(row, name_candidates) or ""
    roll_text_val = first_present(row, roll_candidates) or ""
    c.drawString(margin, y, f"Name: {name_text_val}")
    c.drawRightString(width - margin, y, f"Roll: {roll_text_val}")
    y -= 24
    total = row.get("Total", "")
    avg = row.get("Average", "")
    grade = row.get("Grade", "")
    rank = row.get("Rank", "")
    c.drawString(margin, y, f"Total: {total}")
    try:
        c.drawString(margin + 180, y, f"Average: {avg:.2f}" if not pd.isna(avg) else f"Average: {avg}")
    except Exception:
        c.drawString(margin + 180, y, f"Average: {avg}")
    c.drawString(margin + 360, y, f"Grade: {grade}")
    c.drawRightString(width - margin, y, f"Rank: {rank}")
    y -= 28
    # subject table
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Subject")
    c.drawString(margin + 200, y, "Marks")
    y -= 14
    c.setLineWidth(0.5)
    c.line(margin, y, width - margin, y)
    y -= 8
    c.setFont("Helvetica", 11)
    for s in subject_cols:
        val = row.get(s, "")
        c.drawString(margin, y, str(s))
        c.drawString(margin + 200, y, str(val))
        y -= 16
        if y < 140:
            c.showPage()
            y = height - margin
    y -= 8
    c.setFont("Helvetica", 11)
    c.drawString(margin, y, f"Weakest Subject: {row.get('Weakest_Subject','')}")
    y -= 16
    c.drawString(margin, y, f"Strongest Subject: {row.get('Strongest_Subject','')}")
    y -= 20
    c.setFont("Helvetica-Oblique", 11)
    c.drawString(margin, y, f"Feedback: {row.get('Feedback','')}")
    y -= 30
    # embed chart image if exists
    try:
        subj = subject_cols
        marks = [0 if pd.isna(row.get(s)) else float(row.get(s)) for s in subj]
        fig, ax = plt.subplots(figsize=(4.5, 2.5))
        ax.bar(subj, marks)
        ax.set_ylim(0, max(MAX_MARK_PER_SUBJECT, max(marks) + 10) if marks else MAX_MARK_PER_SUBJECT)
        ax.set_title("Subject Marks")
        ax.tick_params(axis='x', rotation=30, labelsize=8)
        img_path = save_fig_to_temp(fig, f"chart_{abs(hash(str(name_text_val))) }")
        img = ImageReader(img_path)
        c.drawImage(img, margin, y - 160, width=400, height=160)
    except Exception:
        pass
    # QR code (optional)
    if QRCODE_AVAILABLE:
        try:
            qr_text = f"Name:{name_text_val}|Roll:{roll_text_val}|Total:{total}"
            qr_path = create_qr_image(qr_text)
            if qr_path:
                c.drawImage(qr_path, width - margin - 80, margin + 20, width=80, height=80)
        except Exception:
            pass
    c.showPage()
    c.save()

# Email helper
def send_email_with_attachment(smtp_server, port, user, password, to_email, subject, body, attachment_path, use_starttls=True, use_ssl=False, debug=False):
    import smtplib
    from email.message import EmailMessage
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = user
        msg["To"] = to_email
        msg.set_content(body)
        with open(attachment_path, "rb") as f:
            file_data = f.read()
            file_name = os.path.basename(attachment_path)
        msg.add_attachment(file_data, maintype="application", subtype="pdf", filename=file_name)
    except Exception as e:
        return False, f"Preparing message failed: {e}"

    try:
        if use_ssl:
            if debug: print("Trying SMTP_SSL...")
            with smtplib.SMTP_SSL(smtp_server, port, timeout=20) as smtp:
                if debug: smtp.set_debuglevel(1)
                smtp.login(user, password)
                smtp.send_message(msg)
            return True, None
        else:
            if debug: print("Trying SMTP then STARTTLS...")
            with smtplib.SMTP(smtp_server, port, timeout=20) as smtp:
                if debug: smtp.set_debuglevel(1)
                smtp.ehlo()
                if use_starttls:
                    smtp.starttls()
                    smtp.ehlo()
                smtp.login(user, password)
                smtp.send_message(msg)
            return True, None
    except Exception as e:
        if debug: print("Email error:", e)
        return False, str(e)

# GUI Application
class SmartResultApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1220x760")
        self._closing = False
        self._after_ids = set()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.analyzer = Analyzer()
        self.df_display: Optional[pd.DataFrame] = None

        # Load saved SMTP config
        self.smtp_config = SMTP_CONFIG.copy()

        # Tabs
        self.tabview = ctk.CTkTabview(self, width=1200)
        self.tabview.pack(padx=12, pady=12, fill="both", expand=True)
        self.tab_upload = self.tabview.add("📁 Upload Data")
        self.tab_analyze = self.tabview.add("📊 Analyze Results")
        self.tab_visual = self.tabview.add("📈 Visualize Trends")
        self.tab_report = self.tabview.add("🧾 Generate Reports")
        self.tab_email = self.tabview.add("✉️ Email Reports")

        self._build_upload_tab()
        self._build_analyze_tab()
        self._build_visual_tab()
        self._build_report_tab()
        self._build_email_tab()

        self.status_var = tk.StringVar(value="Ready")
        self.status_bar = ctk.CTkLabel(self, textvariable=self.status_var, anchor="w")
        self.status_bar.pack(fill="x", padx=6, pady=(0,6))

    def safe_after(self, delay, func, *args):
        try:
            if self._closing or not self.winfo_exists():
                return None
            after_id = self.after(delay, func, *args)
            try:
                self._after_ids.add(after_id)
            except Exception:
                pass
            return after_id
        except Exception:
            return None

    # Upload tab
    def _build_upload_tab(self):
        frame = self.tab_upload
        left = ctk.CTkFrame(frame)
        left.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkButton(left, text="📂 Load CSV / Excel", command=self.load_file, width=240).pack(pady=(6,8))
        self.detect_label = ctk.CTkLabel(left, text="No file loaded. Detected columns will show here.", anchor="w", justify="left")
        self.detect_label.pack(pady=(6,8), padx=4)

        ctk.CTkLabel(left, text="Override Subjects (comma separated):").pack(anchor="w", padx=4)
        self.entry_subjects = ctk.CTkEntry(left, placeholder_text="e.g. Math,Physics,Chemistry")
        self.entry_subjects.pack(fill="x", padx=4, pady=(4,6))
        ctk.CTkButton(left, text="Set Subjects", command=self.on_set_subjects).pack(pady=(0,8))
        ctk.CTkButton(left, text="Preview Basic Stats", command=self.preview_basic_stats).pack(pady=(0,8))

        # Report buttons (generate all / print selected)
        frame_reports = ctk.CTkFrame(left)
        frame_reports.pack(pady=(6,8))
        ctk.CTkButton(frame_reports, text="🧾 Generate All Reports", command=self.generate_all_pdfs, width=200).pack(side="left", padx=6)
        ctk.CTkButton(frame_reports, text="🖨️ Print Selected Record Card", command=self.generate_selected_pdf, width=200).pack(side="left", padx=6)

        right = ctk.CTkFrame(frame)
        right.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.tree = ttk.Treeview(right, show="headings")
        self.tree.pack(side="left", fill="both", expand=True)
        vsb = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        vsb.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=vsb.set)

    def load_file(self):
        path = filedialog.askopenfilename(title="Select CSV or Excel", filetypes=[("CSV & Excel", "*.csv *.xlsx"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = self.analyzer.load_file(path)
            self.df_display = df
            self.populate_tree(df)
            namec = self.analyzer.name_col or "Not detected"
            rollc = self.analyzer.roll_col or "Not detected"
            emailc = self.analyzer.email_col or "Not detected"
            subs = ", ".join(self.analyzer.subject_cols) if self.analyzer.subject_cols else "None detected"
            self.detect_label.configure(text=f"Detected -> Name: {namec}  |  Roll: {rollc}  | Email: {emailc}\nSubjects: {subs}")
            self.status_var.set(f"Loaded {os.path.basename(path)} ({len(df)} rows)")
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            traceback.print_exc()

    def populate_tree(self, df: pd.DataFrame):
        for r in self.tree.get_children():
            self.tree.delete(r)
        cols = list(df.columns)
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=120, anchor="center")
        for _, row in df.iterrows():
            vals = ["" if pd.isna(row.get(c)) else str(row.get(c)) for c in cols]
            self.tree.insert("", "end", values=vals)

    def on_set_subjects(self):
        txt = self.entry_subjects.get().strip()
        if not txt:
            messagebox.showinfo("Input", "Please enter comma-separated subjects.")
            return
        cols = [s.strip() for s in txt.split(",") if s.strip()]
        self.analyzer.set_subjects(cols)
        self.detect_label.configure(text=f"Subjects overridden: {', '.join(cols)}")
        self.status_var.set("Subjects manually set.")

    def preview_basic_stats(self):
        if self.analyzer.df_raw is None:
            messagebox.showwarning("No file", "Load CSV/Excel first.")
            return
        df = self.analyzer.df_raw
        msg = f"Rows: {len(df)}\nColumns: {len(df.columns)}\nDetected Name: {self.analyzer.name_col}\nDetected Roll: {self.analyzer.roll_col}\nDetected Email: {self.analyzer.email_col}\nSubjects: {', '.join(self.analyzer.subject_cols) or 'None'}"
        messagebox.showinfo("Preview", msg)

    # Single selected student PDF
    def generate_selected_pdf(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first and generate PDFs.")
            return
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Select", "Select a student row from the table.")
            return
        row_values = self.tree.item(selected[0])["values"]
        cols = self.tree["columns"]
        row_dict = dict(zip(cols, row_values))
        # try identify by roll or name
        matches = self.analyzer.df
        if self.analyzer.roll_col and row_dict.get(self.analyzer.roll_col):
            matches = matches[matches[self.analyzer.roll_col].astype(str) == str(row_dict[self.analyzer.roll_col])]
        elif self.analyzer.name_col and row_dict.get(self.analyzer.name_col):
            matches = matches[matches[self.analyzer.name_col].astype(str) == str(row_dict[self.analyzer.name_col])]
        if matches.empty:
            messagebox.showinfo("Not found", "Selected student not found in analyzed data.")
            return
        student_row = matches.iloc[0]
        subjects = self.analyzer.subject_cols
        name = str(student_row.get(self.analyzer.name_col, "student"))[:40]
        roll = str(student_row.get(self.analyzer.roll_col, ""))[:20] if self.analyzer.roll_col else ""
        fname = f"{roll}_{name}".replace(" ", "_")
        out_path = REPORTS_DIR / f"{safe_filename(fname)}_report.pdf"
        try:
            generate_student_pdf(student_row, subjects, str(out_path))
            messagebox.showinfo("Saved", f"Generated PDF for {name}:\n{out_path}")
            self.status_var.set(f"Generated PDF for {name}")
        except Exception as e:
            messagebox.showerror("PDF error", f"Failed to generate PDF: {e}")

    # Analyze tab
    def _build_analyze_tab(self):
        frame = self.tab_analyze
        toolbar = ctk.CTkFrame(frame)
        toolbar.pack(fill="x", padx=8, pady=8)
        ctk.CTkButton(toolbar, text="🔍 Analyze Data", command=self.analyze_action).pack(side="left", padx=6)
        ctk.CTkButton(toolbar, text="⬇️ Export Results", command=self.export_results).pack(side="left", padx=6)
        ctk.CTkButton(toolbar, text="💾 Save to DB", command=self.save_to_db).pack(side="left", padx=6)
        ctk.CTkButton(toolbar, text="🤖 Run Predictor", command=self.run_predictor).pack(side="left", padx=6)
        ctk.CTkLabel(toolbar, text="Search:").pack(side="left", padx=(12,4))
        self.search_entry = ctk.CTkEntry(toolbar, width=220)
        self.search_entry.pack(side="left", padx=(0,6))
        ctk.CTkButton(toolbar, text="Search", command=self.search_table).pack(side="left", padx=6)

        stats_frame = ctk.CTkFrame(frame)
        stats_frame.pack(fill="both", expand=True, padx=8, pady=8)
        self.stats_text = tk.Text(stats_frame, height=20, wrap="word")
        self.stats_text.pack(fill="both", expand=True, padx=6, pady=6)

    def analyze_action(self):
        try:
            df = self.analyzer.clean_and_compute()
        except Exception as e:
            messagebox.showerror("Analyze error", str(e))
            return
        self.df_display = df
        self.populate_tree(df)
        subj_summary = self.analyzer.subject_summary()
        pf = self.analyzer.pass_fail_counts()
        top, bot = self.analyzer.top_bottom()
        lines = []
        try:
            lines.append(f"Class Average: {df['Average'].mean():.2f}")
            lines.append(f"Highest Total: {df['Total'].max():.2f}    Lowest Total: {df['Total'].min():.2f}")
        except Exception:
            lines.append("Class statistics unavailable")
        lines.append(f"Pass: {pf.get('Pass',0)}    Fail: {pf.get('Fail',0)}")
        lines.append(f"Topper(s): {', '.join(top)}")
        lines.append(f"Lowest(s): {', '.join(bot)}")
        lines.append("\nSubject Averages:")
        for c, v in subj_summary.items():
            try:
                lines.append(f"  {c}: {v:.2f}")
            except Exception:
                lines.append(f"  {c}: {v}")
        lines.append("\nTop 5 Students:")
        try:
            top5 = df.sort_values("Total", ascending=False).head(5)
            for _, r in top5.iterrows():
                nm = r.get(self.analyzer.name_col, "")
                lines.append(f"  {nm} — Total: {r['Total']:.2f}  Rank: {r['Rank']}")
        except Exception:
            lines.append("  Unable to list top students.")
        self.stats_text.delete("1.0", "end")
        self.stats_text.insert("1.0", "\n".join(lines))
        self.status_var.set("Analysis complete.")

    def export_results(self):
        if self.df_display is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel workbook","*.xlsx"), ("CSV file","*.csv")])
        if not path:
            return
        try:
            if path.lower().endswith(".xlsx"):
                self.df_display.to_excel(path, index=False)
            else:
                self.df_display.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved to: {path}")
        except Exception as e:
            messagebox.showerror("Export error", str(e))

    def save_to_db(self):
        try:
            self.analyzer.save_to_db()
            messagebox.showinfo("Saved", f"Saved analyzed results to DB: {DB_FILE}")
        except Exception as e:
            messagebox.showerror("DB Save error", str(e))

    def search_table(self):
        q = self.search_entry.get().strip().lower()
        if not q:
            if self.df_display is not None:
                self.populate_tree(self.df_display)
            return
        if self.df_display is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        df = self.df_display
        mask = pd.Series([False]*len(df))
        if self.analyzer.name_col and self.analyzer.name_col in df.columns:
            mask = mask | df[self.analyzer.name_col].astype(str).str.lower().str.contains(q)
        if self.analyzer.roll_col and self.analyzer.roll_col in df.columns:
            mask = mask | df[self.analyzer.roll_col].astype(str).str.lower().str.contains(q)
        filtered = df[mask]
        if filtered.empty:
            messagebox.showinfo("Search", "No matching records found.")
        else:
            self.populate_tree(filtered)
            self.status_var.set(f"Found {len(filtered)} matching rows.")

    def run_predictor(self):
        if not SKLEARN_AVAILABLE:
            messagebox.showerror("Missing", "scikit-learn not installed. Install via pip install scikit-learn")
            return
        try:
            preds = self.analyzer.run_predictor()
            if preds is None:
                messagebox.showinfo("Predictor", "Not enough rows to train predictor (need >=5).")
                return
            self.populate_tree(self.analyzer.df)
            messagebox.showinfo("Predictor", "Predicted totals added as 'Predicted_Total'.")
        except Exception as e:
            messagebox.showerror("Predictor error", str(e))

    # Visual tab
    def _build_visual_tab(self):
        frame = self.tab_visual
        tools = ctk.CTkFrame(frame)
        tools.pack(fill="x", padx=8, pady=8)
        ctk.CTkButton(tools, text="Bar: Totals", command=self.plot_totals).pack(side="left", padx=6)
        ctk.CTkButton(tools, text="Pie: Pass/Fail", command=self.plot_passfail).pack(side="left", padx=6)
        ctk.CTkButton(tools, text="Bar: Subject Avg", command=self.plot_subject_avg).pack(side="left", padx=6)
        self.chart_area = ctk.CTkFrame(frame)
        self.chart_area.pack(fill="both", expand=True, padx=8, pady=8)

    def clear_chart_area(self):
        for w in self.chart_area.winfo_children():
            w.destroy()

    def plot_totals(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        self.clear_chart_area()
        df = self.analyzer.df.sort_values("Total", ascending=False).head(30)
        fig, ax = plt.subplots(figsize=(9,4))
        names = df[self.analyzer.name_col].astype(str) if self.analyzer.name_col in df.columns else df.index.astype(str)
        ax.bar(names, df["Total"])
        ax.set_title("Top Students by Total")
        ax.tick_params(axis='x', rotation=60)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_area)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_passfail(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        self.clear_chart_area()
        pf = self.analyzer.df["Result"].value_counts()
        fig, ax = plt.subplots(figsize=(6,5))
        ax.pie(pf, labels=pf.index.tolist(), autopct="%1.1f%%", startangle=90)
        ax.set_title("Pass / Fail")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_area)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_subject_avg(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        self.clear_chart_area()
        subj = self.analyzer.subject_summary()
        fig, ax = plt.subplots(figsize=(8,4))
        ax.bar(subj.index.astype(str), subj.values)
        ax.set_title("Subject Averages")
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_area)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # Reports tab
    def _build_report_tab(self):
        frame = self.tab_report
        top = ctk.CTkFrame(frame)
        top.pack(fill="x", padx=8, pady=8)
        ctk.CTkButton(top, text="🧾 Generate PDF Reports (All)", command=self.generate_all_pdfs).pack(side="left", padx=6)
        ctk.CTkButton(top, text="Open Reports Folder", command=self.open_reports_folder).pack(side="left", padx=6)
        ctk.CTkLabel(frame, text="PDF generation uses reportlab and creates per-student charts & QR (if available).", wraplength=900).pack(padx=8, pady=(6,12))

    def generate_all_pdfs(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        if not REPORTLAB_AVAILABLE:
            if messagebox.askyesno("Missing", "reportlab not installed. Install now?"):
                messagebox.showinfo("Install", "Run: pip install reportlab pillow")
            return
        df = self.analyzer.df
        subjects = self.analyzer.subject_cols
        count = 0
        for idx, row in df.iterrows():
            try:
                name = str(row.get(self.analyzer.name_col, f"student_{idx}"))[:40]
                roll = str(row.get(self.analyzer.roll_col, idx))[:20] if self.analyzer.roll_col else str(idx)
                fname = f"{roll}_{name}".replace(" ", "_")
                out_path = REPORTS_DIR / f"{safe_filename(fname)}_report.pdf"
                generate_student_pdf(row, subjects, str(out_path))
                count += 1
            except Exception as e:
                print("PDF error:", e)
        messagebox.showinfo("PDFs", f"Generated {count} PDFs in {REPORTS_DIR}")
        self.status_var.set(f"Generated {count} PDFs")

    def open_reports_folder(self):
        path = str(REPORTS_DIR)
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)
            elif sys.platform.startswith("darwin"):
                os.system(f'open "{path}"')
            else:
                os.system(f'xdg-open "{path}"')
        except Exception:
            messagebox.showinfo("Reports folder", f"Open folder at: {path}")

    # Email tab
    def _build_email_tab(self):
        frame = self.tab_email
        cfg = ctk.CTkFrame(frame)
        cfg.pack(fill="x", padx=8, pady=8)
        left = ctk.CTkFrame(cfg)
        left.pack(side="left", padx=8, pady=4)
        ctk.CTkLabel(left, text="SMTP Email Configuration", anchor="w").pack(anchor="w", pady=(4,6))
        self.smtp_server_var = tk.StringVar(value=self.smtp_config.get("server","smtp.gmail.com"))
        self.smtp_port_var = tk.IntVar(value=self.smtp_config.get("port",587))
        self.smtp_user_var = tk.StringVar(value=self.smtp_config.get("user",""))
        self.smtp_pass_var = tk.StringVar(value=self.smtp_config.get("password",""))
        self.smtp_tls_var = tk.BooleanVar(value=self.smtp_config.get("use_tls", True))
        self.smtp_ssl_var = tk.BooleanVar(value=self.smtp_config.get("use_ssl", False))

        tk.Label(left, text="SMTP Server:").pack(anchor="w")
        self.ent_smtp_server = ctk.CTkEntry(left, textvariable=self.smtp_server_var, width=360)
        self.ent_smtp_server.pack(anchor="w", pady=(2,6))
        tk.Label(left, text="Port:").pack(anchor="w")
        self.ent_smtp_port = ctk.CTkEntry(left, textvariable=self.smtp_port_var, width=120)
        self.ent_smtp_port.pack(anchor="w", pady=(2,6))
        tk.Label(left, text="Email/Username:").pack(anchor="w")
        self.ent_smtp_user = ctk.CTkEntry(left, textvariable=self.smtp_user_var, width=360)
        self.ent_smtp_user.pack(anchor="w", pady=(2,6))
        tk.Label(left, text="Password (App password recommended):").pack(anchor="w")
        self.ent_smtp_pass = ctk.CTkEntry(left, textvariable=self.smtp_pass_var, width=300, show="*")
        self.ent_smtp_pass.pack(anchor="w", pady=(2,6))
        self.chk_tls = ctk.CTkCheckBox(left, text="Use TLS (STARTTLS)", variable=self.smtp_tls_var)
        self.chk_tls.pack(anchor="w", pady=(2,2))
        self.chk_ssl = ctk.CTkCheckBox(left, text="Use SSL (direct SSL)", variable=self.smtp_ssl_var)
        self.chk_ssl.pack(anchor="w", pady=(2,6))

        btn_frame = ctk.CTkFrame(left)
        btn_frame.pack(anchor="w", pady=(4,6))
        ctk.CTkButton(btn_frame, text="Save Configuration", command=self.save_smtp_config).pack(side="left", padx=6)
        ctk.CTkButton(btn_frame, text="Test Connection", command=self.test_smtp_connection).pack(side="left", padx=6)

        right = ctk.CTkFrame(cfg)
        right.pack(side="right", padx=8, pady=4)
        ctk.CTkLabel(right, text="Email Actions", anchor="w").pack(anchor="w", pady=(4,6))
        ctk.CTkButton(right, text="Send Test Email", command=self.send_test_email).pack(pady=(2,6))
        ctk.CTkButton(right, text="Email Selected Student", command=self.email_selected_student).pack(pady=(2,6))
        ctk.CTkButton(right, text="Bulk Email All (use with caution)", command=self.email_all_students_confirm).pack(pady=(2,6))

        ctk.CTkLabel(frame, text="For Gmail: create App Password and use smtp.gmail.com, port 587 (TLS).", wraplength=900).pack(padx=8, pady=(8,12))

    def save_smtp_config(self):
        SMTP_CONFIG["server"] = self.smtp_server_var.get()
        SMTP_CONFIG["port"] = int(self.smtp_port_var.get())
        SMTP_CONFIG["user"] = self.smtp_user_var.get()
        SMTP_CONFIG["password"] = self.smtp_pass_var.get()
        SMTP_CONFIG["use_tls"] = bool(self.smtp_tls_var.get())
        SMTP_CONFIG["use_ssl"] = bool(self.smtp_ssl_var.get())
        save_json_file(SMTP_CONFIG_FILE, SMTP_CONFIG)
        messagebox.showinfo("Saved", "SMTP configuration saved.")

    def test_smtp_connection(self):
        server = self.smtp_server_var.get()
        port = int(self.smtp_port_var.get())
        user = self.smtp_user_var.get()
        password = self.smtp_pass_var.get()
        use_tls = bool(self.smtp_tls_var.get())
        use_ssl = bool(self.smtp_ssl_var.get())
        import smtplib
        try:
            if use_ssl:
                with smtplib.SMTP_SSL(server, port, timeout=15) as smtp:
                    smtp.login(user, password)
            else:
                with smtplib.SMTP(server, port, timeout=15) as smtp:
                    smtp.ehlo()
                    if use_tls:
                        smtp.starttls()
                        smtp.ehlo()
                    smtp.login(user, password)
            messagebox.showinfo("Success", "SMTP connection/authentication succeeded.")
        except Exception as e:
            messagebox.showerror("Connection failed", f"SMTP test failed:\n{e}\n\nCheck server, port, credentials, and network.")
            print("SMTP test error:", e)

    def send_test_email(self):
        server = self.smtp_server_var.get()
        port = int(self.smtp_port_var.get())
        user = self.smtp_user_var.get()
        password = self.smtp_pass_var.get()
        use_tls = bool(self.smtp_tls_var.get())
        use_ssl = bool(self.smtp_ssl_var.get())
        to_email = simpledialog.askstring("Recipient", "Recipient email for test:")
        if not to_email:
            return
        tmp_pdf = REPORTS_DIR / f"test_email_{int(datetime.datetime.now().timestamp())}.pdf"
        try:
            if REPORTLAB_AVAILABLE:
                c = canvas.Canvas(str(tmp_pdf), pagesize=A4)
                c.drawString(50, 800, "Test Email from Smart Result Dashboard")
                c.drawString(50, 780, f"Time: {datetime.datetime.now()}")
                c.save()
            else:
                with open(tmp_pdf, "wb") as f:
                    f.write(b"%PDF-1.0\n%Test PDF\n")
        except Exception as e:
            messagebox.showerror("PDF error", f"Failed to create test PDF: {e}")
            return
        subject = "Test Email from Smart Result Dashboard"
        body = "This is a test email with PDF attachment."
        ok, err = send_email_with_attachment(server, port, user, password, to_email, subject, body, str(tmp_pdf), use_starttls=use_tls, use_ssl=use_ssl, debug=True)
        if ok:
            messagebox.showinfo("Success", f"Test email sent to {to_email}")
        else:
            messagebox.showerror("Failed", f"Failed to send test email:\n{err}")

    def email_selected_student(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first and generate PDFs.")
            return
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Select", "Select a student row from Upload tab preview treeview.")
            return
        row_values = self.tree.item(selected[0])["values"]
        cols = self.tree["columns"]
        row_dict = dict(zip(cols, row_values))
        matches = self.analyzer.df
        if self.analyzer.name_col and row_dict.get(self.analyzer.name_col):
            matches = matches[matches[self.analyzer.name_col].astype(str) == str(row_dict[self.analyzer.name_col])]
        elif self.analyzer.roll_col and row_dict.get(self.analyzer.roll_col):
            matches = matches[matches[self.analyzer.roll_col].astype(str) == str(row_dict[self.analyzer.roll_col])]
        if matches.empty:
            messagebox.showinfo("Not found", "Selected student not found in analyzed data.")
            return
        student_row = matches.iloc[0]
        if not REPORTLAB_AVAILABLE:
            messagebox.showerror("Missing", "reportlab not installed. Install with pip install reportlab")
            return
        name = str(student_row.get(self.analyzer.name_col, "student"))[:40]
        roll = str(student_row.get(self.analyzer.roll_col, ""))[:20] if self.analyzer.roll_col else ""
        fname = f"{roll}_{name}".replace(" ", "_")
        out_path = REPORTS_DIR / f"{safe_filename(fname)}_report.pdf"
        try:
            generate_student_pdf(student_row, self.analyzer.subject_cols, str(out_path))
        except Exception as e:
            messagebox.showerror("PDF error", f"Failed to generate PDF: {e}")
            return

        server = self.smtp_server_var.get()
        port = int(self.smtp_port_var.get())
        user = self.smtp_user_var.get()
        password = self.smtp_pass_var.get()
        use_tls = bool(self.smtp_tls_var.get())
        use_ssl = bool(self.smtp_ssl_var.get())

        recipient = ""
        if self.analyzer.email_col and self.analyzer.email_col in student_row.index:
            recipient = str(student_row.get(self.analyzer.email_col, "")).strip()
        to_email = simpledialog.askstring("Recipient", "Recipient email (student):", initialvalue=recipient)
        if not to_email:
            return
        subject = f"Report Card: {name}"
        body = f"Dear {name},\n\nPlease find your report attached.\n\nRegards,\nSchool"
        ok, err = send_email_with_attachment(server, port, user, password, to_email, subject, body, str(out_path), use_starttls=use_tls, use_ssl=use_ssl, debug=True)
        if ok:
            messagebox.showinfo("Success", f"Report card sent to {to_email}!")
        else:
            messagebox.showerror("Email Failed", f"Failed to send email:\n{err}\n\nCheck console for SMTP debug info.")

    def email_all_students_confirm(self):
        if not messagebox.askyesno("Confirm", "This will attempt to email all generated PDFs. Are you sure?"):
            return
        self.email_all_students()

    def email_all_students(self):
        if self.analyzer.df is None:
            messagebox.showwarning("No data", "Analyze data first.")
            return
        if not REPORTLAB_AVAILABLE:
            messagebox.showerror("Missing", "reportlab not installed.")
            return
        server = self.smtp_server_var.get()
        port = int(self.smtp_port_var.get())
        user = self.smtp_user_var.get()
        password = self.smtp_pass_var.get()
        use_tls = bool(self.smtp_tls_var.get())
        use_ssl = bool(self.smtp_ssl_var.get())
        failures = []
        successes = 0
        df = self.analyzer.df
        for idx, row in df.iterrows():
            name = str(row.get(self.analyzer.name_col, f"student_{idx}"))[:40]
            roll = str(row.get(self.analyzer.roll_col, idx))[:20] if self.analyzer.roll_col else str(idx)
            fname = f"{roll}_{name}".replace(" ", "_")
            out_path = REPORTS_DIR / f"{safe_filename(fname)}_report.pdf"
            try:
                generate_student_pdf(row, self.analyzer.subject_cols, str(out_path))
            except Exception as e:
                failures.append((name, f"PDF error: {e}"))
                continue
            recipient = ""
            if self.analyzer.email_col and self.analyzer.email_col in row.index:
                recipient = str(row.get(self.analyzer.email_col, "")).strip()
            if not recipient:
                failures.append((name, "No email address found"))
                continue
            subject = f"Report Card: {name}"
            body = f"Dear {name},\n\nPlease find your report attached.\n\nRegards,\nSchool"
            ok, err = send_email_with_attachment(server, port, user, password, recipient, subject, body, str(out_path), use_starttls=use_tls, use_ssl=use_ssl, debug=False)
            if ok:
                successes += 1
            else:
                failures.append((name, err))
        msg = f"Emails sent: {successes}\nFailures: {len(failures)}"
        if failures:
            details = "\n".join([f"{n}: {e}" for n,e in failures[:10]])
            msg += "\n\nSome failures:\n" + details
        messagebox.showinfo("Bulk Email", msg)

    def on_close(self):
        self._closing = True
        try:
            for job in list(self._after_ids):
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
            self._after_ids.clear()
        except Exception:
            pass
        try:
            for f in TEMP_DIR.glob("*"):
                try:
                    f.unlink()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            super().destroy()
        except Exception:
            try:
                self.destroy()
            except Exception:
                pass

# Run app
if __name__ == "__main__":
    app = SmartResultApp()
    app.mainloop()
