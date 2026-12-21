"""
Dashboard Prediksi Financial Distress
Sektor Consumer Non-Cyclicals (Bursa Efek Indonesia) — model GBDT + Optuna

Cara menjalankan:  streamlit run app.py

Seluruh data dan hasil perhitungan dibaca dari SATU file Excel:
    DATA_DASHBOARD_FINANCIAL_DISTRESS.xlsx
Model GBDT terbaik (Eksperimen 1: GBDT + Zmijewski) dibangun ulang saat aplikasi dibuka
memakai data training 2023-2024 (StandardScaler -> SMOTE -> GBDT) dan hyperparameter pada sheet "PARAMETER MODEL",
sehingga hasilnya identik dengan notebook penelitian.
"""
import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

# =====================================================================================
# 1. KONFIGURASI
# =====================================================================================
st.set_page_config(page_title="Dashboard Prediksi Financial Distress", page_icon="📊", layout="wide",
                   initial_sidebar_state="collapsed")
st.set_option("client.toolbarMode", "minimal")
st.set_option("client.showSidebarNavigation", False)

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "DATA_DASHBOARD_FINANCIAL_DISTRESS.xlsx"
HERO_IMG = BASE_DIR / "hero.jpg"
# Foto profil: letakkan file foto_profil.jpg / .jpeg / .png di folder yang sama dengan app.py
FOTO_PROFIL_NAMA = ("foto_profil.jpg", "foto_profil.jpeg", "foto_profil.png")

# Palet warna: #67A2C5 (biru), #9BCEC1 (mint), #FFEBD3 (krem), #FFB6A6 (salem)
PRIMARY, MINT, CREAM, SALMON = "#67A2C5", "#9BCEC1", "#FFEBD3", "#FFB6A6"
NAVY, DARK_BLUE, MUTED, GRID = "#23405A", "#3F7DA3", "#5D7385", "#E3EEF2"
RED, RED_SOFT, GREEN, GREEN_SOFT, YELLOW = "#D64545", "#FDE8E8", "#2E9E6A", "#E3F5EC", "#E0A526"

FEATURES = ["PBV", "CFO", "DER", "ROE", "TATO"]
FEATURE_NAMES = {
    "PBV": "Price to Book Value (PBV)",
    "CFO": "Cash Flow from Operations (CFO)",
    "DER": "Debt to Equity Ratio (DER)",
    "ROE": "Return on Equity (ROE)",
    "TATO": "Total Asset Turnover (TATO)",
}
FEATURE_DESC = {
    "PBV": "Harga penutupan saham dibagi nilai buku per saham (total ekuitas dibagi jumlah saham beredar)",
    "CFO": "Arus kas dibagi total aset",
    "DER": "Total liabilitas dibagi total ekuitas",
    "ROE": "Laba bersih dibagi total ekuitas",
    "TATO": "Penjualan dibagi total aset",
}
FEATURE_GROUP = {"PBV": "Nilai Pasar", "CFO": "Likuiditas", "DER": "Leverage", "ROE": "Profitabilitas", "TATO": "Aktivitas"}
POS_LABEL, NEG_LABEL = "Financial Distress", "Non-Financial Distress"
YEARS, TRAIN_YEARS, TEST_YEAR = [2023, 2024, 2025], [2023, 2024], 2025
RAW_COLS = {"PBV (X1)": "PBV", "CFO(X2)": "CFO", "DER(X3)": "DER", "ROE (X4)": "ROE", "TATO (X5)": "TATO"}
INT_PARAMS = ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf")
HP_NAMES = ("n_estimators", "learning_rate", "max_depth", "subsample", "max_features", "min_samples_split", "min_samples_leaf")

AUTHOR = [
    ("Nama", "Artika Putri Rahmawati"),
    ("NRP", "2043231050"),
    ("Departemen", "Statistika Bisnis"),
    ("Fakultas", "Vokasi"),
    ("Institusi", "Institut Teknologi Sepuluh Nopember (ITS)"),
    ("Dosen Pembimbing", "Noviyanti Santoso, S.Si., M.Si., Ph.D."),
    ("Judul Tugas Akhir", "Prediksi Financial Distress pada Perusahaan Sektor Consumer Non-Cyclicals yang Terdaftar di Bursa Efek Indonesia"),
]
# Isi kontak di sini, contoh: KONTAK = "nama@email.com / linkedin.com/in/nama"
KONTAK = ""

PAGES = ["🏠  Home", "🔮  Prediksi Financial Distress", "📈  Analisis Investor",
         "📂  Input Excel", "📘  Panduan Penggunaan", "👤  Profil Penulis"]

# =====================================================================================
# 2. TAMPILAN (CSS)
# =====================================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { --cream:#FFEBD3; --mint:#9BCEC1; --primary:#67A2C5; --salmon:#FFB6A6; --navy:#23405A; --primary-dark:#3F7DA3; --muted:#5D7385; }
html, body, .stApp, .stMarkdown, p, li, h1, h2, h3, h4, label, button, input, textarea, td, th {
  font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; }
[data-testid="stIconMaterial"], span.material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.stApp { background: linear-gradient(180deg, #FFF6EC 0%, var(--cream) 100%); color: var(--navy); }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3, h4 { color: var(--navy); font-weight: 700; }
p, li, label { color: var(--navy); }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; height: 0; }

.topbar { background: linear-gradient(120deg, var(--primary) 0%, var(--primary-dark) 100%); border-radius: 22px;
  padding: 18px 26px; color: #fff; box-shadow: 0 10px 28px rgba(63,125,163,.25); display: flex; align-items: center; gap: 16px; }
.topbar .logo { width: 48px; height: 48px; border-radius: 14px; background: rgba(255,255,255,.16);
  display: flex; align-items: center; justify-content: center; font-size: 26px; }
.topbar .t1 { font-size: 1.25rem; font-weight: 800; line-height: 1.2; color: #fff; }
.topbar .t2 { font-size: .86rem; opacity: .9; color: #fff; }
.nav-label { font-size: .78rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; margin: 0 0 4px 2px; }
div[data-testid="stSelectbox"] > div > div { border-radius: 14px !important; border: 1.5px solid var(--mint) !important;
  background: #fff !important; min-height: 46px; font-weight: 600; color: var(--navy); }

.page-title { margin: 22px 0 6px 0; }
.page-title h1 { font-size: 1.9rem; margin: 0; }
.page-title p { color: var(--muted); margin: 4px 0 0 0; font-size: .98rem; }
.chip { display: inline-block; background: #fff; border: 1px solid var(--mint); color: var(--primary-dark);
  border-radius: 999px; padding: 3px 12px; font-size: .78rem; font-weight: 700; margin-bottom: 8px; }
.card { background: #fff; border: 1px solid var(--mint); border-radius: 18px; padding: 20px 22px;
  box-shadow: 0 4px 16px rgba(35,64,90,.07); height: 100%; }
.card h4 { margin-top: 0; }
.card-soft { background: rgba(255,255,255,.65); border: 1px dashed var(--mint); }
.card-blue { background: linear-gradient(135deg, #EAF4F9 0%, #fff 100%); border-color: var(--mint); }
.section-title { font-size: 1.15rem; font-weight: 800; color: var(--navy); margin: 26px 0 10px 0; display: flex; align-items: center; gap: 8px; }
.section-title::before { content: ""; width: 6px; height: 22px; border-radius: 4px; background: var(--salmon); display: inline-block; }
.txt { color: var(--navy); line-height: 1.65; margin: 0 0 10px 0; }
.small { font-size: .82rem; color: var(--muted); line-height: 1.5; }

.kpi { background: #fff; border: 1px solid var(--mint); border-radius: 16px; padding: 16px 18px; height: 100%; }
.kpi .lbl { font-size: .8rem; color: var(--muted); font-weight: 600; }
.kpi .val { font-size: 1.7rem; font-weight: 800; color: var(--navy); line-height: 1.25; }
.kpi .sub { font-size: .78rem; color: var(--muted); }
.kpi.accent { background: linear-gradient(135deg, var(--primary), var(--primary-dark)); border: none; }
.kpi.accent .lbl, .kpi.accent .val, .kpi.accent .sub { color: #fff; }

.result { border-radius: 18px; padding: 18px 20px; border: 1.5px solid; height: 100%; }
.result.fd  { background: #FDE8E8; border-color: #D64545; }
.result.nfd { background: #E3F5EC; border-color: #2E9E6A; }
.result .yr { font-size: .85rem; font-weight: 700; color: var(--muted); }
.result .cls { font-size: 1.15rem; font-weight: 800; margin: 2px 0; display: flex; align-items: center; gap: 8px; }
.result.fd .cls { color: #B12F2F; }
.result.nfd .cls { color: #1F7A50; }
.result .prob { font-size: .92rem; color: var(--navy); }
.result .note { font-size: .78rem; color: var(--muted); margin-top: 6px; }
.dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex: 0 0 12px; }
.dot.fd { background: #D64545; } .dot.nfd { background: #2E9E6A; } .dot.warn { background: #E0A526; } .dot.orange { background: #E07B26; }

.badge { display: inline-block; white-space: nowrap; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700; }
.badge.fd { background: #FDE8E8; color: #B12F2F; }
.badge.nfd { background: #E3F5EC; color: #1F7A50; }
.badge.info { background: #EAF4F9; color: var(--primary-dark); }

table.tbl { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .92rem; }
table.tbl th { background: linear-gradient(180deg, var(--primary), var(--primary-dark)); color: #fff; text-align: left; padding: 10px 12px; font-weight: 700; }
table.tbl th:first-child { border-top-left-radius: 12px; }
table.tbl th:last-child { border-top-right-radius: 12px; }
table.tbl td { padding: 9px 12px; border-bottom: 1px solid #E3EEF2; color: var(--navy); vertical-align: top; background: #fff; }
table.tbl td.num, table.tbl th.num { text-align: right; font-variant-numeric: tabular-nums; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  background: linear-gradient(120deg, var(--primary), var(--primary-dark)) !important; color: #fff !important; border: none !important; border-radius: 12px !important;
  font-weight: 700 !important; padding: .6rem 1.4rem !important; box-shadow: 0 6px 16px rgba(63,125,163,.25); }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: var(--primary-dark) !important; }
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p { color: #fff !important; }
div[data-testid="stForm"] { background: #fff; border: 1px solid var(--mint); border-radius: 18px; padding: 20px 22px; }
.stTabs [role="tablist"] { gap: 6px; background: rgba(255,255,255,.7); border-radius: 14px; padding: 5px; border: 1px solid var(--mint); }
.stTabs [role="tab"] { border-radius: 10px; padding: 8px 16px !important; font-weight: 600; color: var(--navy); cursor: pointer; }
.stTabs [role="tab"]:hover { background: #E8F5F1; }
.stTabs [role="tab"][aria-selected="true"] { background: linear-gradient(120deg, var(--primary), var(--primary-dark)) !important; }
.stTabs [role="tab"][aria-selected="true"] p { color: #fff !important; }
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display: none !important; }
input:focus, textarea:focus { outline-color: var(--primary) !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--mint); border-radius: 12px; overflow: hidden; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 2px dashed var(--mint); border-radius: 16px; }
[data-testid="stExpander"] { background: #fff; border: 1px solid var(--mint) !important; border-radius: 14px !important; }
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid var(--mint); border-radius: 16px; padding: 6px 8px; }

.hero { background: #fff; border: 1px solid var(--mint); border-radius: 24px; padding: 30px 32px; height: 100%; }
.hero .hi { font-size: .95rem; font-weight: 700; color: var(--primary-dark); }
.hero h1 { font-size: 2.1rem; line-height: 1.2; margin: 6px 0 12px 0; }
.hero p { font-size: 1rem; line-height: 1.65; color: #34506A; }
.disclaimer { background: #FFF4DA; border: 1px solid #F0CF7E; border-radius: 14px; padding: 12px 16px; font-size: .9rem; color: #6B4E0E; }
.errbox { background: #FDE8E8; border: 1.5px solid #D64545; border-radius: 14px; padding: 12px 16px; margin-bottom: 8px; color: #7A1F1F; }
.footer { text-align: center; color: var(--muted); font-size: .8rem; margin-top: 40px; }
ul.clean { padding-left: 1.1rem; margin: 0; }
ul.clean li { margin-bottom: 6px; line-height: 1.6; }
.step { display: flex; gap: 12px; margin-bottom: 12px; }
.step .n { flex: 0 0 30px; height: 30px; border-radius: 50%; background: var(--primary); color: #fff; font-weight: 800;
  display: flex; align-items: center; justify-content: center; font-size: .9rem; }
.step .t { line-height: 1.6; padding-top: 3px; }
@media (max-width: 900px) { .hero h1 { font-size: 1.6rem; } .topbar { padding: 14px 16px; } }
</style>
<meta name="google" content="notranslate">
"""


# =====================================================================================
# 3. FUNGSI BANTU TAMPILAN
# =====================================================================================
def esc(s):
    return html.escape(str(s))


def fnum(x, d=4):
    """Format angka Indonesia: 1.234,5678"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fpct(x, d=2):
    return fnum(100 * x, d) + "%"


def show(html_str):
    """Tampilkan HTML. Atribut translate="no" mencegah browser menerjemahkan otomatis (penyebab teks rusak)."""
    st.markdown(f'<div translate="no" class="notranslate">{html_str}</div>', unsafe_allow_html=True)


def page_title(title, subtitle="", chip=""):
    chip_html = f'<span class="chip">{esc(chip)}</span><br>' if chip else ""
    show(f'<div class="page-title">{chip_html}<h1>{esc(title)}</h1><p>{subtitle}</p></div>')


def section(title):
    show(f'<div class="section-title">{esc(title)}</div>')


def text(t, cls="txt"):
    show(f'<p class="{cls}">{t}</p>')


def card(inner, extra=""):
    show(f'<div class="card {extra}">{inner}</div>')


def bullets(items):
    return "<ul class='clean'>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def kpi(label, value, sub="", accent=False):
    show(f'<div class="kpi {"accent" if accent else ""}"><div class="lbl">{esc(label)}</div>'
         f'<div class="val">{esc(value)}</div><div class="sub">{sub}</div></div>')


def badge(label):
    return f'<span class="badge {"fd" if label == POS_LABEL else "nfd"}">{esc(label)}</span>'


def result_box(title, label, proba, note=""):
    cls = "fd" if label == POS_LABEL else "nfd"
    show(f'<div class="result {cls}"><div class="yr">{esc(title)}</div>'
         f'<div class="cls"><span class="dot {cls}"></span>{esc(label)}</div>'
         f'<div class="prob">Probabilitas Financial Distress: <b>{fnum(proba, 4)}</b> ({fpct(proba, 1)})</div>'
         f'{f"<div class=note>{note}</div>" if note else ""}</div>')


def html_table(df, num_cols=()):
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(
            f'<td class="{"num" if c in num_cols else ""}">{r[c] if str(r[c]).startswith("<") else esc(r[c])}</td>'
            for c in df.columns) + "</tr>"
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def disclaimer(t="Hasil prediksi merupakan alat bantu screening awal dan bukan rekomendasi investasi."):
    show(f'<div class="disclaimer">{t}</div>')


def steps(items):
    return "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{s}</div></div>' for i, s in enumerate(items, 1))


# ---------- Grafik ----------
def layout(fig, height=360, title=None, **kw):
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(size=15, color=NAVY), x=0.01) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color=NAVY, size=12),
        margin=dict(l=10, r=20, t=50 if title else 20, b=10),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor=MINT), separators=",.", **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#C9DCE6", linecolor="#C9DCE6")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#C9DCE6", linecolor="#C9DCE6")
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def gauge(proba, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=42, color=NAVY)),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%", tickcolor=MUTED),
                   bar=dict(color=RED if proba >= threshold else GREEN, thickness=0.32), bgcolor="white", borderwidth=0,
                   steps=[dict(range=[0, threshold * 100], color=GREEN_SOFT), dict(range=[threshold * 100, 100], color=RED_SOFT)],
                   threshold=dict(line=dict(color=NAVY, width=3), thickness=0.8, value=threshold * 100))))
    fig = layout(fig, height=290, title="Probabilitas Financial Distress")
    fig.update_layout(margin=dict(l=45, r=55, t=60, b=15))
    return fig


# Gradasi warna batang: peringkat 1 (nilai terbesar) paling tua -> peringkat 5 paling muda
BIRU_GRADASI = ["#1F4E79", "#2E6E9E", "#4A8BB8", "#7FB0D2", "#B5D3E7"]
MERAH_GRADASI = ["#9E1F1F", "#C23B3B", "#D96666", "#E89393", "#F2BDBD"]


def warna_peringkat(nilai, gradasi):
    """Beri warna sesuai peringkat |nilai|: terbesar = warna paling tua."""
    urut = sorted(range(len(nilai)), key=lambda i: -abs(nilai[i]))
    warna = [None] * len(nilai)
    for r, i in enumerate(urut):
        warna[i] = gradasi[min(r, len(gradasi) - 1)]
    return warna


def shap_bar(shap_vals, title="Variable Importance (SHAP)", height=320, short=False):
    s = pd.Series(shap_vals).reindex(FEATURES)
    s = s.reindex(s.abs().sort_values(ascending=True).index)
    labels = list(s.index) if short else [FEATURE_NAMES[f] for f in s.index]
    fig = go.Figure(go.Bar(
        x=s.values, y=labels, orientation="h", marker=dict(color=[m if v > 0 else b for v, m, b in zip(s.values, warna_peringkat(list(s.values), MERAH_GRADASI),
                                                                 warna_peringkat(list(s.values), BIRU_GRADASI))], cornerradius=4),
        text=[fnum(v, 3) for v in s.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Nilai SHAP: %{x:.4f}<extra></extra>"))
    fig.add_vline(x=0, line_color=NAVY, line_width=1)
    pad = max(abs(s.values).max(), 1e-6) * 0.35
    fig.update_xaxes(title="Nilai SHAP", range=[min(s.min(), 0) - pad, max(s.max(), 0) + pad])
    return layout(fig, height=height, title=title, showlegend=False)


def importance_bar(variabel, nilai, title):
    d = pd.DataFrame({"v": variabel, "n": nilai}).sort_values("n")
    fig = go.Figure(go.Bar(
        x=d["n"], y=[FEATURE_NAMES[v] for v in d["v"]], orientation="h", marker=dict(color=warna_peringkat(list(d["n"]), BIRU_GRADASI), cornerradius=4),
        text=[fnum(v, 4) for v in d["n"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Rata-rata |SHAP|: %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="Rata-rata nilai absolut SHAP", range=[0, d["n"].max() * 1.22])
    return layout(fig, height=320, title=title, showlegend=False)


def status_donut(n_fd, n_nfd):
    fig = go.Figure(go.Pie(labels=[POS_LABEL, NEG_LABEL], values=[n_fd, n_nfd], hole=0.62, sort=False,
                           marker=dict(colors=[RED, GREEN], line=dict(color="white", width=2)),
                           textinfo="value+percent", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{n_fd + n_nfd}</b><br>tahun data", showarrow=False, font=dict(size=14, color=NAVY))
    return layout(fig, height=320, title="Ringkasan Klasifikasi", legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))


# =====================================================================================
# 4. DATA (SATU FILE EXCEL) & MODEL
# =====================================================================================
@st.cache_data(show_spinner="Membaca file Excel...")
def load_excel():
    """Membaca SELURUH sheet pada file Excel penelitian."""
    return pd.read_excel(EXCEL_PATH, sheet_name=None, engine="openpyxl")


def data_penelitian():
    """Rasio prediktor + label Zmijewski + label K-Medoids per Kode dan Tahun (324 observasi)."""
    x = load_excel()
    km_sheet = "K-MEDOIDS" if "K-MEDOIDS" in x else "K-MEDOIDS ZMIJEWSKI"
    p = x["PREDIKSI + STANDARISASI"].dropna(subset=["Kode"])
    p = p[["Kode", "Nama Perusahaan", "Tahun", *RAW_COLS]].rename(columns=RAW_COLS)
    z = x["ZMIJEWSKI"].dropna(subset=["Kode Saham"]).rename(columns={"Kode Saham": "Kode"})[["Kode", "Tahun", "X-Score", "Klasifikasi Zmijewski"]]
    k = x[km_sheet].dropna(subset=["Kode Saham"]).rename(columns={"Kode Saham": "Kode"})[["Kode", "Tahun", "Cluster", "Label K-Medoids"]]
    df = p.merge(z, on=["Kode", "Tahun"], how="left", validate="one_to_one").merge(k, on=["Kode", "Tahun"], how="left", validate="one_to_one")
    df["Tahun"] = df["Tahun"].astype(int)
    df[FEATURES] = df[FEATURES].astype(float)
    return df   # urutan baris sama dengan sheet (dipakai saat training, sama seperti notebook)


def parameter_model():
    pm = load_excel()["PARAMETER MODEL"].set_index("Parameter")["Nilai"]
    hp = {k: int(float(pm[k])) if k in INT_PARAMS else float(pm[k]) for k in HP_NAMES}
    return pm, hp


@st.cache_resource(show_spinner="Menyiapkan model GBDT...")
def load_model():
    """Bangun ulang model terbaik sama seperti pipeline notebook (data training 2023-2024):
    StandardScaler -> SMOTE (bila dipakai) -> GradientBoostingClassifier."""
    import shap  # diimpor di sini agar halaman tampil lebih cepat
    pm, hp = parameter_model()
    seed = int(float(pm["random_state"]))
    df = data_penelitian()
    train = df[df["Tahun"].isin(TRAIN_YEARS)].reset_index(drop=True)
    y = (train[kolom_label()] == POS_LABEL).astype(int)
    scaler = StandardScaler().fit(train[FEATURES])
    Xs = scaler.transform(train[FEATURES])
    if pakai_smote():
        n_min = int(np.bincount(y).min())   # k_neighbors adaptif, sama seperti AdaptiveSMOTE di notebook
        Xs, y = SMOTE(random_state=seed, k_neighbors=max(1, min(5, n_min - 1))).fit_resample(Xs, y)
    clf = GradientBoostingClassifier(random_state=seed, **hp).fit(Xs, y)
    return {"scaler": scaler, "clf": clf, "explainer": shap.TreeExplainer(clf), "threshold": float(pm["THRESHOLD"]), "hp": hp}


def label_model():
    """Nama pelabelan model terbaik, misalnya "Zmijewski" atau "K-Medoids"."""
    return str(parameter_model()[0]["LABEL_TARGET"]).replace("Label ", "").strip()


def kolom_label():
    return "Klasifikasi Zmijewski" if label_model() == "Zmijewski" else "Label K-Medoids"


def pakai_smote():
    return str(parameter_model()[0].get("USE_SMOTE", False)).strip().lower() in ("1", "1.0", "true")


def threshold():
    return float(parameter_model()[0]["THRESHOLD"])


def predict(X):
    """Probabilitas Financial Distress, klasifikasi, dan nilai SHAP per baris."""
    m = load_model()
    X = X[FEATURES].astype(float)
    Xz = m["scaler"].transform(X)
    proba = m["clf"].predict_proba(Xz)[:, list(m["clf"].classes_).index(1)]
    sv = np.asarray(m["explainer"].shap_values(Xz))
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    out = pd.DataFrame({"Probabilitas Financial Distress": proba,
                        "Klasifikasi": np.where(proba >= m["threshold"], POS_LABEL, NEG_LABEL)}, index=X.index)
    for j, f in enumerate(FEATURES):
        out[f"SHAP_{f}"] = sv[:, j]
    return out


@st.cache_data(show_spinner="Menghitung prediksi seluruh perusahaan...")
def prediksi_semua():
    df = data_penelitian()
    return pd.concat([df, predict(df)], axis=1)


# =====================================================================================
# 5. HALAMAN: HOME
# =====================================================================================
def page_home():
    page_title("Dashboard Prediksi Financial Distress")

    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        show('<div class="hero"><div class="hi">Halo, selamat datang di Dashboard Deteksi Dini Financial Distress!</div>'
             '<h1>Mau tahu apakah sebuah perusahaan berisiko mengalami kesulitan keuangan?</h1>'
             '<p>Dashboard ini dibuat untuk membantu menilai kondisi keuangan perusahaan sektor Consumer Non-Cyclicals yang '
             'terdaftar di Bursa Efek Indonesia. Dengan model machine learning berbasis Gradient Boosting Decision Trees (GBDT), '
             'dashboard ini memprediksi kemungkinan perusahaan mengalami financial distress. Hasilnya dapat dipakai analis, '
             'investor, kreditor, dan manajemen untuk mengenali risiko lebih awal.</p></div>')
    with c2:
        if HERO_IMG.exists():
            b64 = base64.b64encode(HERO_IMG.read_bytes()).decode()
            st.markdown(f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;max-height:360px;object-fit:cover;'
                        f'border-radius:24px;border:1px solid {MINT};" alt="Sektor Consumer Non-Cyclicals">',
                        unsafe_allow_html=True)

    section("Tujuan Sistem")
    cols = st.columns(3)
    goals = ["Mengklasifikasikan perusahaan ke dalam kategori <b>Non-Financial Distress</b> atau <b>Financial Distress</b>.",
             "Menyediakan alat bantu cepat untuk <b>screening awal</b> kondisi keuangan perusahaan sektor Consumer Non-Cyclicals.",
             "Mendukung pengambilan keputusan bagi <b>investor, kreditor, dan manajemen</b>."]
    for i, (col, g) in enumerate(zip(cols, goals), 1):
        with col:
            card(f'<div class="step"><div class="n">{i}</div><div class="t">{g}</div></div>')

    section("Ringkasan Model")
    rm = pd.DataFrame([
        ["Algoritma", "Gradient Boosting Decision Trees (GBDT)"],
        ["Tuning hyperparameter", "Optuna (Tree-structured Parzen Estimator / TPE, 50 trial)"],
        ["Pelabelan financial distress", "Model Zmijewski (X-Score)"],
        ["Penanganan ketidakseimbangan kelas", "SMOTE (Synthetic Minority Over-sampling Technique) pada data training"],
        ["Validasi", "Stratified 5-Fold Cross Validation"],
        ["Variabel input", "Price to Book Value (PBV), Cash Flow from Operations (CFO), Debt to Equity Ratio (DER), "
                           "Return on Equity (ROE), Total Asset Turnover (TATO)"],
        ["Sektor", "Consumer Non-Cyclicals (Bursa Efek Indonesia)"],
    ], columns=["Komponen", "Keterangan"])
    show(html_table(rm))

    section("Keterbatasan")
    disclaimer("Hasil prediksi bersifat alat bantu screening awal dan tidak menggantikan analisis keuangan menyeluruh. Model "
               "dilatih pada data historis perusahaan Consumer Non-Cyclicals di BEI sehingga belum tentu berlaku untuk sektor lain.")

    section("Hasil Penelitian")
    text("Ringkasan hasil perhitungan dari file Excel penelitian dan notebook pemodelan.", "small")
    tabs = st.tabs(["Perbandingan Model", "Hasil Clustering K-Medoids", "Interpretasi SHAP", "Detail Model", "Data Excel"])
    with tabs[0]:
        home_perbandingan()
    with tabs[1]:
        home_clustering()
    with tabs[2]:
        home_shap()
    with tabs[3]:
        home_detail_model()
    with tabs[4]:
        home_data_excel()


NAMA_MODEL = {1: ("Gradient Boosting Decision Trees", "Zmijewski"), 2: ("Extreme Gradient Boosting", "Zmijewski"),
              3: ("Gradient Boosting Decision Trees", "K-Medoids"), 4: ("Extreme Gradient Boosting", "K-Medoids")}
NAMA_SINGKAT = {1: "GBDT – Zmijewski", 2: "XGBoost – Zmijewski", 3: "GBDT – K-Medoids", 4: "XGBoost – K-Medoids"}
METRIK_BAB4 = {"Accuracy": "Akurasi", "Precision": "Presisi", "Recall": "Sensitivitas", "F1-Score": "F1-Score", "ROC-AUC": "AUC"}


def home_perbandingan():
    x = load_excel()
    ev = x["HASIL MODEL"].sort_values("Peringkat")
    best_id = int(float(parameter_model()[0]["BEST_ID"]))
    best = ev[ev["ID"] == best_id].iloc[0]
    k = st.columns(4)
    with k[0]:
        kpi("Akurasi", fpct(best["Accuracy"]), "model terbaik · testing 2025", accent=True)
    with k[1]:
        kpi("F1-Score", fpct(best["F1-Score"]), "testing 2025")
    with k[2]:
        kpi("Sensitivitas (Recall)", fpct(best["Recall"]), "kelas Financial Distress")
    with k[3]:
        kpi("AUC (ROC)", fpct(best["ROC-AUC"]), "testing 2025")
    st.write("")
    text("Hasil evaluasi keempat model pada data testing tahun 2025. Pemilihan model terbaik dilakukan berdasarkan "
         "<b>jumlah metrik dengan nilai tertinggi</b> dari lima metrik evaluasi, yaitu akurasi, presisi, sensitivitas, "
         "F1-Score, dan AUC. Model yang paling banyak memperoleh nilai tertinggi dipilih sebagai model terbaik.")
    tbl = pd.DataFrame({"Model": [NAMA_MODEL[int(i)][0] for i in ev["ID"]],
                        "Pelabelan": [NAMA_MODEL[int(i)][1] for i in ev["ID"]]})
    for m, lab in METRIK_BAB4.items():
        tbl[lab] = [fpct(v) for v in ev[m]]
    if "Jumlah Metrik Tertinggi" in ev:
        tbl["Jumlah Nilai Tertinggi"] = [str(int(v)) for v in ev["Jumlah Metrik Tertinggi"]]
    tbl["Model"] = [f'<span class="badge info">{s} (terbaik)</span>' if int(i) == best_id else s
                    for s, i in zip(tbl["Model"], ev["ID"])]
    show(html_table(tbl, num_cols=tuple(METRIK_BAB4.values()) + ("Jumlah Nilai Tertinggi",)))

    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        colors = {1: "#B5D3E7", 2: "#7FB0D2", 3: "#2E6E9E", 4: "#1F4E79"}
        fig = go.Figure()
        for _, r in ev.sort_values("ID").iterrows():
            fig.add_bar(name=NAMA_SINGKAT[int(r["ID"])], x=list(METRIK_BAB4.values()),
                        y=[100 * r[m] for m in METRIK_BAB4], marker=dict(color=colors[int(r["ID"])], cornerradius=4),
                        hovertemplate="%{x}: %{y:.2f}%<extra>%{fullData.name}</extra>")
        fig.update_yaxes(range=[60, 102], title="Nilai metrik (%)", ticksuffix="%")
        chart(layout(fig, height=380, title="Metrik Testing 2025 per Model", barmode="group",
                     legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center")))
    with c2:
        z = [[int(best.TP), int(best.FN)], [int(best.FP), int(best.TN)]]
        fig = go.Figure(go.Heatmap(z=z, x=["Prediksi FD", "Prediksi NFD"], y=["Aktual FD", "Aktual NFD"],
                                   colorscale=[[0, "#EEF5F9"], [1, PRIMARY]], showscale=False, xgap=3, ygap=3,
                                   text=[[f"TP<br><b>{z[0][0]}</b>", f"FN<br><b>{z[0][1]}</b>"],
                                         [f"FP<br><b>{z[1][0]}</b>", f"TN<br><b>{z[1][1]}</b>"]],
                                   texttemplate="%{text}", textfont=dict(size=16), hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        chart(layout(fig, height=380, title=f"Confusion Matrix GBDT Pelabelan {label_model()}"))
    text("FD = Financial Distress, NFD = Non-Financial Distress. Model dengan pelabelan Zmijewski dan K-Medoids memprediksi "
         "label target yang berbeda.", "small")


def home_clustering():
    df = data_penelitian()
    km, zm = df["Label K-Medoids"].value_counts(), df["Klasifikasi Zmijewski"].value_counts()
    agree = int((df["Label K-Medoids"] == df["Klasifikasi Zmijewski"]).sum())
    k = st.columns(4)
    with k[0]:
        kpi("Financial Distress (K-Medoids)", str(km.get(POS_LABEL, 0)), f"observasi · {fpct(km.get(POS_LABEL, 0) / len(df), 1)}")
    with k[1]:
        kpi("Non-Financial Distress (K-Medoids)", str(km.get(NEG_LABEL, 0)), f"observasi · {fpct(km.get(NEG_LABEL, 0) / len(df), 1)}")
    with k[2]:
        kpi("Financial Distress (Zmijewski)", str(zm.get(POS_LABEL, 0)), f"observasi · {fpct(zm.get(POS_LABEL, 0) / len(df), 1)}")
    with k[3]:
        kpi("Kesesuaian label", fpct(agree / len(df)), f"{agree} dari {len(df)} observasi")
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        g = df.groupby(["Tahun", "Label K-Medoids"]).size().unstack(fill_value=0)
        fig = go.Figure()
        for lab, col in [(POS_LABEL, RED), (NEG_LABEL, GREEN)]:
            fig.add_bar(name=lab, x=[str(y) for y in g.index], y=g[lab], marker=dict(color=col, cornerradius=4),
                        text=g[lab], textposition="outside", hovertemplate="%{x}: %{y}<extra>" + lab + "</extra>")
        fig.update_yaxes(title="Jumlah perusahaan", range=[0, g.values.max() * 1.2])
        chart(layout(fig, height=340, title="Status Keuangan per Tahun Berdasarkan Metode K-Medoids", barmode="group",
                     legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center")))
    with c2:
        ct = pd.crosstab(df["Klasifikasi Zmijewski"], df["Label K-Medoids"]).reindex(
            index=[POS_LABEL, NEG_LABEL], columns=[POS_LABEL, NEG_LABEL], fill_value=0)
        fig = go.Figure(go.Heatmap(z=ct.values, x=["K-Medoids: FD", "K-Medoids: NFD"], y=["Zmijewski: FD", "Zmijewski: NFD"],
                                   colorscale=[[0, "#EEF5F9"], [1, PRIMARY]], showscale=False, text=ct.values,
                                   texttemplate="<b>%{text}</b>", textfont=dict(size=18), xgap=3, ygap=3,
                                   hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        chart(layout(fig, height=340, title="Perbandingan Zmijewski dan K-Medoids"))
    text("Sumber: sheet ZMIJEWSKI, K-MEDOIDS ZMIJEWSKI, dan PERBANDINGAN. Persentase kesesuaian menunjukkan kesamaan "
         "klasifikasi kedua metode, bukan akurasi prediksi.", "small")


def home_shap():
    sd = load_excel()["SHAP GLOBAL"].sort_values("Peringkat Kontribusi").reset_index(drop=True)
    chart(importance_bar(sd["Variabel"], sd["Mean Absolute SHAP Value"], f"Rata-Rata SHAP Value Pelabelan {label_model()}"))
    v = [(r["Variabel"], fnum(r["Mean Absolute SHAP Value"], 4)) for _, r in sd.iterrows()]
    text(f"Rata-rata nilai absolut SHAP pada data testing 2025. Semakin panjang batang, semakin besar kontribusi variabel "
         f"terhadap prediksi model GBDT. Variabel dengan kontribusi terbesar adalah <b>{FEATURE_NAMES[v[0][0]]}</b> ({v[0][1]}), "
         f"diikuti <b>{FEATURE_NAMES[v[1][0]]}</b> ({v[1][1]}).", "small")


def home_detail_model():
    pm, hp = parameter_model()
    x = load_excel()
    best_id = int(float(pm["BEST_ID"]))
    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        t = pd.DataFrame([[k, fnum(v, 4) if isinstance(v, float) else v] for k, v in hp.items()],
                         columns=["Hyperparameter terbaik (Optuna)", "Nilai"])
        show(html_table(t, num_cols=("Nilai",)))
    with c2:
        lc = x["LEARNING CURVE"]
        lc = lc[lc["ID"] == best_id]
        fig = go.Figure()
        fig.add_scatter(x=lc["Iterasi"], y=lc["Train Logloss"], name="Train logloss", line=dict(color=PRIMARY, width=2))
        fig.add_scatter(x=lc["Iterasi"], y=lc["Validation Logloss"], name="Validation logloss (testing 2025)",
                        line=dict(color=YELLOW, width=2))
        fig.update_xaxes(title="Jumlah pohon")
        fig.update_yaxes(title="Logloss")
        fig = layout(fig, height=370, title=f"Learning Curve Model GBDT Pelabelan {label_model()}", hovermode="x unified",
                     legend=dict(orientation="h", y=-0.32, x=0.5, xanchor="center"))
        fig.update_layout(margin=dict(b=40))
        chart(fig)
    section(f"Evaluasi Kinerja Model GBDT Pelabelan {label_model()}")
    e = x["EVALUASI TRAIN TEST"]
    e = e[e["ID"] == best_id]
    t = pd.DataFrame({"Indikator": e["Indikator"].values, "Testing": [fpct(v) for v in e["Testing"]],
                      "Training": [fpct(v) for v in e["Training"]]})
    c1, _ = st.columns([1, 1.5])
    with c1:
        show(html_table(t, num_cols=("Testing", "Training")))


def home_data_excel():
    d = load_excel()["DATA ASLI"].copy()
    d = d.loc[:, ~d.columns.astype(str).str.startswith("Unnamed")].dropna(how="all")
    for c in d.columns[d.dtypes == object]:
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else str(v))
    text("Data asli laporan keuangan perusahaan sektor Consumer Non-Cyclicals tahun 2023–2025 (sheet <b>DATA ASLI</b>).")
    st.dataframe(d, hide_index=True, width="stretch", height=420)
    text(f"{len(d)} baris · {d.shape[1]} kolom", "small")


# =====================================================================================
# 6. HALAMAN: PREDIKSI FINANCIAL DISTRESS
# =====================================================================================
def page_prediksi():
    page_title("Prediksi Financial Distress",
               "Masukkan kelima variabel keuangan perusahaan sektor Consumer Non-Cyclicals, lalu tekan tombol Prediksi.")
    df = data_penelitian()
    contoh = df[(df["Kode"] == "AALI") & (df["Tahun"] == 2025)].iloc[0]
    thr = threshold()

    section("Kolom Input")
    show(html_table(pd.DataFrame({"Kolom": [FEATURE_NAMES[f] for f in FEATURES],
                                  "Jenis Rasio": [FEATURE_GROUP[f] for f in FEATURES],
                                  "Keterangan": [FEATURE_DESC[f] for f in FEATURES]})))
    text("Nilai diisi dalam bentuk desimal apa adanya. Dashboard menstandarkannya otomatis memakai rata-rata dan simpangan "
         "baku data latih.", "small")

    step = {"PBV": 0.01, "CFO": 0.001, "DER": 0.01, "ROE": 0.001, "TATO": 0.01}
    with st.form("form_prediksi"):
        text("<b>Isi nilai variabel</b> (nilai awal: contoh data AALI tahun 2025)")
        cols = st.columns(5)
        vals = {}
        for col, f in zip(cols, FEATURES):
            with col:
                vals[f] = st.number_input(f, value=float(round(contoh[f], 4)), step=step[f], format="%.4f",
                                          help=f"{FEATURE_NAMES[f]}: {FEATURE_DESC[f]}")
        kirim = st.form_submit_button("Prediksi", width="stretch")
    if kirim:
        st.session_state["input_prediksi"] = vals
    if "input_prediksi" not in st.session_state:
        st.info("Isi kelima variabel di atas, lalu klik tombol Prediksi.")
        return

    vals = st.session_state["input_prediksi"]
    out = predict(pd.DataFrame([vals])).iloc[0]
    proba, label = float(out["Probabilitas Financial Distress"]), out["Klasifikasi"]
    sv = {f: float(out[f"SHAP_{f}"]) for f in FEATURES}
    is_fd = label == POS_LABEL

    section("Hasil Prediksi")
    c1, c2, c3 = st.columns([1, 1, 1.25], gap="medium")
    with c1:
        chart(gauge(proba, thr))
    with c2:
        result_box("Klasifikasi", label, proba)
        st.write("")
        card(bullets([
            "<b>Probabilitas Financial Distress</b>: nilai antara 0 dan 1 yang dihasilkan model GBDT. Semakin mendekati 1, "
            "semakin tinggi kemungkinan perusahaan mengalami financial distress.",
            f"<b>Klasifikasi</b>: Financial Distress bila probabilitas ≥ {fnum(thr, 2)}; selain itu Non-Financial Distress."]),
            "card-soft")
    with c3:
        chart(shap_bar(sv, title="Variable Importance (SHAP)", height=330))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Rekomendasi untuk Perusahaan")
        if is_fd:
            card("<b>Jika hasil: Financial Distress.</b> Beberapa langkah yang dapat dipertimbangkan:<br><br>" + bullets([
                "Menyusun kembali struktur utang (DER) untuk mengurangi beban kewajiban.",
                "Meninjau efisiensi operasional guna meningkatkan ROE dan perputaran aset (TATO).",
                "Memperkuat arus kas operasi (CFO), misalnya dengan mempercepat penagihan piutang."]))
        else:
            card("<b>Jika hasil: Non-Financial Distress.</b> Kondisi keuangan relatif sehat. Beberapa langkah yang dapat "
                 "dipertimbangkan:<br><br>" + bullets([
                     "Menjaga struktur utang (DER) dan arus kas operasi (CFO) agar tetap stabil.",
                     "Memantau variabel dengan pengaruh terbesar secara berkala agar risiko dapat terdeteksi dini."]))
    with c2:
        section("Catatan untuk Investor")
        first = ("<b>Jika Financial Distress:</b> pertimbangkan tingkat risiko yang lebih tinggi sebelum menambah eksposur pada "
                 "emiten ini; lakukan analisis lanjutan terhadap rencana restrukturisasi, dukungan pemegang saham mayoritas, "
                 "dan prospek industri.") if is_fd else (
                 "<b>Jika Non-Financial Distress:</b> tetap lakukan analisis fundamental dan pantau laporan keuangan periode "
                 "berikutnya.")
        card(bullets([first, "Diversifikasikan portofolio untuk menghindari konsentrasi pada perusahaan dengan profil risiko serupa."]))
    st.write("")
    disclaimer()


# =====================================================================================
# 7. HALAMAN: ANALISIS INVESTOR
# =====================================================================================
RINGKASAN = {
    "sehat": ("nfd", "Sehat tiga tahun.", "Perusahaan ini tidak terdeteksi mengalami financial distress selama tiga tahun "
              "berturut-turut. Kondisinya relatif stabil, tapi tetap pantau laporan keuangan periode berikutnya."),
    "membaik": ("warn", "Membaik.", "Perusahaan sempat terdeteksi distress, namun pada tahun terakhir sudah tidak lagi. Cek apakah "
                "perbaikannya datang dari arus kas operasi (CFO) yang menguat atau hanya dari penurunan utang sesaat."),
    "memburuk": ("orange", "Memburuk.", "Perusahaan sempat tidak distress, tetapi pada tahun terakhir masuk kategori distress. "
                 "Pertimbangkan risiko yang lebih tinggi sebelum menambah posisi, dan lihat variabel mana yang paling berubah."),
    "distress": ("fd", "Distress tiga tahun.", "Perusahaan terdeteksi distress sepanjang periode. Perlu analisis lanjutan atas "
                 "rencana restrukturisasi, dukungan pemegang saham, dan prospek industrinya."),
}


def pola(labels):
    fd = [l == POS_LABEL for l in labels]
    if not any(fd):
        return "sehat"
    if all(fd):
        return "distress"
    return "membaik" if not fd[-1] else "memburuk"


def page_investor():
    page_title("Analisis Investor", "")
    section("Pilih Perusahaan untuk Analisis Tiga Tahun")
    text("Tab ini untuk kamu yang ingin menilai satu perusahaan secara menyeluruh, seperti yang dilakukan investor sebelum "
         "membeli saham. Pilih satu kode saham, lalu dashboard langsung menampilkan kondisi perusahaan itu selama tiga tahun, "
         "yaitu 2023, 2024, dan 2025.")

    data = prediksi_semua()
    nama = data.drop_duplicates("Kode").set_index("Kode")["Nama Perusahaan"].sort_index()
    c1, _ = st.columns([1, 2])
    with c1:
        kode = st.selectbox("Pilih Kode Saham", nama.index.tolist(), index=0)
        show(f'<div class="card card-blue" style="padding:12px 16px;margin-top:4px">'
             f'<div class="small">Nama perusahaan</div><div style="font-size:1.15rem;font-weight:800">{esc(nama[kode])}</div></div>')

    d = data[data["Kode"] == kode].set_index("Tahun").sort_index()

    section("Tabel Variabel")
    tbl = pd.DataFrame({"Variabel": FEATURES})
    for y in YEARS:
        tbl[str(y)] = [fnum(d.loc[y, f], 4) for f in FEATURES]
    tbl = pd.concat([tbl, pd.DataFrame([
        {"Variabel": "<b>Hasil Prediksi</b>", **{str(y): badge(d.loc[y, "Klasifikasi"]) for y in YEARS}},
        {"Variabel": f"Label data ({label_model()})", **{str(y): badge(d.loc[y, kolom_label()]) for y in YEARS}}])], ignore_index=True)
    show(html_table(tbl, num_cols=tuple(str(y) for y in YEARS)))
    text("Nilai variabel diambil dari data penelitian. Baris Hasil Prediksi diisi otomatis oleh model saat dashboard dijalankan.", "small")

    section("Hasil Prediksi")
    cols = st.columns(3)
    for col, y in zip(cols, YEARS):
        with col:
            result_box(f"Tahun {y}", d.loc[y, "Klasifikasi"], d.loc[y, "Probabilitas Financial Distress"])

    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        section("Grafik Tren")
        thr = threshold()
        p = d["Probabilitas Financial Distress"]
        fig = go.Figure()
        fig.add_hrect(y0=thr, y1=1.05, fillcolor=RED_SOFT, line_width=0, layer="below")
        fig.add_hrect(y0=-0.05, y1=thr, fillcolor=GREEN_SOFT, line_width=0, layer="below")
        fig.add_hline(y=thr, line_dash="dash", line_color=NAVY, line_width=1,
                      annotation_text=f"Batas klasifikasi {fnum(thr, 2)}", annotation_position="top left")
        fig.add_scatter(x=[str(y) for y in p.index], y=p.values, mode="lines+markers+text",
                        line=dict(color=PRIMARY, width=3), marker=dict(size=12, color=PRIMARY, line=dict(color="white", width=2)),
                        text=[fnum(v, 4) for v in p.values], textposition="top center",
                        hovertemplate="Tahun %{x}<br>Probabilitas: %{y:.4f}<extra></extra>")
        fig.update_yaxes(range=[-0.05, 1.05], title="Probabilitas Financial Distress")
        fig.update_xaxes(title="Tahun", type="category")
        chart(layout(fig, height=360, title="Probabilitas Financial Distress 2023–2025", showlegend=False))
    with c2:
        section("Ringkasan untuk Investor")
        cls, judul, isi = RINGKASAN[pola([d.loc[y, "Klasifikasi"] for y in YEARS])]
        card(f'<h4 style="display:flex;align-items:center;gap:8px;margin-bottom:8px"><span class="dot {cls}"></span>{judul}</h4>'
             f'<p class="txt" style="margin:0">{isi}</p>')
        st.write("")
        card("<b>Perlu Diketahui</b><br><br>" + bullets([
            "Tahun 2023 dan 2024 adalah data latih model, sehingga hasil prediksi pada dua tahun itu cenderung lebih yakin "
            "dibanding 2025.",
            "Hasil ini alat bantu screening, bukan rekomendasi untuk membeli atau menjual saham."]), "card-soft")

    section("Variabel Berpengaruh")
    text("Grafik SHAP per tahun, menunjukkan variabel yang paling mendorong hasil prediksi. Batang merah mendorong naiknya "
         "probabilitas financial distress, batang biru menurunkannya.", "small")
    cols = st.columns(3)
    for col, y in zip(cols, YEARS):
        with col:
            chart(shap_bar({f: float(d.loc[y, f"SHAP_{f}"]) for f in FEATURES}, title=f"Tahun {y}", height=300, short=True))


# =====================================================================================
# 8. HALAMAN: INPUT EXCEL
# =====================================================================================
KOLOM_WAJIB = ["Kode Saham", "Tahun", *FEATURES]
MAKS_TAHUN = 3
# Contoh fiktif: satu perusahaan, tiga tahun (tahun boleh diisi bebas sesuai periode laporan keuangan)
CONTOH_INPUT = [["ABCD", 2026, 1.59, 0.06, 0.80, 0.07, 0.97],
                ["ABCD", 2027, 1.42, 0.05, 0.85, 0.06, 0.95],
                ["ABCD", 2028, 1.35, 0.04, 0.92, 0.05, 0.91]]
_SIDE = Side(style="thin", color="9BCEC1")


def gaya_sheet(ws, n_cols):
    for j in range(1, n_cols + 1):
        c = ws.cell(1, j)
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="67A2C5")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        w = max(len(str(ws.cell(r, j).value or "")) for r in range(1, ws.max_row + 1)) + 3
        ws.column_dimensions[get_column_letter(j)].width = min(max(w, 11), 40)
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=n_cols):
        for c in row:
            c.border = Border(left=_SIDE, right=_SIDE, top=_SIDE, bottom=_SIDE)
    ws.freeze_panes = "A2"


@st.cache_data
def template_excel():
    wb = Workbook()
    ws = wb.active
    ws.title = "DATA"
    ws.append(KOLOM_WAJIB)
    for row in CONTOH_INPUT:
        ws.append(row)
    gaya_sheet(ws, len(KOLOM_WAJIB))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def validasi(raw):
    """Mengembalikan (data bersih, daftar pesan kesalahan)."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    hilang = [c for c in KOLOM_WAJIB if c not in df.columns]
    if hilang:
        return None, [f"Kolom wajib tidak ditemukan: periksa kembali penulisan nama kolom. (Tidak ditemukan: {', '.join(hilang)})"]
    if df.empty:
        return None, ["File tidak berisi baris data."]
    df = df[KOLOM_WAJIB].copy()
    baris = df.index + 2
    err = []
    df["Kode Saham"] = df["Kode Saham"].astype(str).str.strip().str.upper()
    kosong_kode = df["Kode Saham"].isin(["", "NAN", "NONE"])
    if kosong_kode.any():
        err.append(f"Kolom Kode Saham kosong pada baris Excel {list(baris[kosong_kode])[:10]}.")
    salah = []
    for f in FEATURES:
        num = pd.to_numeric(df[f].astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")
        num = num.where(np.isfinite(num))
        salah += [f"{f} baris {b}" for b in baris[num.isna()]]
        df[f] = num
    if salah:
        err.append("Terdapat nilai kosong atau bukan angka pada kolom variabel: perbaiki data lalu unggah ulang. ("
                   + ", ".join(salah[:12]) + ("…" if len(salah) > 12 else "") + ")")
    kode = sorted(set(df.loc[~kosong_kode, "Kode Saham"]))
    if len(kode) > 1:
        err.append(f"File hanya boleh berisi satu perusahaan (satu Kode Saham). Ditemukan: {', '.join(kode[:10])}.")
    if len(df) > MAKS_TAHUN:
        err.append(f"Setiap perusahaan maksimal tiga tahun data. File berisi {len(df)} baris.")
    th = pd.to_numeric(df["Tahun"], errors="coerce")
    salah_th = list(baris[th.isna() | (th % 1 != 0) | (th < 1900) | (th > 2100)])
    if salah_th:
        err.append(f"Kolom Tahun harus berisi angka tahun yang valid, contoh 2026. (Baris Excel: {salah_th[:10]})")
    else:
        df["Tahun"] = th.astype(int)
        dup = sorted(set(df.loc[df.duplicated("Tahun", keep=False), "Tahun"]))
        if dup:
            err.append(f"Terdapat tahun yang sama lebih dari sekali: {', '.join(map(str, dup))}.")
    return (None if err else df.reset_index(drop=True)), err


def excel_hasil(res):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="HASIL PREDIKSI", index=False)
        ws = w.sheets["HASIL PREDIKSI"]
        gaya_sheet(ws, res.shape[1])
        for r in range(2, ws.max_row + 1):
            for j, col in enumerate(res.columns, 1):
                if col in FEATURES or col.startswith("Probabilitas"):
                    ws.cell(r, j).number_format = "0.0000"
                if col == "Klasifikasi":
                    ws.cell(r, j).fill = PatternFill("solid", fgColor="FDE8E8" if ws.cell(r, j).value == POS_LABEL else "E3F5EC")
    return buf.getvalue()


def page_input_excel():
    page_title("Input Excel", "Gunakan tab ini untuk memprediksi satu perusahaan dengan mengunggah file Excel berisi "
                              "variabel keuangan maksimal tiga tahun.")
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        section("Format File Excel")
        show(bullets(["Format file: <b>.xlsx</b>; data berada pada sheet pertama dengan baris pertama sebagai nama kolom.",
                      "Nama kolom harus sama persis dengan tabel berikut. Setiap baris mewakili satu tahun data perusahaan.",
                      "<b>Hanya satu perusahaan dan maksimal tiga tahun.</b> Tahun dapat diisi sesuai periode laporan keuangan "
                      "yang ingin diprediksi."]))
        st.write("")
        contoh = pd.DataFrame([[r[0], r[1], *[fnum(v, 2) for v in r[2:]]] for r in CONTOH_INPUT], columns=KOLOM_WAJIB)
        show(html_table(contoh, num_cols=tuple(FEATURES)))
        text("Baris di atas hanya contoh format (kode saham fiktif). Nilai variabel diisi dalam bentuk desimal.", "small")
    with c2:
        section("Langkah Penggunaan")
        show(steps(["Siapkan file Excel berisi satu perusahaan (maksimal tiga tahun) sesuai format di atas. Nilai variabel "
                    "harus berupa angka dan tidak boleh kosong.",
                    "Klik <b>Unggah File</b> lalu pilih file Excel Anda.",
                    "Periksa <b>Pratinjau Data</b> untuk memastikan data terbaca dengan benar.",
                    "Klik tombol <b>Prediksi</b> untuk menjalankan model pada seluruh baris data.",
                    "Klik <b>Unduh Hasil</b> untuk menyimpan hasil prediksi dalam bentuk file Excel."]))
        st.download_button("Unduh Template Excel", template_excel(), file_name="template_input_financial_distress.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")

    section("Unggah File")
    up = st.file_uploader("Unggah File", type=None)
    if up is None:
        st.session_state.pop("hasil_excel", None)
        return
    if not up.name.lower().endswith(".xlsx"):
        show('<div class="errbox">Format file tidak didukung: gunakan file berekstensi .xlsx.</div>')
        return
    try:
        raw = pd.read_excel(up, sheet_name=0, engine="openpyxl")
    except Exception:
        show('<div class="errbox">Format file tidak didukung: gunakan file berekstensi .xlsx. (File tidak dapat dibaca.)</div>')
        return

    section("Pratinjau Data")
    st.dataframe(raw.head(100), hide_index=True, width="stretch")
    text(f"{len(raw.dropna(how='all'))} baris terbaca dari file {esc(up.name)}.", "small")

    bersih, err = validasi(raw)
    if err:
        for e in err:
            show(f'<div class="errbox">{esc(e)}</div>')
        return

    kunci = (up.name, up.size)
    if st.button("Prediksi"):
        st.session_state["hasil_excel"] = (kunci, pd.concat([bersih, predict(bersih)], axis=1))
    simpan = st.session_state.get("hasil_excel")
    if not simpan or simpan[0] != kunci:
        return
    res = simpan[1]

    section("Tabel Hasil Prediksi")
    tampil = res[["Kode Saham", "Tahun", "Probabilitas Financial Distress", "Klasifikasi"]].sort_values(["Kode Saham", "Tahun"])
    warna = lambda v: (f"background-color:{RED_SOFT};color:#B12F2F;font-weight:700" if v == POS_LABEL
                       else f"background-color:{GREEN_SOFT};color:#1F7A50;font-weight:700")
    st.dataframe(tampil.style.map(warna, subset=["Klasifikasi"]).format({"Probabilitas Financial Distress": "{:.4f}"}),
                 hide_index=True, width="stretch", column_config={"Tahun": st.column_config.NumberColumn(format="%d")})

    n_fd = int((res["Klasifikasi"] == POS_LABEL).sum())
    section("Ringkasan")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        chart(status_donut(n_fd, len(res) - n_fd))
    with c2:
        chart(importance_bar(FEATURES, [res[f"SHAP_{f}"].abs().mean() for f in FEATURES], "Variable Importance (SHAP)"))
    text(f"Perusahaan <b>{esc(res['Kode Saham'].iloc[0])}</b>: <b>{n_fd}</b> tahun diklasifikasikan Financial Distress dan "
         f"<b>{len(res) - n_fd}</b> tahun Non-Financial Distress, dari {len(res)} tahun data.")

    keluar = res[["Kode Saham", "Tahun", *FEATURES, "Probabilitas Financial Distress", "Klasifikasi"]]
    st.download_button("Unduh Hasil", excel_hasil(keluar), file_name="hasil_prediksi_financial_distress.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.write("")
    disclaimer()


# =====================================================================================
# 9. HALAMAN: PANDUAN PENGGUNAAN
# =====================================================================================
def page_panduan():
    page_title("Panduan Penggunaan", "Panduan Menggunakan Dashboard Prediksi Financial Distress Sektor Consumer Non-Cyclicals")
    shap_txt = ("Grafik <b>Variable Importance</b> (berbasis nilai SHAP) menampilkan variabel yang diurutkan dari tingkat "
                "kepentingan tertinggi hingga terendah terhadap prediksi model GBDT. Nilai SHAP positif berarti variabel tersebut "
                "mendorong naiknya probabilitas financial distress, sedangkan nilai SHAP negatif berarti menurunkan probabilitas "
                "financial distress.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("1. Tab Prediksi Financial Distress")
        card(steps(["Masukkan nilai PBV, CFO, DER, ROE, dan TATO perusahaan pada kolom yang tersedia, dalam bentuk desimal.",
                    "Klik tombol <b>Prediksi</b> untuk melihat hasil. Hasilnya berupa Probabilitas Financial Distress dan "
                    "Klasifikasi (Financial Distress atau Non-Financial Distress).",
                    "Baca rekomendasi untuk perusahaan dan catatan untuk investor yang ditampilkan di bawah hasil.",
                    shap_txt]))
    with c2:
        section("2. Tab Analisis Investor")
        card(steps(["Pilih satu kode saham dari daftar perusahaan. Tidak perlu memilih tahun karena 2023, 2024, dan 2025 "
                    "langsung ditampilkan.",
                    "Lihat tabel PBV, CFO, DER, ROE, dan TATO selama tiga tahun untuk membandingkan perkembangannya.",
                    "Baca Hasil Prediksi tiap tahun (hijau berarti tidak distress, merah berarti distress), lalu grafik tren "
                    "probabilitas dan Ringkasan untuk Investor.",
                    shap_txt]))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("3. Tab Input Excel")
        card(steps(["Siapkan file .xlsx berisi satu perusahaan dengan kolom Kode Saham, Tahun, PBV, CFO, DER, ROE, dan TATO, "
                    "maksimal tiga tahun data. Tahun dapat diisi sesuai periode laporan keuangan yang ingin diprediksi, dan nilai "
                    "variabel berupa angka desimal.",
                    "Unggah file, periksa pratinjau data, lalu klik tombol <b>Prediksi</b>.",
                    "Lihat tabel probabilitas dan klasifikasi untuk setiap tahun, lalu klik <b>Unduh Hasil</b> bila ingin "
                    "menyimpannya.",
                    "Grafik <b>Variable Importance</b> (berbasis nilai SHAP) menampilkan rata-rata besar pengaruh setiap variabel "
                    "terhadap prediksi model GBDT pada data yang diunggah, diurutkan dari yang tertinggi hingga terendah. "
                    "Semakin panjang batang, semakin besar pengaruh variabel tersebut terhadap hasil prediksi."]))
    with c2:
        section("4. Catatan Penggunaan")
        card(bullets(["Gunakan hasil dashboard sebagai alat bantu screening awal dalam analisis risiko keuangan perusahaan, "
                      "bukan sebagai satu-satunya dasar keputusan.",
                      "Model dilatih pada data perusahaan sektor Consumer Non-Cyclicals di BEI, sehingga hasil kurang tepat bila "
                      "digunakan untuk sektor lain."]))


# =====================================================================================
# 10. HALAMAN: PROFIL PENULIS
# =====================================================================================
def foto_profil():
    """Cari file foto profil (huruf besar/kecil tidak berpengaruh). Kembalikan (bytes, mime) atau None."""
    nama = {n.lower(): n for n in FOTO_PROFIL_NAMA}
    for f in BASE_DIR.iterdir():
        if f.is_file() and f.name.lower() in nama:
            return f.read_bytes(), ("image/png" if f.suffix.lower() == ".png" else "image/jpeg")
    return None


def page_profil():
    page_title("Profil Penulis")
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        gaya = (f"width:130px;height:130px;border-radius:50%;margin:6px auto 14px auto;border:5px solid {MINT};"
                f"box-shadow:0 6px 18px rgba(63,125,163,.25);")
        foto = foto_profil()
        if foto:
            b64 = base64.b64encode(foto[0]).decode()
            avatar = f'<img src="data:{foto[1]};base64,{b64}" alt="Foto penulis" style="{gaya}object-fit:cover;display:block;">'
        else:
            avatar = (f'<div style="{gaya}background:linear-gradient(135deg,{PRIMARY},{DARK_BLUE});color:#fff;font-size:44px;'
                      f'font-weight:800;display:flex;align-items:center;justify-content:center">AP</div>')
        show(f'<div class="card" style="text-align:center">{avatar}'
             f'<h3 style="margin:0">Artika Putri Rahmawati</h3><div class="small" style="margin-top:4px">NRP 2043231050</div>'
             f'<div style="margin-top:10px"><span class="badge info">Statistika Bisnis</span></div>'
             f'<div class="small" style="margin-top:10px">Fakultas Vokasi<br>Institut Teknologi Sepuluh Nopember (ITS)</div></div>')
    with c2:
        rows = AUTHOR + ([("Kontak", KONTAK)] if KONTAK else [])
        show(html_table(pd.DataFrame(rows, columns=["Keterangan", "Isi"])))
    st.write("")
    card("<b>Tentang Dashboard.</b> Dashboard ini dikembangkan sebagai bagian dari Tugas Akhir di Departemen Statistika Bisnis, "
         "Fakultas Vokasi, ITS, untuk mendukung deteksi dini risiko financial distress pada perusahaan sektor Consumer "
         "Non-Cyclicals di Bursa Efek Indonesia.", "card-blue")


# =====================================================================================
# 11. MAIN: HEADER + NAVIGASI DROPDOWN
# =====================================================================================
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    if not EXCEL_PATH.exists():
        st.error(f"File {EXCEL_PATH.name} tidak ditemukan. Letakkan file Excel di folder yang sama dengan app.py.")
        st.stop()

    kiri, kanan = st.columns([2.2, 1], vertical_alignment="center", gap="medium")
    with kiri:
        show('<div class="topbar"><div class="logo">📊</div><div>'
             '<div class="t1">Financial Distress Prediction Dashboard</div></div></div>')
    with kanan:
        show('<div class="nav-label">Menu navigasi</div>')
        halaman = st.selectbox("Menu navigasi", PAGES, key="nav", label_visibility="collapsed")

    {PAGES[0]: page_home, PAGES[1]: page_prediksi, PAGES[2]: page_investor,
     PAGES[3]: page_input_excel, PAGES[4]: page_panduan, PAGES[5]: page_profil}[halaman]()

    show('<div class="footer">Dashboard Prediksi Financial Distress · Sektor Consumer Non-Cyclicals (BEI) · '
         'Tugas Akhir Statistika Bisnis, Fakultas Vokasi ITS</div>')


main()
