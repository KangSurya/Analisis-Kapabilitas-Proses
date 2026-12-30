import io
import itertools
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

# ------------------------------------------------------------ konstanta
D2, D4 = 1.128, 3.267  # n = 2 (D3 = 0)
ALPHA = 0.05
COLS = ["no", "tanggal", "kadar_air", "jumlah_cacat"]
MIN_N = 10


# ------------------------------------------------------------ fungsi inti
def make_template() -> bytes:
    df = pd.DataFrame({
        "no": [1, 2, 3, 4, 5],
        "tanggal": pd.date_range("2025-10-06", periods=5, freq="7D").date,
        "kadar_air": [12.1, 12.8, 11.9, 12.5, 13.0],  # %
        "jumlah_cacat": [30.5, 25.0, 41.2, 28.8, 35.1],  # gram
    })
    buf = io.BytesIO()
    df.to_excel(buf, index=False, sheet_name="data")
    return buf.getvalue()


def imr(d: pd.DataFrame, col: str) -> pd.DataFrame:
    x = d[col].astype(float).reset_index(drop=True)
    mr = x.diff().abs()
    cl, mrbar = x.mean(), mr.mean()
    out = pd.DataFrame({
        "no": d["no"].values, "tanggal": d["tanggal"].values, "X": x, "MR": mr,
        "CL_I": cl, "UCL_I": cl + 3 * mrbar / D2, "LCL_I": cl - 3 * mrbar / D2,
        "CL_MR": mrbar, "UCL_MR": D4 * mrbar, "LCL_MR": 0.0,
    })
    out["OOC_I"] = (out["X"] > out["UCL_I"]) | (out["X"] < out["LCL_I"])
    out["OOC_MR"] = out["MR"] > out["UCL_MR"]
    return out


def clean_imr(df: pd.DataFrame, col: str, max_iter: int = 20):
    """Hapus titik di luar kendali secara iteratif (MR dulu, lalu I) sampai terkendali."""
    d = df[["no", "tanggal", col]].reset_index(drop=True)
    removed = []
    for it in range(1, max_iter + 1):
        res = imr(d, col)
        if res["OOC_MR"].any():
            idx, chart = res.index[res["OOC_MR"]], "MR"
        elif res["OOC_I"].any():
            idx, chart = res.index[res["OOC_I"]], "I"
        else:
            break
        for i in idx:
            removed.append({"iterasi": it, "peta": chart, "no": int(d.loc[i, "no"]),
                            "tanggal": d.loc[i, "tanggal"], "nilai": float(d.loc[i, col])})
        d = d.drop(idx).reset_index(drop=True)
        if len(d) < MIN_N:
            break
    res = imr(d, col)
    controlled = not (res["OOC_I"].any() or res["OOC_MR"].any())
    return d, res, removed, controlled


def cap_indices(x, bsa, bsb):
    x = np.asarray(x, float)
    sigma = np.abs(np.diff(x)).mean() / D2
    mu = x.mean()
    cpa = (bsa - mu) / (3 * sigma)
    if bsb is None:
        return dict(mu=mu, sigma=sigma, cp=None, cpa=cpa, cpb=None, cpk=cpa)
    cpb = (mu - bsb) / (3 * sigma)
    return dict(mu=mu, sigma=sigma, cp=(bsa - bsb) / (6 * sigma), cpa=cpa, cpb=cpb, cpk=min(cpa, cpb))


def transform(x, bsa, bsb):
    x = np.asarray(x, float)
    if (x > 0).all() and bsa > 0 and (bsb is None or bsb > 0):
        xt, lam = stats.boxcox(x)
        return xt, lam, "Box-Cox", lambda v: stats.boxcox(np.asarray(v, float), lmbda=lam)
    xt, lam = stats.yeojohnson(x)
    return xt, lam, "Yeo-Johnson", lambda v: stats.yeojohnson(np.asarray(v, float), lmbda=lam)


def analyze(df, col, bsa, bsb, use_tf):
    res0 = imr(df[["no", "tanggal", col]], col)
    d, res, removed, controlled = clean_imr(df, col)
    A = dict(col=col, res0=res0, d=d, res=res, removed=removed, controlled=controlled,
             n=len(d), norm=None, tf=None, cap=None, scale=None)
    if not controlled or len(d) < MIN_N:
        return A
    x = d[col].values
    A["norm"] = lilliefors(x, dist="norm")  # (statistik, p-value)
    if A["norm"][1] > ALPHA:
        A["cap"], A["scale"] = cap_indices(x, bsa, bsb), "data asli"
    elif use_tf:
        xt, lam, name, f = transform(x, bsa, bsb)
        s1, p1 = lilliefors(xt, dist="norm")
        tf = dict(name=name, lam=float(lam), xt=xt, stat=s1, p=p1)
        if p1 > ALPHA:
            tf["bsa_t"] = float(f([bsa])[0])
            tf["bsb_t"] = None if bsb is None else float(f([bsb])[0])
            A["cap"] = cap_indices(xt, tf["bsa_t"], tf["bsb_t"])
            A["scale"] = f"data transformasi {name} (λ = {lam:.3f})"
        A["tf"] = tf
    return A


# ------------------------------------------------------------ grafik
def plot_imr(res, label):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=(f"Peta MR - {label}", f"Peta Individu (I) - {label}"))
    rows = [("MR", "CL_MR", "UCL_MR", "LCL_MR", "OOC_MR"), ("X", "CL_I", "UCL_I", "LCL_I", "OOC_I")]
    for r, (v, cl, ucl, lcl, ooc) in enumerate(rows, start=1):
        fig.add_trace(go.Scatter(x=res["no"], y=res[v], mode="lines+markers",
                                 line=dict(color="#C98A4B")), row=r, col=1)
        bad = res[res[ooc]]
        fig.add_trace(go.Scatter(x=bad["no"], y=bad[v], mode="markers",
                                 marker=dict(color="#FF5A4D", size=11, symbol="x")), row=r, col=1)
        for name, color, dash in [(cl, "#8FBF7A", "solid"), (ucl, "#E4795A", "dash"), (lcl, "#E4795A", "dash")]:
            fig.add_trace(go.Scatter(x=res["no"], y=res[name], mode="lines",
                                     line=dict(color=color, dash=dash)), row=r, col=1)
    fig.update_layout(height=600, showlegend=False, margin=dict(t=40, b=10))
    fig.update_xaxes(title_text="Produksi ke-", row=2, col=1)
    return fig


def qq_fig(x, title):
    (osm, osr), (slope, icpt, _) = stats.probplot(x, dist="norm")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Data", marker=dict(color="#C98A4B")))
    fig.add_trace(go.Scatter(x=osm, y=slope * osm + icpt, mode="lines", name="Garis normal",
                             line=dict(color="#E4795A")))
    fig.update_layout(title=title, height=330, showlegend=False, margin=dict(t=40, b=10),
                      xaxis_title="Kuantil teoritis", yaxis_title="Kuantil sampel")
    return fig


def hist_fig(x, title):
    fig = go.Figure(go.Histogram(x=x, nbinsx=12, marker_color="#C98A4B"))
    fig.update_layout(title=title, height=330, margin=dict(t=40, b=10))
    return fig


_cnt = itertools.count()
GRID = "rgba(245,233,218,0.12)"
INK = "#F5E9DA"


def style_fig(fig):
    """Grafik gelap transparan agar menyatu dengan latar dashboard."""
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans, sans-serif", color=INK),
                      title=dict(font=dict(size=15), x=0))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_layout(dragmode=False)  # agar layar sentuh tetap bisa digulir
    if any(t.type == "pie" for t in fig.data):
        fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05),
                          margin=dict(t=50, b=10, l=10, r=10))
    return fig


def show(container, fig, **kw):
    """plotly_chart dengan key unik agar tidak bentrok antar grafik."""
    container.plotly_chart(style_fig(fig), key=f"pc{next(_cnt)}",
                           config={"displayModeBar": False}, **kw)


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def cap_row(name, A, bsa, bsb):
    row = dict(Variabel=name, n_dipakai=A["n"], Titik_dihapus=len(A["removed"]),
               BSB=bsb, BSA=bsa, Terkendali=A["controlled"])
    if A["norm"]:
        row["p_normal_asli"] = A["norm"][1]
    if A["tf"]:
        row.update(Transformasi=A["tf"]["name"], Lambda=A["tf"]["lam"], p_normal_transformasi=A["tf"]["p"])
    if A["cap"]:
        c = A["cap"]
        row.update(Skala=A["scale"], Cp=c["cp"], CpA=c["cpa"], CpB=c["cpb"], Cpk=c["cpk"],
                   Kapabel=("Ya" if (c["cp"] if c["cp"] is not None else c["cpk"]) > 1 else "Tidak"))
    return row



# ------------------------------------------------------------ tampilan
APP_TITLE = "KAPABILITAS PROSES PRODUKSI KOPI ARABIKA"


def cup(size=22):
    """Ikon cangkir kopi (SVG), warna mengikuti aksen karamel."""
    return (f'<svg class="cup" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="#C98A4B" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M4 10h12v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5z"/><path d="M16 11h2a2.5 2.5 0 0 1 0 5h-2"/>'
            '<path d="M8 3c0 1.5 1 1.5 1 3M12 3c0 1.5 1 1.5 1 3"/></svg>')
BLUE, GREEN, AMBER, RED, PLUM = "#C98A4B", "#8FBF7A", "#E8B94A", "#E4795A", "#9C4A3C"
VARS = {"Kadar Air": ("kadar_air", "Kadar Air (%)"), "Jumlah Cacat": ("jumlah_cacat", "Jumlah Cacat (gram)")}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&display=swap');
.stApp {background:linear-gradient(160deg,#1A110C 0%,#2B1B13 100%); color:#F5E9DA; font-family:'DM Sans',sans-serif;}
[data-testid="stHeader"], [data-testid="stDecoration"], [data-testid="stToolbar"] {display:none;}
.stApp, [data-testid="stAppViewContainer"] {overflow-x:hidden;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
footer, #MainMenu {visibility:hidden;}
.block-container {padding:1rem 1.5rem 3rem 1.5rem !important; max-width:1400px;}
h1,h2,h3,h4,h5 {color:#F5E9DA;}

/* navbar */
.st-key-navbar {background:#120B07; border:1px solid rgba(201,138,75,.45); border-bottom:3px solid #C98A4B;
                border-radius:12px; padding:10px 16px 10px 16px; margin:0 0 22px 0;}
.brand {font-weight:700; letter-spacing:.06em; font-size:1.05rem; padding:8px 0 1rem 0; color:#F5E9DA; line-height:1.3;}
.st-key-navbar button {border:none; background:transparent; color:#E6D5BF; font-weight:600;}
.st-key-navbar button[kind="primary"], .st-key-navbar [data-testid="stBaseButton-primary"] {
    background:#C98A4B; color:#1A110C;}

/* beranda */
.hero-title {text-align:center; font-size:2.3rem; font-weight:700; line-height:1.25; margin:30px auto 10px auto; max-width:900px;}
.hero-subtitle {text-align:center; color:#D8C4AC; font-size:1.1rem; margin:0 auto 34px auto; max-width:820px;}
.instruction-box {background:rgba(201,138,75,.08); border:1px solid rgba(201,138,75,.35); border-radius:14px;
                  padding:28px 34px; max-width:820px; margin:0 auto 18px auto;}
.instruction-box h3 {text-align:center; margin:0 0 22px 0; padding-bottom:10px; border-bottom:1px solid #C98A4B; color:#F5E9DA;}
.step-item {display:flex; align-items:flex-start; gap:16px; margin-bottom:16px;}
.step-num {flex:0 0 34px; height:34px; border-radius:50%; background:#C98A4B; color:#1A110C; font-weight:700;
           display:flex; align-items:center; justify-content:center;}
.step-text {padding-top:5px; line-height:1.5;}
.st-key-start {max-width:340px; margin:0 auto;}

/* panel analisis */
[class*="st-key-panel_"] {background:rgba(201,138,75,.07); border:1px solid rgba(201,138,75,.30);
                          border-radius:14px; padding:16px 16px 10px 16px;}
.card-title {font-size:1.15rem; font-weight:700; margin:0 0 6px 0; color:#F5E9DA;}
.input-label {font-size:.85rem; font-weight:600; color:#D8C4AC; margin:8px 0 0 0;}
.small-muted {font-size:.78rem; color:#B09A82; margin:6px 0 12px 0; line-height:1.45;}
.st-key-tpl button {background:#3A281C; color:#F5E9DA; border:1px solid rgba(201,138,75,.4);}
.st-key-export button {background:#6E9A55; color:#fff; border:none;}

/* KPI */
.kpi-wrap {display:block;}
.kpi-card {background:rgba(18,11,7,.55); border:1px solid rgba(201,138,75,.28); border-radius:12px;
           padding:12px 12px 12px 14px; margin-bottom:12px;}
.kpi-title {font-size:1.05rem; font-weight:700; color:#C98A4B;}
.kpi-sub {font-size:.78rem; color:#B09A82; margin-bottom:2px;}
.kpi-value {font-size:2.1rem; font-weight:700; line-height:1.2; font-variant-numeric:tabular-nums;}
.pill {display:inline-block; padding:2px 10px; border-radius:99px; font-size:.76rem; font-weight:600;}
.pill.ok {background:rgba(143,191,122,.18); color:#B5DCA3;}
.pill.warn {background:rgba(232,185,74,.18); color:#F6CE80;}
.pill.bad {background:rgba(228,121,90,.18); color:#F2A58E;}
.pill.na {background:rgba(176,154,130,.18); color:#D8C4AC;}
.concl {border-radius:10px; padding:10px 12px; font-size:.85rem; line-height:1.45; margin-top:4px;}
.concl.ok {background:rgba(143,191,122,.14); border-left:4px solid #8FBF7A;}
.concl.warn {background:rgba(232,185,74,.14); border-left:4px solid #E8B94A;}
.concl.bad {background:rgba(228,121,90,.14); border-left:4px solid #E4795A;}
.concl.na {background:rgba(176,154,130,.12); border-left:4px solid #B09A82;}

/* penjelasan */
.explain {background:rgba(18,11,7,.5); border-left:4px solid #C98A4B; border-radius:8px;
          padding:12px 16px; margin:10px 0 14px 0; font-size:.93rem; line-height:1.6; color:#EADCC8;}
.explain .ex-t {font-weight:700; color:#C98A4B; margin-bottom:4px; font-size:.82rem;
                letter-spacing:.08em; text-transform:uppercase;}
.explain p {margin:0 0 8px 0;}
.explain table {width:100%; border-collapse:collapse; font-size:.88rem; margin:6px 0 10px 0;}
.explain th, .explain td {border-bottom:1px solid rgba(201,138,75,.25); padding:6px 8px; text-align:left;}
.explain th {color:#B09A82; font-weight:600;}
.st-key-panel_left [data-testid="stHorizontalBlock"] {flex-wrap:nowrap !important;}
.st-key-panel_left [data-testid="stColumn"] {min-width:0 !important; flex:1 1 0 !important; width:auto !important;}

/* nuansa kopi */
.stApp {background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='150' height='150' viewBox='0 0 150 150'%3E%3Cg fill='none' stroke='%23C98A4B' stroke-opacity='.09' stroke-width='2'%3E%3Cg transform='translate(34 38) rotate(-30)'%3E%3Cellipse rx='15' ry='22'/%3E%3Cpath d='M0 -22C-8 -8 8 8 0 22'/%3E%3C/g%3E%3Cg transform='translate(108 104) rotate(40)'%3E%3Cellipse rx='15' ry='22'/%3E%3Cpath d='M0 -22C-8 -8 8 8 0 22'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E"), linear-gradient(160deg,#1A110C 0%,#2B1B13 100%);}
.hero-title, .card-title, .instruction-box h3, .kpi-value, .sec {font-family:'Fraunces', serif;}
.hero-icon {text-align:center; margin-top:14px;}
.hero-eyebrow {text-align:center; letter-spacing:.2em; text-transform:uppercase; font-size:.78rem; color:#C98A4B; margin-top:6px;}
.hero-title {margin-top:8px !important;}
.brand svg {vertical-align:-5px; margin-right:9px;}
.step-num {background:linear-gradient(145deg,#D9A066,#B8733A); box-shadow:0 2px 6px rgba(0,0,0,.35);}
.card-title::before, .sec::before {content:""; display:inline-block; width:9px; height:14px; border-radius:50%;
    margin-right:9px; transform:rotate(-25deg); vertical-align:-1px;
    background:linear-gradient(100deg, transparent 44%, #1A110C 44%, #1A110C 56%, transparent 56%), #C98A4B;}
.instruction-box {box-shadow:0 8px 28px rgba(0,0,0,.28);}
[data-testid="stBaseButton-primary"] {color:#1A110C !important; font-weight:600;}
.kpi-card {border-left:3px solid #C98A4B;}

/* tablet dan handphone: panel ditumpuk, urutan: input, kapabilitas, peta kendali */
@media (max-width: 992px) {
  div[data-testid="stHorizontalBlock"]:has(.st-key-panel_left) {flex-wrap:wrap !important;}
  div[data-testid="stHorizontalBlock"]:has(.st-key-panel_left) > div[data-testid="stColumn"] {
      flex:1 1 100% !important; min-width:100% !important; width:100% !important;}
  div[data-testid="stHorizontalBlock"]:has(.st-key-panel_left) > div[data-testid="stColumn"]:nth-child(3) {order:2;}
  div[data-testid="stHorizontalBlock"]:has(.st-key-panel_left) > div[data-testid="stColumn"]:nth-child(2) {order:3;}
  .st-key-navbar [data-testid="stHorizontalBlock"] {flex-wrap:wrap !important; gap:.4rem !important;}
  .st-key-navbar [data-testid="stColumn"]:nth-child(1) {flex:1 1 100% !important; min-width:100% !important;}
  .st-key-navbar [data-testid="stColumn"]:nth-child(n+2) {flex:1 1 calc(50% - .4rem) !important; min-width:calc(50% - .4rem) !important;}
  .kpi-wrap {display:flex; gap:10px;}
  .kpi-wrap .kpi-card {flex:1; min-width:0;}
}
@media (max-width: 640px) {
  .block-container {padding:.7rem .8rem 5rem .8rem !important;}
  .st-key-navbar {padding:10px 12px 10px 12px; margin-bottom:16px;}
  .brand {font-size:.88rem; letter-spacing:.03em; padding-top:2px;}
  .hero-title {font-size:1.55rem; margin-top:18px;}
  .hero-subtitle {font-size:.95rem; margin-bottom:22px;}
  .instruction-box {padding:18px 16px;}
  .step-item {gap:12px;}
  [class*="st-key-panel_"] {padding:12px 10px 8px 10px;}
  .kpi-value {font-size:1.7rem;}
  .explain {padding:10px 12px; font-size:.9rem; overflow-x:auto;}
  .explain table {min-width:520px;}
}
</style>
"""


def idn(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def pill(text, kind):
    return f'<span class="pill {kind}">{text}</span>'


def explain(title, body):
    st.markdown(f'<div class="explain"><div class="ex-t">{title}</div>{body}</div>', unsafe_allow_html=True)


def goto(page):
    st.session_state["page"] = page


# ------------------------------------------------------------ teks penjelasan
def spec_in_scale(A, bsa, bsb):
    tf = A["tf"]
    if A["cap"] and tf and "bsa_t" in tf and (A["scale"] or "").startswith("data transformasi"):
        return tf["bsa_t"], tf["bsb_t"]
    return bsa, bsb


def txt_control(A):
    base = ("<p><b>Peta I</b> menampilkan nilai setiap produksi. <b>Peta MR</b> menampilkan selisih antara dua "
            "produksi yang berurutan, yaitu seberapa besar loncatan dari satu batch ke batch berikutnya. "
            "Garis hijau adalah rata-rata proses, sedangkan garis merah putus-putus adalah batas kendali "
            "(sekitar 3 simpangan baku dari rata-rata).</p>"
            "<p>Selama semua titik berada di antara dua garis merah, proses dianggap <b>stabil</b> dan "
            "variasinya hanya variasi alami. Titik bertanda x merah berarti ada penyebab khusus, misalnya "
            "bahan baku, kondisi penjemuran, atau kesalahan operator, yang perlu ditelusuri. "
            "Batas kendali dihitung dari data, sedangkan batas spesifikasi (BSA dan BSB) ditetapkan oleh standar produk, "
            "jadi keduanya berbeda.</p>")
    if A["removed"]:
        it = max(r["iterasi"] for r in A["removed"])
        base += (f"<p><b>Hasil pada data Anda:</b> {len(A['removed'])} titik di luar batas kendali dihapus sementara "
                 f"dalam {it} iterasi, sehingga peta di atas dihitung dari {A['n']} data yang tersisa. "
                 "Penyebab titik-titik tersebut tetap perlu ditelusuri.</p>")
    else:
        base += "<p><b>Hasil pada data Anda:</b> seluruh titik berada dalam batas kendali, proses stabil.</p>"
    return base


def txt_normal(A):
    p0 = A["norm"][1]
    t = ("<p>Cp dan Cpk mengandaikan data menyebar mengikuti kurva lonceng (distribusi normal). "
         "Uji Kolmogorov-Smirnov (Lilliefors) memeriksa hal itu: bila <b>p-value lebih besar dari 0,05</b>, "
         "data dianggap normal. Pada <b>Q-Q plot</b>, titik yang mengikuti garis lurus berarti data normal, "
         "sedangkan titik yang melengkung berarti data miring atau tidak normal.</p>")
    if p0 > ALPHA:
        t += f"<p><b>Hasil pada data Anda:</b> p-value = {idn(p0, 3)}, data dapat dianggap normal. Cp dan Cpk dihitung dari data asli.</p>"
    else:
        t += (f"<p><b>Hasil pada data Anda:</b> p-value = {idn(p0, 3)}, data tidak normal. "
              "Nilai Cp dan Cpk dari data asli tidak dapat dipercaya, sehingga transformasi diperlukan.</p>")
    return t


TXT_TF = ("<p>Transformasi mengubah skala data (misalnya mendekati akar atau logaritma) supaya bentuk sebarannya "
          "mendekati normal. <b>Peta kendali tetap memakai data asli</b>. Transformasi hanya dipakai untuk menghitung Cp dan Cpk, "
          "dan batas spesifikasi ikut diubah dengan rumus yang sama, sehingga kesimpulan kapabilitasnya tetap sahih. "
          "Angka rata-rata dan simpangan baku pada skala ini tidak sama dengan satuan aslinya.</p>")


def txt_cap(A, col, label, bsa, bsb):
    c = A["cap"]
    if c is None:
        return ("<p>Cp dan Cpk belum dapat dihitung karena proses belum terkendali atau data belum berdistribusi normal. "
                "Aktifkan transformasi pada panel Indeks Kapabilitas bila tersedia.</p>")
    sa, sb = spec_in_scale(A, bsa, bsb)
    width = sa - sb
    used = 6 * c["sigma"] / width * 100
    pos = (c["mu"] - sb) / width * 100
    out = []
    if c["cp"] > 1:
        out.append(f"<p><b>Presisi (Cp = {idn(c['cp'])}).</b> Sebaran hasil produksi hanya memakai sekitar {used:.0f}% "
                   "dari lebar spesifikasi, jadi hasil produksi cukup rapat dan masih ada ruang aman di dalam batas. "
                   "Presisi baik.</p>")
    else:
        out.append(f"<p><b>Presisi (Cp = {idn(c['cp'])}).</b> Sebaran hasil produksi memakai sekitar {used:.0f}% "
                   "dari lebar spesifikasi (idealnya kurang dari 100%). Sebaran sebesar itu membuat sebagian hasil "
                   "berpeluang keluar batas, bahkan bila rata-rata sudah tepat di tengah. Presisi belum memadai: kurangi "
                   "sumber variasi antar batch.</p>")
    if col == "jumlah_cacat":
        k = "baik" if c["cpa"] > 1 else "belum memadai"
        out.append(f"<p><b>Akurasi (Cpk = {idn(c['cpk'])}).</b> Untuk jumlah cacat, makin sedikit makin baik, sehingga "
                   f"rata-rata yang dekat BSB (0 gram) tidak masalah. Perhatikan sisi atas: CpA = {idn(c['cpa'])}, "
                   f"artinya jarak rata-rata ke BSA masih {k} dibanding variasi prosesnya.</p>")
    else:
        sisi = "BSA (batas atas)" if c["cpa"] < c["cpb"] else "BSB (batas bawah)"
        if c["cpk"] > 1:
            out.append(f"<p><b>Akurasi (Cpk = {idn(c['cpk'])}).</b> Rata-rata proses berada pada sekitar {pos:.0f}% "
                       "dari rentang spesifikasi (50% berarti tepat di tengah), cukup jauh dari kedua batas. Akurasi baik.</p>")
        elif abs(pos - 50) <= 10:
            out.append(f"<p><b>Akurasi (Cpk = {idn(c['cpk'])}).</b> Rata-rata proses berada pada sekitar {pos:.0f}% "
                       "dari rentang spesifikasi, sudah dekat dengan tengah (50%). Jadi Cpk yang rendah terutama "
                       "disebabkan oleh <b>variasi yang lebar</b> (presisi), bukan oleh posisi rata-rata. "
                       "Memperbaiki variasi akan menaikkan Cp maupun Cpk.</p>")
        else:
            geser = f" Targetkan rata-rata sekitar {idn((bsa + bsb) / 2)}." if sa == bsa else ""
            out.append(f"<p><b>Akurasi (Cpk = {idn(c['cpk'])}).</b> Rata-rata proses berada pada sekitar {pos:.0f}% "
                       f"dari rentang spesifikasi, terlalu dekat dengan {sisi}. Akurasi belum memadai: geser "
                       f"rata-rata ke tengah rentang.{geser}</p>")
    if c["cp"] > c["cpk"] + 0.05 and col != "jumlah_cacat":
        out.append("<p>Cpk lebih kecil dari Cp, artinya masalah utamanya ada pada <b>posisi rata-rata</b> "
                   "(akurasi), bukan pada variasi.</p>")
    if A["scale"] and A["scale"].startswith("data transformasi"):
        out.append("<p><i>Perhitungan memakai data hasil transformasi, sehingga persentase di atas dinyatakan pada skala transformasi.</i></p>")
    return "".join(out)


def conclusion_html(A, col):
    c = A["cap"]
    if c is None:
        return '<div class="concl na"><b>Kesimpulan</b><br>Kapabilitas belum dapat dinilai.</div>'
    cp, cpk = c["cp"], c["cpk"]
    if cp > 1 and cpk > 1:
        k, t = "ok", "Proses <b>kapabel</b>: presisi dan akurasi sudah memenuhi."
    elif cp > 1 and col == "jumlah_cacat":
        k, t = "warn", "Variasi sempit, tetapi rata-rata <b>terlalu dekat BSA</b>. Turunkan jumlah cacat."
    elif cp > 1:
        k, t = "warn", "Presisi baik, <b>akurasi belum</b>. Geser rata-rata ke tengah spesifikasi."
    else:
        k, t = "bad", "Proses <b>belum kapabel</b>: variasi terlalu lebar untuk spesifikasi."
    return f'<div class="concl {k}"><b>Kesimpulan</b><br>{t}</div>'


# ------------------------------------------------------------ halaman beranda
def page_beranda():
    st.markdown(f'<div class="hero-icon">{cup(60)}</div>'
                '<div class="hero-eyebrow">Kopi arabika natural anaerobic</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="hero-title">Selamat Datang di Dashboard Analisis Kapabilitas Proses Produksi Kopi Arabika</div>
<div class="hero-subtitle">Sistem monitoring dan evaluasi kemampuan proses produksi menggunakan peta kendali
Individual-Moving Range (I-MR), dengan variabel kadar air dan jumlah cacat</div>
<div class="instruction-box"><h3>Petunjuk Penggunaan</h3>
<div class="step-item"><div class="step-num">1</div><div class="step-text">Unduh <b>Template Excel</b> pada menu Analisis agar format data sesuai (kolom no, tanggal, kadar_air, jumlah_cacat).</div></div>
<div class="step-item"><div class="step-num">2</div><div class="step-text">Masukkan <b>Batas Spesifikasi Atas (BSA)</b> dan <b>Batas Spesifikasi Bawah (BSB)</b> untuk kadar air dan jumlah cacat sesuai standar produk.</div></div>
<div class="step-item"><div class="step-num">3</div><div class="step-text">Tentukan rentang tanggal pengamatan pada menu <b>Periode</b>.</div></div>
<div class="step-item"><div class="step-num">4</div><div class="step-text">Unggah file Excel berisi data produksi, lalu klik tombol <b>Update</b>.</div></div>
<div class="step-item"><div class="step-num">5</div><div class="step-text">Pilih variabel, lalu perhatikan <b>Peta Kendali I-MR</b>. Titik berwarna merah berada di luar batas kendali dan dihapus sementara dari perhitungan; telusuri penyebabnya.</div></div>
<div class="step-item"><div class="step-num">6</div><div class="step-text">Periksa uji normalitas (gunakan transformasi bila data tidak normal), lalu lihat nilai <b>Cp dan Cpk</b> di panel kanan untuk mengetahui presisi dan akurasi proses.</div></div>
</div>""", unsafe_allow_html=True)
    st.button("Mulai Analisis Data »", type="primary", width="stretch", key="start", on_click=goto, args=("Analisis",))


# ------------------------------------------------------------ bagian halaman analisis
def center_panel(A, label):
    st.markdown('<div class="card-title">Peta Kendali I-MR</div>', unsafe_allow_html=True)
    show(st, plot_imr(A["res"], label), width="stretch")
    if not A["controlled"] or A["n"] < MIN_N:
        st.markdown(pill("Proses belum terkendali", "bad") + " Data tersisa terlalu sedikit atau tidak kunjung terkendali; "
                    "kapabilitas tidak dapat dihitung.", unsafe_allow_html=True)
    elif A["removed"]:
        st.markdown(pill(f"{len(A['removed'])} titik dihapus sementara", "warn") +
                    " Titik di luar batas kendali dikeluarkan dari perhitungan. Telusuri penyebabnya.",
                    unsafe_allow_html=True)
        with st.expander("Lihat titik yang dihapus"):
            st.dataframe(pd.DataFrame(A["removed"]), width="stretch", hide_index=True)
    else:
        st.markdown(pill("Proses terkendali", "ok") + " Seluruh titik berada dalam batas kendali.",
                    unsafe_allow_html=True)
    r = A["res"].iloc[0]
    st.caption(f"Peta I: BKA {r.UCL_I:.3f} | GT {r.CL_I:.3f} | BKB {r.LCL_I:.3f}    "
               f"Peta MR: BKA {r.UCL_MR:.3f} | GT {r.CL_MR:.3f} | BKB 0")
    with st.expander("Peta kendali awal (sebelum penghapusan titik)"):
        show(st, plot_imr(A["res0"], label), width="stretch")
    explain("Cara membaca peta kendali", txt_control(A))


def right_panel(A, col):
    st.markdown('<div class="card-title">Indeks Kapabilitas</div>', unsafe_allow_html=True)
    c = A["cap"]
    cp_v = idn(c["cp"]) if c else "-"
    cpk_v = idn(c["cpk"]) if c else "-"
    cp_p = pill("Presisi baik", "ok") if c and c["cp"] > 1 else (pill("Presisi kurang", "bad") if c else pill("Belum dihitung", "na"))
    ok_t, bad_t = ("Jauh dari BSA", "Dekat BSA") if col == "jumlah_cacat" else ("Akurasi baik", "Akurasi kurang")
    ck_p = pill(ok_t, "ok") if c and c["cpk"] > 1 else (pill(bad_t, "bad") if c else pill("Belum dihitung", "na"))
    st.markdown(f'<div class="kpi-wrap"><div class="kpi-card"><div class="kpi-title">Cp</div><div class="kpi-sub">Presisi (variasi)</div>'
                f'<div class="kpi-value">{cp_v}</div>{cp_p}</div>'
                f'<div class="kpi-card"><div class="kpi-title">Cpk</div><div class="kpi-sub">Akurasi (ketepatan rata-rata)</div>'
                f'<div class="kpi-value">{cpk_v}</div>{ck_p}</div></div>', unsafe_allow_html=True)
    if c:
        st.caption(f"CpA = {idn(c['cpa'])} | CpB = {idn(c['cpb'])}" if c["cpb"] is not None else f"CpA = {idn(c['cpa'])}")
    st.markdown(conclusion_html(A, col), unsafe_allow_html=True)
    if A["norm"] and A["norm"][1] <= ALPHA:
        st.write("")
        v = st.toggle("Transformasi data", value=st.session_state.get(f"tfp_{col}", True), key=f"tf_{col}",
                      help="Data tidak normal. Transformasi hanya dipakai untuk menghitung Cp dan Cpk.")
        st.session_state[f"tfp_{col}"] = v


def panel_capability_explain(A, col, label, bsa, bsb):
    explain("Memahami presisi dan akurasi",
            "<p>Bayangkan produksi seperti menembak papan target, dengan bagian tengah rentang spesifikasi sebagai sasaran. "
            "<b>Presisi</b> menunjukkan seberapa rapat tembakan berkumpul (variasi kecil). <b>Akurasi</b> menunjukkan seberapa dekat "
            "pusat kumpulan tembakan itu dengan sasaran. Keduanya bisa berbeda: tembakan bisa rapat tetapi meleset dari sasaran.</p>"
            "<table><tr><th>Kondisi</th><th>Gambaran</th><th>Nilai indeks</th><th>Tindakan</th></tr>"
            "<tr><td>Presisi baik, akurasi baik</td><td>Rapat dan tepat di tengah</td><td>Cp &gt; 1 dan Cpk &gt; 1</td><td>Pertahankan proses</td></tr>"
            "<tr><td>Presisi baik, akurasi kurang</td><td>Rapat tetapi bergeser</td><td>Cp &gt; 1 dan Cpk &le; 1</td><td>Geser rata-rata ke tengah</td></tr>"
            "<tr><td>Presisi kurang</td><td>Tersebar lebar</td><td>Cp &le; 1</td><td>Kurangi variasi proses</td></tr></table>"
            "<p><b>Cp</b> = lebar spesifikasi dibagi lebar sebaran proses (6 simpangan baku); mengukur presisi tanpa memedulikan posisi rata-rata. "
            "<b>Cpk</b> = jarak rata-rata ke batas spesifikasi terdekat dibagi 3 simpangan baku; mengukur presisi sekaligus akurasi. "
            "Cpk tidak pernah lebih besar dari Cp. Proses dinilai kapabel bila nilainya lebih dari 1.</p>"
            f"<p><b>Hasil untuk {label}:</b></p>" + txt_cap(A, col, label, bsa, bsb))


def tab_normal(A, col, label):
    if not A["norm"]:
        st.info("Uji normalitas dilakukan setelah proses terkendali.")
        return
    x = A["d"][col].values
    st.markdown(f"**Data asli**: D = {idn(A['norm'][0], 4)}, p-value = {idn(A['norm'][1], 4)} "
                f"({'normal' if A['norm'][1] > ALPHA else 'tidak normal'}, α = 0,05)")
    c1, c2 = st.columns(2)
    show(c1, hist_fig(x, "Histogram data asli"), width="stretch")
    show(c2, qq_fig(x, "Q-Q plot data asli"), width="stretch")
    explain("Cara membaca uji normalitas", txt_normal(A))
    tf = A["tf"]
    if tf:
        st.markdown(f"**Setelah transformasi {tf['name']}** (λ = {idn(tf['lam'], 4)}): D = {idn(tf['stat'], 4)}, "
                    f"p-value = {idn(tf['p'], 4)} ({'normal' if tf['p'] > ALPHA else 'masih tidak normal'})")
        c3, c4 = st.columns(2)
        show(c3, hist_fig(tf["xt"], "Histogram setelah transformasi"), width="stretch")
        show(c4, qq_fig(tf["xt"], "Q-Q plot setelah transformasi"), width="stretch")
        if "bsa_t" in tf:
            st.caption(f"Batas spesifikasi setelah transformasi: BSA = {tf['bsa_t']:.4f}"
                       + (f", BSB = {tf['bsb_t']:.4f}" if tf["bsb_t"] is not None else ""))
        explain("Tentang transformasi", TXT_TF)


def tab_cacat(df, bsb_ka, bsa_ka, bsb_cc, bsa_cc, berat):
    ka, cc = df["kadar_air"], df["jumlah_cacat"]
    bawah, atas = int((ka < bsb_ka).sum()), int((ka > bsa_ka).sum())
    cb, ca = int((cc < bsb_cc).sum()), int((cc > bsa_cc).sum())
    ka_ok = (ka >= bsb_ka) & (ka <= bsa_ka)
    cc_ok = (cc >= bsb_cc) & (cc <= bsa_cc)
    sc = [("Lolos keduanya", int((ka_ok & cc_ok).sum()), GREEN), ("Gagal kadar air saja", int((~ka_ok & cc_ok).sum()), AMBER),
          ("Gagal cacat saja", int((ka_ok & ~cc_ok).sum()), RED), ("Gagal keduanya", int((~ka_ok & ~cc_ok).sum()), PLUM)]
    p1, p2, p3 = st.columns(3)
    show(p1, px.pie(names=["Di bawah BSB", "Di atas BSA", "Sesuai"], values=[bawah, atas, len(df) - bawah - atas],
                    hole=0.45, title="Kadar air", color_discrete_sequence=[AMBER, RED, GREEN]), width="stretch")
    show(p2, px.pie(names=["Di bawah BSB", "Di atas BSA", "Sesuai"], values=[cb, ca, len(df) - cb - ca],
                    hole=0.45, title="Jumlah cacat", color_discrete_sequence=[AMBER, RED, GREEN]), width="stretch")
    show(p3, px.pie(names=[x[0] for x in sc], values=[x[1] for x in sc], hole=0.45, title="Gabungan",
                    color_discrete_sequence=[x[2] for x in sc]), width="stretch")
    pct = df.assign(cacat_pct=cc / berat * 100)
    fig = px.line(pct, x="no", y="cacat_pct", markers=True, color_discrete_sequence=[BLUE],
                  title=f"Persentase cacat per batch (gram / {berat:g} g x 100%)")
    fig.add_hline(y=bsa_cc / berat * 100, line_dash="dash", line_color="#E4795A", annotation_text="BSA")
    show(st, fig, width="stretch")
    gagal = len(df) - sc[0][1]
    explain("Cara membaca diagram Cacat (%)",
            "<p>Diagram lingkaran menunjukkan proporsi batch yang <b>sesuai</b> atau <b>keluar spesifikasi</b> "
            "(di bawah BSB atau di atas BSA) pada data yang diamati. Berbeda dengan Cp dan Cpk yang memperkirakan "
            "kemampuan proses ke depan, angka ini adalah fakta dari batch yang sudah diproduksi. "
            "Grafik garis di bawahnya menunjukkan persentase cacat tiap batch terhadap berat sampel uji.</p>"
            f"<p><b>Hasil pada data Anda:</b> {gagal} dari {len(df)} batch ({idn(gagal / len(df) * 100, 1)}%) tidak memenuhi "
            f"setidaknya satu spesifikasi. Rata-rata cacat adalah {idn(pct['cacat_pct'].mean())}% dari berat sampel.</p>")


def tab_data(df, A):
    st.markdown("**Data pada periode terpilih**")
    st.dataframe(df, width="stretch", hide_index=True)
    st.markdown("**Hasil perhitungan I-MR (data setelah penghapusan titik)**")
    st.dataframe(A["res"], width="stretch", hide_index=True)


def build_export(df, A_ka, A_cc, specs):
    (bsa_ka, bsb_ka), (bsa_cc, bsb_cc) = specs
    summ = pd.DataFrame([cap_row("Kadar Air", A_ka, bsa_ka, bsb_ka), cap_row("Jumlah Cacat", A_cc, bsa_cc, bsb_cc)])
    removed = pd.DataFrame([dict(variabel=n, **r) for n, A in [("Kadar Air", A_ka), ("Jumlah Cacat", A_cc)]
                            for r in A["removed"]])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        A_ka["res"].to_excel(w, sheet_name="IMR_Kadar_Air", index=False)
        A_cc["res"].to_excel(w, sheet_name="IMR_Jumlah_Cacat", index=False)
        removed.to_excel(w, sheet_name="Titik_Dihapus", index=False)
        summ.to_excel(w, sheet_name="Kapabilitas", index=False)
        df.to_excel(w, sheet_name="Data_Asli", index=False)
    return buf.getvalue()


def load_data(file, bsb_ka, bsa_ka, bsb_cc, bsa_cc, d_start, d_end):
    if file is None:
        raise ValueError("Silakan upload file terlebih dahulu.")
    if bsb_ka >= bsa_ka:
        raise ValueError("BSB kadar air harus lebih kecil dari BSA.")
    if bsb_cc >= bsa_cc:
        raise ValueError("BSB jumlah cacat harus lebih kecil dari BSA.")
    if d_start > d_end:
        raise ValueError("Tanggal mulai harus sebelum tanggal akhir.")
    raw = pd.read_excel(file)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    miss = [c for c in COLS if c not in raw.columns]
    if miss:
        raise ValueError(f"Kolom tidak ditemukan: {miss}. Gunakan template.")
    raw = raw[COLS].copy()
    raw["tanggal"] = pd.to_datetime(raw["tanggal"], errors="coerce")
    for c in ["no", "kadar_air", "jumlah_cacat"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna()
    if ((raw["kadar_air"] < 0) | (raw["kadar_air"] > 100) | (raw["jumlah_cacat"] < 0)).any():
        raise ValueError("Terdapat nilai tidak valid (kadar air di luar 0-100 atau cacat negatif).")
    raw = raw[(raw["tanggal"].dt.date >= d_start) & (raw["tanggal"].dt.date <= d_end)]
    raw = raw.sort_values("tanggal").reset_index(drop=True)
    if len(raw) < MIN_N:
        raise ValueError(f"Data pada periode terpilih kurang dari {MIN_N} observasi.")
    return raw


def page_analisis():
    left, center, right = st.columns([3, 7, 2], gap="medium")

    with left:
        with st.container(key="panel_left"):
            with st.expander("Parameter dan data", expanded=True):
                st.markdown('<div class="input-label">Kadar air (%)</div>', unsafe_allow_html=True)
                a, b = st.columns(2)
                bsa_ka = a.number_input("BSA", value=15.0, step=0.1, key="in_bsa_ka")
                bsb_ka = b.number_input("BSB", value=10.0, step=0.1, key="in_bsb_ka")
                st.markdown('<div class="input-label">Jumlah cacat (gram)</div>', unsafe_allow_html=True)
                a, b = st.columns(2)
                bsa_cc = a.number_input("BSA", value=60.0, step=1.0, key="in_bsa_cc")
                bsb_cc = b.number_input("BSB", value=0.0, step=1.0, key="in_bsb_cc")
                berat = st.number_input("Berat sampel uji (gram)", value=300.0, step=10.0)
                periode = st.date_input("Periode", value=(pd.to_datetime("2025-10-01").date(), pd.to_datetime("2026-06-30").date()))
                file = st.file_uploader("Upload file (Excel)", type=["xlsx"])
                st.markdown('<div class="small-muted">Format file: header harus <b>no, tanggal, kadar_air, jumlah_cacat</b>.<br>'
                            '<i>Gunakan template agar lebih mudah.</i></div>', unsafe_allow_html=True)
                st.download_button("Download Template", make_template(), "template_data.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   width="stretch", key="tpl")
                update = st.button("Update", type="primary", width="stretch")
                export_slot = st.empty()

    if update:
        st.session_state["ready"] = False
        try:
            if len(periode) != 2:
                raise ValueError("Pilih tanggal mulai dan tanggal akhir pada Periode.")
            raw = load_data(file, bsb_ka, bsa_ka, bsb_cc, bsa_cc, periode[0], periode[1])
            st.session_state.update(ready=True, df=raw, bsb_ka=bsb_ka, bsa_ka=bsa_ka,
                                    bsb_cc=bsb_cc, bsa_cc=bsa_cc, berat=berat)
        except Exception as e:
            st.error(str(e))

    ready = st.session_state.get("ready", False)
    if ready:
        S = st.session_state
        df, bsb_ka, bsa_ka, berat = S["df"], S["bsb_ka"], S["bsa_ka"], S["berat"]
        bsb_cc, bsa_cc = S["bsb_cc"], S["bsa_cc"]
        A_by = {"Kadar Air": analyze(df, "kadar_air", bsa_ka, bsb_ka, S.get("tfp_kadar_air", True)),
                "Jumlah Cacat": analyze(df, "jumlah_cacat", bsa_cc, bsb_cc, S.get("tfp_jumlah_cacat", True))}
        spec_by = {"Kadar Air": (bsa_ka, bsb_ka), "Jumlah Cacat": (bsa_cc, bsb_cc)}
        export_slot.download_button("Export I-MR to Excel",
                                    build_export(df, A_by["Kadar Air"], A_by["Jumlah Cacat"],
                                                 (spec_by["Kadar Air"], spec_by["Jumlah Cacat"])),
                                    "hasil_imr.xlsx",
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    width="stretch", key="export")

    with center:
        with st.container(key="panel_center"):
            if not ready:
                st.markdown('<div class="card-title">Peta Kendali I-MR</div>', unsafe_allow_html=True)
                st.info("Isi parameter di panel kiri, unggah file data, lalu klik Update.")
            else:
                var = st.radio("Variabel yang dianalisis", list(VARS), horizontal=True, key="var")
                col, label = VARS[var]
                center_panel(A_by[var], label)

    with right:
        with st.container(key="panel_right"):
            if not ready:
                st.markdown('<div class="card-title">Indeks Kapabilitas</div>', unsafe_allow_html=True)
                st.caption("Hasil Cp dan Cpk akan tampil setelah data diproses.")
            else:
                right_panel(A_by[var], col)

    if ready:
        A, (bsa, bsb) = A_by[var], spec_by[var]
        with st.container(key="panel_explain"):
            st.markdown(f'<div class="card-title">Penjelasan Hasil: {var}</div>', unsafe_allow_html=True)
            panel_capability_explain(A, col, label, bsa, bsb)
        st.write("")
        t1, t2, t3 = st.tabs(["Normalitas", "Cacat (%)", "Data"])
        with t1:
            tab_normal(A, col, label)
        with t2:
            tab_cacat(df, bsb_ka, bsa_ka, bsb_cc, bsa_cc, berat)
        with t3:
            tab_data(df, A)


# ------------------------------------------------------------ main
def main():
    global _cnt
    _cnt = itertools.count()
    st.set_page_config(page_title="Kapabilitas Proses", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    page = st.session_state.get("page", "Beranda")

    with st.container(key="navbar"):
        c1, c2, c3 = st.columns([7, 1.2, 1.2])
        c1.markdown(f'<div class="brand">{cup(22)}{APP_TITLE}</div>', unsafe_allow_html=True)
        c2.button("Beranda", key="nav_home", width="stretch", on_click=goto, args=("Beranda",),
                  type="primary" if page == "Beranda" else "secondary")
        c3.button("Analisis", key="nav_analisis", width="stretch", on_click=goto, args=("Analisis",),
                  type="primary" if page == "Analisis" else "secondary")

    page_beranda() if page == "Beranda" else page_analisis()


main()
