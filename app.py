import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ==============================================================================
# 1. KONFIGURASI HALAMAN & EDITORIAL SCIENTIFIC THEME (CLEAN & MATURE PALETTE)
# ==============================================================================
st.set_page_config(
    page_title="Peramalan Curah Hujan Surabaya — SARIMAX",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Header Utama: Solid Deep Navy dengan Aksen Garis Terracotta & Sky */
    .top-header {
        background-color: #1D3557;
        padding: 24px 28px;
        border-radius: 10px;
        border-left: 6px solid #E07A5F;
        margin-bottom: 1.35rem;
    }
    .top-header .eyebrow {
        color: #93C5FD;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-bottom: 4px;
    }
    .top-header h1 {
        color: #FFFFFF !important;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.015em;
    }
    .top-header p {
        color: #CBD5E1 !important;
        font-size: 0.88rem;
        margin: 0 0 14px 0;
    }
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }
    .meta-tag {
        background-color: #274775;
        color: #F1F5F9;
        padding: 4px 11px;
        border-radius: 5px;
        font-size: 0.76rem;
        font-weight: 500;
        border: 1px solid #3B5F94;
    }

    /* Kartu KPI: Permukaan Putih Kertas dengan Aksen Warna Terkurasi */
    .stat-card {
        background-color: #FFFFFF;
        border: 1px solid #DDD8CE;
        border-radius: 8px;
        padding: 15px 18px;
    }
    .stat-card.navy  { border-top: 3.5px solid #1D3557; }
    .stat-card.sage  { border-top: 3.5px solid #2F855A; }
    .stat-card.ochre { border-top: 3.5px solid #C05621; }
    .stat-card.plum  { border-top: 3.5px solid #553C9A; }

    .stat-label {
        font-size: 0.73rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .stat-value {
        font-size: 1.36rem;
        font-weight: 700;
        color: #1A202C;
        margin-bottom: 4px;
        font-variant-numeric: tabular-nums;
    }
    .stat-note {
        font-size: 0.78rem;
        color: #4A5568;
    }

    /* Kotak Panduan Tahapan Perhitungan */
    .method-note {
        background-color: #FFFFFF;
        border: 1px solid #DDD8CE;
        border-left: 4px solid #1D3557;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 14px;
        color: #2D3748;
        font-size: 0.88rem;
        line-height: 1.55;
    }

    /* Penataan Panel Kontrol Sidebar dengan Variasi Warna Blok yang Terstruktur */
    .sb-title {
        background-color: #1D3557;
        color: #FFFFFF;
        padding: 11px 14px;
        border-radius: 7px;
        font-weight: 700;
        font-size: 0.92rem;
        letter-spacing: 0.02em;
        margin-bottom: 12px;
    }
    .sb-group-1 {
        background-color: #E3E9F2;
        border-left: 4px solid #1D3557;
        color: #1D3557;
        padding: 6px 10px;
        border-radius: 4px;
        font-size: 0.79rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 8px 0 6px 0;
    }
    .sb-group-2 {
        background-color: #DFECE6;
        border-left: 4px solid #2F855A;
        color: #22543D;
        padding: 6px 10px;
        border-radius: 4px;
        font-size: 0.79rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 12px 0 6px 0;
    }
    .sb-group-3 {
        background-color: #F4E7DC;
        border-left: 4px solid #C05621;
        color: #7B341E;
        padding: 6px 10px;
        border-radius: 4px;
        font-size: 0.79rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 12px 0 6px 0;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. DATASET DEFAULT SURABAYA (2021-2025) & PARSER UPLOAD OPSIONAL
# ==============================================================================
@st.cache_data
def load_default_data():
    raw_data = [
        (2021, 1, 463.64, 89.87, 25.22, 2.14), (2021, 2, 503.54, 91.15, 25.02, 2.88),
        (2021, 3, 317.96, 87.72, 25.50, 1.80), (2021, 4, 101.51, 84.58, 25.92, 2.06),
        (2021, 5, 56.02, 83.01, 26.43, 2.12),  (2021, 6, 136.23, 81.71, 26.27, 1.94),
        (2021, 7, 9.31, 74.93, 25.80, 2.71),   (2021, 8, 8.96, 64.80, 27.89, 3.05),
        (2021, 9, 72.57, 65.39, 28.13, 3.02),  (2021, 10, 35.91, 63.55, 28.97, 2.14),
        (2021, 11, 308.93, 80.09, 26.73, 1.72),(2021, 12, 427.71, 86.18, 25.98, 1.85),
        (2022, 1, 321.27, 87.92, 25.41, 2.34), (2022, 2, 307.89, 88.74, 25.33, 2.27),
        (2022, 3, 347.24, 87.89, 25.89, 1.72), (2022, 4, 163.74, 84.62, 26.32, 1.46),
        (2022, 5, 267.71, 87.32, 26.19, 1.92), (2022, 6, 149.72, 86.07, 25.49, 2.00),
        (2022, 7, 82.95, 84.68, 24.87, 2.52),  (2022, 8, 22.76, 76.80, 26.06, 2.54),
        (2022, 9, 84.79, 65.52, 28.28, 2.45),  (2022, 10, 244.71, 82.14, 26.26, 1.95),
        (2022, 11, 297.09, 86.38, 25.83, 1.62),(2022, 12, 232.21, 86.29, 25.80, 2.19),
        (2023, 1, 314.89, 86.93, 25.40, 2.28), (2023, 2, 486.24, 90.45, 24.97, 2.91),
        (2023, 3, 204.25, 86.50, 25.76, 1.69), (2023, 4, 284.23, 85.99, 26.14, 1.67),
        (2023, 5, 60.94, 84.59, 25.78, 2.22),  (2023, 6, 12.01, 79.37, 26.25, 2.14),
        (2023, 7, 54.15, 73.70, 26.09, 2.70),  (2023, 8, 1.64, 60.95, 27.60, 3.04),
        (2023, 9, 0.93, 54.50, 28.77, 3.27),   (2023, 10, 1.68, 50.86, 30.82, 2.93),
        (2023, 11, 71.82, 62.41, 30.14, 1.99), (2023, 12, 886.69, 83.39, 27.13, 1.47),
        (2024, 1, 301.39, 86.83, 26.55, 2.01), (2024, 2, 407.51, 88.77, 26.45, 1.76),
        (2024, 3, 145.74, 88.33, 26.59, 2.22), (2024, 4, 276.02, 87.17, 27.06, 1.82),
        (2024, 5, 10.60, 82.79, 26.78, 2.43),  (2024, 6, 71.25, 78.54, 26.84, 2.26),
        (2024, 7, 25.74, 70.19, 26.67, 2.64),  (2024, 8, 2.59, 59.17, 28.16, 3.12),
        (2024, 9, 44.79, 59.97, 29.35, 2.43),  (2024, 10, 25.95, 56.91, 30.63, 2.48),
        (2024, 11, 199.82, 75.21, 28.36, 1.93),(2024, 12, 421.38, 87.91, 26.11, 2.29),
        (2025, 1, 436.08, 88.68, 25.69, 2.07), (2025, 2, 298.21, 89.85, 25.52, 2.42),
        (2025, 3, 328.96, 88.39, 26.02, 2.14), (2025, 4, 256.29, 84.86, 26.18, 1.56),
        (2025, 5, 316.11, 87.78, 26.18, 1.98), (2025, 6, 40.10, 85.11, 25.68, 2.40),
        (2025, 7, 24.53, 80.14, 25.36, 2.68),  (2025, 8, 35.79, 69.96, 27.06, 2.64),
        (2025, 9, 20.10, 62.71, 28.76, 2.90),  (2025, 10, 80.41, 63.98, 29.32, 2.33),
        (2025, 11, 432.94, 84.20, 26.23, 1.79),(2025, 12, 340.16, 86.11, 26.08, 1.83),
    ]
    df = pd.DataFrame(raw_data, columns=["Tahun", "Bulan", "Y", "X1", "X2", "X3"])
    df["t"] = np.arange(1, len(df) + 1)
    df["Periode"] = pd.to_datetime(
        df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2) + "-01"
    )
    return df


def parse_uploaded_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        xls = pd.ExcelFile(uploaded_file)
        df_check = pd.read_excel(xls, sheet_name=0, header=None)
        header_rows = df_check.index[
            df_check.apply(lambda r: r.astype(str).str.strip().eq("Tahun").any(), axis=1)
        ].tolist()
        if header_rows:
            h_idx = header_rows[0]
            df_raw = pd.read_excel(xls, sheet_name=0, skiprows=h_idx + 1, header=None)
            header_vals = df_check.iloc[h_idx].astype(str).str.strip().tolist()
            col_start = header_vals.index("Tahun")
            df_raw = df_raw.iloc[:, col_start:col_start + 6].copy()
            df_raw.columns = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
        else:
            df_raw = pd.read_excel(xls, sheet_name=0)

    req_cols = ["Tahun", "Bulan", "Y", "X1", "X2", "X3"]
    if not all(c in df_raw.columns for c in req_cols):
        raise ValueError("Kolom wajib tidak lengkap (harus ada: Tahun, Bulan, Y, X1, X2, X3).")

    df = df_raw[req_cols].copy()
    df["Tahun"] = df["Tahun"].ffill()
    df = df.dropna(subset=req_cols).reset_index(drop=True)
    df["Tahun"] = df["Tahun"].astype(int)
    df["Bulan"] = df["Bulan"].astype(int)
    for col in ["Y", "X1", "X2", "X3"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    df["t"] = np.arange(1, len(df) + 1)
    df["Periode"] = pd.to_datetime(
        df["Tahun"].astype(str) + "-" + df["Bulan"].astype(str).str.zfill(2) + "-01"
    )
    return df


# ==============================================================================
# 3. ENGINE KOMPUTASI SARIMAX (SESUAI TAHAPAN MANUAL)
# ==============================================================================
def uji_adf_manual(series, n_train):
    y = np.asarray(series[:n_train], dtype=float)
    dy = np.diff(y)
    dy_lag1 = dy[:-1]
    y_lag1 = y[1:-1]
    target = dy[1:]

    X_mat = np.column_stack([np.ones(len(target)), y_lag1, dy_lag1])
    beta, _, _, _ = np.linalg.lstsq(X_mat, target, rcond=None)
    resid = target - X_mat @ beta
    s2 = np.sum(resid ** 2) / (len(target) - 3)
    se_gamma = np.sqrt((s2 * np.linalg.inv(X_mat.T @ X_mat))[1, 1])
    t_stat = beta[1] / se_gamma
    return {
        "n Regresi": len(target),
        "α (Intersep)": round(beta[0], 6),
        "γ (Koef y_t-1)": round(beta[1], 6),
        "δ (Koef Δy_t-1)": round(beta[2], 6),
        "SE(γ)": round(se_gamma, 6),
        "t-Statistik ADF": round(t_stat, 6),
        "Kritis 5%": -2.93,
        "Keputusan (α=5%)": "Stasioner" if t_stat < -2.93 else "Tidak Stasioner"
    }


def hitung_acf_pacf(x, max_lag=12):
    x_mean = np.mean(x)
    denom = np.sum((x - x_mean) ** 2)
    r = np.array([1.0] + [
        np.sum((x[:-k] - x_mean) * (x[k:] - x_mean)) / denom
        for k in range(1, max_lag + 1)
    ])
    phi = np.zeros((max_lag + 1, max_lag + 1))
    pacf_vals = [1.0]
    for k in range(1, max_lag + 1):
        if k == 1:
            phi[1, 1] = r[1]
        else:
            num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
            den = 1.0 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
            phi[k, k] = num / den
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals.append(phi[k, k])
    return r[1:], np.array(pacf_vals)[1:]


def uji_ljung_box_manual(e_resid, k_params, max_lag=12):
    m = len(e_resid)
    acf_e, _ = hitung_acf_pacf(e_resid, max_lag=max_lag)
    rows = []
    q_cum = 0.0
    for k in range(1, max_lag + 1):
        rk = acf_e[k - 1]
        q_cum += (rk ** 2) / (m - k)
        q_stat = m * (m + 2) * q_cum
        df_chi = max(1, k - k_params)
        p_val = 1 - stats.chi2.cdf(q_stat, df=df_chi)
        rows.append({
            "Lag (k)": k,
            "ACF Residual (r_k)": round(rk, 6),
            "Q Ljung-Box": round(q_stat, 4),
            "df": df_chi,
            "p-value": round(p_val, 4),
            "White Noise": "Memenuhi (p > 0.05)" if p_val > 0.05 else "Tidak Memenuhi"
        })
    return pd.DataFrame(rows)


def estimasi_sarimax_css(Y_series, X_mat, p=0, d=0, q=0, P=0, D=1, Q=1, s=12):
    dY = Y_series.copy()
    dX = X_mat.copy()
    if D == 1:
        dY = dY[s:] - dY[:-s]
        dX = dX[s:] - dX[:-s]
    if d == 1:
        dY = dY[1:] - dY[:-1]
        dX = dX[1:] - dX[:-1]

    m = len(dY)
    b_init, _, _, _ = np.linalg.lstsq(dX, dY, rcond=None)

    def rekursi_galat(params):
        b1, b2, b3 = params[0], params[1], params[2]
        idx = 3
        phi = params[idx] if p == 1 else 0.0; idx += p
        theta = params[idx] if q == 1 else 0.0; idx += q
        Phi = params[idx] if P == 1 else 0.0; idx += P
        Theta = params[idx] if Q == 1 else 0.0

        u = dY - (b1 * dX[:, 0] + b2 * dX[:, 1] + b3 * dX[:, 2])
        e = np.zeros(m)
        for t in range(m):
            u_1 = u[t - 1] if t >= 1 else 0.0
            u_12 = u[t - s] if t >= s else 0.0
            u_13 = u[t - s - 1] if t >= s + 1 else 0.0
            e_1 = e[t - 1] if t >= 1 else 0.0
            e_12 = e[t - s] if t >= s else 0.0
            e_13 = e[t - s - 1] if t >= s + 1 else 0.0

            ar = phi * u_1 + Phi * u_12 - (phi * Phi) * u_13
            ma = -theta * e_1 - Theta * e_12 + (theta * Theta) * e_13
            e[t] = u[t] - ar - ma
        return e, u

    init = list(b_init) + [0.0] * (p + q + P) + ([0.5] if Q == 1 else [])
    bounds = [(None, None)] * 3 + [(-0.99, 0.99)] * (p + q + P + Q)
    opt = minimize(lambda prm: np.sum(rekursi_galat(prm)[0] ** 2), init, method="L-BFGS-B", bounds=bounds).x
    e, u = rekursi_galat(opt)
    sse = float(np.sum(e ** 2))
    sigma2 = sse / m
    k = len(opt)
    aic = m * np.log(sigma2) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(1, (m - k - 1))
    bic = m * np.log(sigma2) + k * np.log(m)

    idx = 3
    phi = opt[idx] if p == 1 else 0.0; idx += p
    theta = opt[idx] if q == 1 else 0.0; idx += q
    Phi = opt[idx] if P == 1 else 0.0; idx += P
    Theta = opt[idx] if Q == 1 else 0.0

    return {
        "beta": opt[:3], "phi": phi, "theta": theta, "Phi": Phi, "Theta": Theta,
        "SSE": sse, "n": m, "k": k, "sigma2": sigma2, "sigma": np.sqrt(sigma2),
        "AIC": aic, "AICc": aicc, "BIC": bic, "u": u, "e": e
    }


def ramal_h_bulan(Y_hist, X_hist, X_fut, model_res, horizon=12, s=12):
    b1, b2, b3 = model_res["beta"]
    phi, theta, Phi, Theta = model_res["phi"], model_res["theta"], model_res["Phi"], model_res["Theta"]
    sigma = model_res["sigma"]

    u_list = list(model_res["u"])
    e_list = list(model_res["e"])
    Y_ext = list(Y_hist)
    X_ext = list(X_hist)

    preds, lower_95, upper_95 = [], [], []
    psi_sq_cum = 0.0
    z_95 = 1.959964

    for h in range(1, horizon + 1):
        t_idx = len(Y_ext)
        dx1 = X_fut[h - 1, 0] - X_ext[t_idx - s][0]
        dx2 = X_fut[h - 1, 1] - X_ext[t_idx - s][1]
        dx3 = X_fut[h - 1, 2] - X_ext[t_idx - s][2]
        reg_part = b1 * dx1 + b2 * dx2 + b3 * dx3

        u_1 = u_list[-1]
        u_12 = u_list[-s]
        u_13 = u_list[-s - 1]
        e_1 = e_list[-1]
        e_12 = e_list[-s]
        e_13 = e_list[-s - 1]

        u_hat = (phi * u_1 + Phi * u_12 - (phi * Phi) * u_13
                 - theta * e_1 - Theta * e_12 + (theta * Theta) * e_13)
        y_hat = max(0.0, Y_ext[t_idx - s] + reg_part + u_hat)

        psi_h = 1.0 if h == 1 else (phi ** (h - 1) if phi != 0 else 0.0)
        psi_sq_cum += psi_h ** 2
        se_h = sigma * np.sqrt(psi_sq_cum)

        preds.append(y_hat)
        lower_95.append(max(0.0, y_hat - z_95 * se_h))
        upper_95.append(y_hat + z_95 * se_h)

        u_list.append(u_hat)
        e_list.append(0.0)
        Y_ext.append(y_hat)
        X_ext.append(X_fut[h - 1])

    return np.array(preds), np.array(lower_95), np.array(upper_95)


# ==============================================================================
# 4. SIDEBAR PANEL KONTROL (VARIASI WARNA SOLID TERSTRUKTUR)
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="sb-title">Panel Kontrol Pemodelan</div>', unsafe_allow_html=True)

    # Kelompok 1: Navy Slate
    st.markdown('<div class="sb-group-1">1. Sumber Data</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Unggah Dataset Lain (Opsional)",
        type=["xlsx", "csv"],
        help="Biarkan kosong untuk memakai data Surabaya 2021–2025. Kolom wajib: Tahun, Bulan, Y, X1, X2, X3"
    )

    if uploaded_file is not None:
        try:
            df = parse_uploaded_file(uploaded_file)
            dataset_info = f"File unggahan: {uploaded_file.name}"
        except Exception as e:
            st.error(f"Format tidak valid ({e}). Memakai data bawaan.")
            df = load_default_data()
            dataset_info = "Surabaya (2021–2025)"
    else:
        df = load_default_data()
        dataset_info = "Surabaya (2021–2025)"

    # Kelompok 2: Sage Green
    st.markdown('<div class="sb-group-2">2. Spesifikasi Model</div>', unsafe_allow_html=True)
    train_pct = st.slider("Proporsi Data Training (%)", 60, 90, 80, 5)
    kriteria_model = st.selectbox(
        "Kriteria Pemilihan Model",
        ["Otomatis (BIC Terkecil)", "Otomatis (AIC Terkecil)", "Atur Orde Manual"]
    )

    if kriteria_model == "Atur Orde Manual":
        c_o1, c_o2 = st.columns(2)
        with c_o1:
            p_in = st.number_input("AR (p)", 0, 1, 0)
            d_in = st.number_input("Diff (d)", 0, 1, 0)
            q_in = st.number_input("MA (q)", 0, 1, 0)
        with c_o2:
            P_in = st.number_input("SAR (P)", 0, 1, 0)
            D_in = st.number_input("SDiff (D)", 1, 1, 1)
            Q_in = st.number_input("SMA (Q)", 0, 1, 1)

    # Kelompok 3: Terracotta Ochre
    st.markdown('<div class="sb-group-3">3. Skenario Variabel X</div>', unsafe_allow_html=True)
    mode_x = st.radio(
        "Asumsi X₁, X₂, X₃ ke Depan",
        ["Rata-rata Bulanan Historis", "Ubah Angka Skenario (±)"]
    )

    hist_monthly = df.groupby("Bulan")[["X1", "X2", "X3"]].mean().reset_index()
    nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt", "Sep", "Okt", "Nov", "Des"]
    hist_monthly["Bulan"] = hist_monthly["Bulan"].apply(lambda b: nama_bulan[b - 1])

    if mode_x == "Rata-rata Bulanan Historis":
        X_fut_df = hist_monthly.round(3)
    else:
        dx1_in = st.number_input("Perubahan Kelembapan X₁ (%)", -20.0, 20.0, 0.0, 0.5, format="%.1f")
        dx2_in = st.number_input("Perubahan Suhu X₂ (°C)", -5.0, 5.0, 0.0, 0.1, format="%.1f")
        dx3_in = st.number_input("Perubahan Kec. Angin X₃ (m/s)", -2.0, 2.0, 0.0, 0.1, format="%.1f")

        X_fut_df = hist_monthly.copy()
        X_fut_df["X1"] = np.clip(X_fut_df["X1"] + dx1_in, 0, 100).round(3)
        X_fut_df["X2"] = (X_fut_df["X2"] + dx2_in).round(3)
        X_fut_df["X3"] = np.maximum(0.1, X_fut_df["X3"] + dx3_in).round(3)


# ==============================================================================
# 5. EKSEKUSI KOMPUTASI SARIMAX
# ==============================================================================
n_total = len(df)
n_train = int(round((train_pct / 100.0) * n_total))
s = 12

df["Set"] = np.where(df["t"] <= n_train, "Training", "Testing")
for col in ["Y", "X1", "X2", "X3"]:
    df[f"d12_{col}"] = df[col] - df[col].shift(s)

Y_all = df["Y"].values
X_all = df[["X1", "X2", "X3"]].values
Y_train, X_train = Y_all[:n_train], X_all[:n_train]
Y_test, X_test = Y_all[n_train:], X_all[n_train:]

kandidat_models = [
    ("SARIMAX(0,0,0)(0,1,1)12", (0, 0, 0, 0, 1, 1)),
    ("SARIMAX(1,0,0)(0,1,1)12", (1, 0, 0, 0, 1, 1)),
    ("SARIMAX(0,0,1)(0,1,1)12", (0, 0, 1, 0, 1, 1)),
    ("SARIMAX(1,0,0)(1,1,0)12", (1, 0, 0, 1, 1, 0)),
    ("SARIMAX(0,0,0)(1,1,1)12", (0, 0, 0, 1, 1, 1)),
]

rows_kand = []
fit_store = {}
for nama_m, orde in kandidat_models:
    res_m = estimasi_sarimax_css(Y_train, X_train, *orde, s=s)
    fit_store[nama_m] = (orde, res_m)
    rows_kand.append({
        "Model": nama_m,
        "k": res_m["k"],
        "β1 (X1)": round(res_m["beta"][0], 4),
        "β2 (X2)": round(res_m["beta"][1], 4),
        "β3 (X3)": round(res_m["beta"][2], 4),
        "φ": round(res_m["phi"], 4),
        "θ": round(res_m["theta"], 4),
        "Φ": round(res_m["Phi"], 4),
        "Θ": round(res_m["Theta"], 4),
        "SSE": round(res_m["SSE"], 2),
        "AIC": round(res_m["AIC"], 4),
        "BIC": round(res_m["BIC"], 4)
    })

df_seleksi = pd.DataFrame(rows_kand)
df_seleksi["Rank AIC"] = df_seleksi["AIC"].rank().astype(int)
df_seleksi["Rank BIC"] = df_seleksi["BIC"].rank().astype(int)

if kriteria_model == "Otomatis (BIC Terkecil)":
    model_aktif_nama = df_seleksi.loc[df_seleksi["BIC"].idxmin(), "Model"]
    orde_aktif, fit_train_aktif = fit_store[model_aktif_nama]
elif kriteria_model == "Otomatis (AIC Terkecil)":
    model_aktif_nama = df_seleksi.loc[df_seleksi["AIC"].idxmin(), "Model"]
    orde_aktif, fit_train_aktif = fit_store[model_aktif_nama]
else:
    orde_aktif = (int(p_in), int(d_in), int(q_in), int(P_in), int(D_in), int(Q_in))
    model_aktif_nama = f"SARIMAX({orde_aktif[0]},{orde_aktif[1]},{orde_aktif[2]})({orde_aktif[3]},{orde_aktif[4]},{orde_aktif[5]})12"
    fit_train_aktif = estimasi_sarimax_css(Y_train, X_train, *orde_aktif, s=s)

# Evaluasi Testing
n_test = len(Y_test)
pred_test, _, _ = ramal_h_bulan(Y_train, X_train, X_test, fit_train_aktif, horizon=n_test, s=s)
naive_test = Y_train[-n_test:]
err_test = Y_test - pred_test
rmse_test = np.sqrt(np.mean(err_test ** 2))
mae_test = np.mean(np.abs(err_test))
rmse_naive = np.sqrt(np.mean((Y_test - naive_test) ** 2))

# Estimasi Ulang Seluruh Data & Peramalan 12 Bulan ke Depan
fit_final = estimasi_sarimax_css(Y_all, X_all, *orde_aktif, s=s)
X_fut_arr = X_fut_df[["X1", "X2", "X3"]].values
pred_future, low_future, high_future = ramal_h_bulan(Y_all, X_all, X_fut_arr, fit_final, horizon=12, s=s)

start_future = df["Periode"].max() + pd.DateOffset(months=1)
periode_future = pd.date_range(start_future, periods=12, freq="MS")
tahun_target = periode_future[0].year


# ==============================================================================
# 6. HEADER NAVY EDITORIAL & KARTU RINGKASAN METRIK
# ==============================================================================
st.markdown(f"""
<div class="top-header">
    <div class="eyebrow">Analisis Deret Waktu Multivariat · Metode SARIMAX</div>
    <h1>Peramalan Curah Hujan Kota Surabaya</h1>
    <p>Pemodelan musiman dengan variabel eksogen Kelembapan Udara (X₁), Temperatur Udara (X₂), dan Kecepatan Angin (X₃)</p>
    <div class="meta-strip">
        <span class="meta-tag">Dataset: {dataset_info}</span>
        <span class="meta-tag">Observasi: {n_total} Bulan ({n_train} Training / {n_test} Testing)</span>
        <span class="meta-tag">Model Aktif: {model_aktif_nama}</span>
    </div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="stat-card navy">
        <div class="stat-label">Model Terpilih</div>
        <div class="stat-value">{model_aktif_nama}</div>
        <div class="stat-note">BIC: {fit_train_aktif['BIC']:.2f} · AIC: {fit_train_aktif['AIC']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    selisih_rmse = rmse_test - rmse_naive
    st.markdown(f"""
    <div class="stat-card sage">
        <div class="stat-label">RMSE Data Testing</div>
        <div class="stat-value">{rmse_test:.2f} mm</div>
        <div class="stat-note">{selisih_rmse:+.2f} mm vs Seasonal Naive</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="stat-card plum">
        <div class="stat-label">MAE Data Testing</div>
        <div class="stat-value">{mae_test:.2f} mm</div>
        <div class="stat-note">Evaluasi pada {n_test} bulan data uji</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    idx_max = int(np.argmax(pred_future))
    st.markdown(f"""
    <div class="stat-card ochre">
        <div class="stat-label">Proyeksi Total {tahun_target}</div>
        <div class="stat-value">{np.sum(pred_future):,.1f} mm</div>
        <div class="stat-note">Puncak: {X_fut_df['Bulan'].iloc[idx_max]} ({pred_future[idx_max]:.1f} mm)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# ==============================================================================
# 7. TABS TAHAPAN PERHITUNGAN METODE SARIMAX (TAHAP 1 - TAHAP 6)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Tahap 1 · Eksplorasi & Uji ADF",
    "Tahap 2 · Differencing & ACF/PACF",
    "Tahap 3 · Estimasi & Seleksi Model",
    "Tahap 4 · Diagnostik Residual",
    "Tahap 5 · Evaluasi Testing",
    f"Tahap 6 · Peramalan {tahun_target}"
])

# --- TAHAP 1 ---
with tab1:
    st.markdown("""
    <div class="method-note">
        <strong>Tahap 1 — Eksplorasi Data, Matriks Korelasi, dan Uji Stasioneritas ADF:</strong><br>
        Mengamati pola deret waktu curah hujan (<em>Y</em>) bersama tiga variabel eksogen (<em>X₁, X₂, X₃</em>) serta menguji stasioneritas pada data training
        melalui persamaan regresi <code>Δyₜ = α + γ·yₜ₋₁ + δ·Δyₜ₋₁ + εₜ</code> (Nilai Kritis MacKinnon 5% = <strong>-2.93</strong>).
    </div>
    """, unsafe_allow_html=True)

    fig_exp = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Curah Hujan Y (mm)",
            "Kelembapan Udara X₁ (%)",
            "Temperatur Udara X₂ (°C)",
            "Kecepatan Angin X₃ (m/s)"
        ),
        vertical_spacing=0.14
    )
    fig_exp.add_trace(go.Scatter(x=df["Periode"], y=df["Y"], name="Y (mm)", line=dict(color="#1D3557", width=2)), row=1, col=1)
    fig_exp.add_trace(go.Scatter(x=df["Periode"], y=df["X1"], name="X1 (%)", line=dict(color="#2F855A", width=2)), row=1, col=2)
    fig_exp.add_trace(go.Scatter(x=df["Periode"], y=df["X2"], name="X2 (°C)", line=dict(color="#C05621", width=2)), row=2, col=1)
    fig_exp.add_trace(go.Scatter(x=df["Periode"], y=df["X3"], name="X3 (m/s)", line=dict(color="#553C9A", width=2)), row=2, col=2)
    fig_exp.update_layout(height=410, margin=dict(l=15, r=15, t=35, b=15), showlegend=False, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_exp, use_container_width=True)

    st.subheader("1A. Hasil Uji Stasioneritas Augmented Dickey-Fuller (ADF) — Data Training")
    df_adf = pd.DataFrame({v: uji_adf_manual(df[v], n_train) for v in ["Y", "X1", "X2", "X3"]}).T
    st.dataframe(df_adf, use_container_width=True)

    col_e1, col_e2, col_e3 = st.columns([1.0, 1.0, 1.5])
    with col_e1:
        st.markdown("**1B. Statistik Deskriptif**")
        st.dataframe(df[["Y", "X1", "X2", "X3"]].describe().round(2), use_container_width=True)
    with col_e2:
        st.markdown("**1C. Matriks Korelasi Pearson**")
        corr_mat = df[["Y", "X1", "X2", "X3"]].corr().round(3)
        fig_corr = px.imshow(
            corr_mat, text_auto=True,
            color_continuous_scale=[[0.0, "#C05621"], [0.5, "#F8F7F4"], [1.0, "#1D3557"]],
            zmin=-1, zmax=1
        )
        fig_corr.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_corr, use_container_width=True)
    with col_e3:
        st.markdown("**1D. Tabel Dataset & Set Pembagian**")
        st.dataframe(df[["t", "Tahun", "Bulan", "Y", "X1", "X2", "X3", "Set"]], use_container_width=True, hide_index=True, height=280)

# --- TAHAP 2 ---
with tab2:
    st.markdown("""
    <div class="method-note">
        <strong>Tahap 2 — Differencing Musiman (Δ₁₂) dan Identifikasi Orde (ACF / PACF):</strong><br>
        Menghilangkan pola musiman tahunan (<em>s</em> = 12) dengan selisih musiman <code>Δ₁₂Zₜ = Zₜ − Zₜ₋₁₂</code>, lalu menghitung
        Autocorrelation Function (ACF) dan Partial Autocorrelation Function (PACF Durbin-Levinson) pada data training ter-differencing.
    </div>
    """, unsafe_allow_html=True)

    d12_Y_train = df.loc[df["Set"] == "Training", "d12_Y"].dropna().values
    acf_vals, pacf_vals = hitung_acf_pacf(d12_Y_train, max_lag=12)
    batas = 1.959964 / np.sqrt(len(d12_Y_train))

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        fig_acf = px.bar(x=list(range(1, 13)), y=acf_vals, labels={"x": "Lag (k)", "y": "ACF"}, title="Korelogram ACF Δ₁₂Y (Training)", color_discrete_sequence=["#1D3557"])
        fig_acf.add_hline(y=batas, line_dash="dash", line_color="#C05621")
        fig_acf.add_hline(y=-batas, line_dash="dash", line_color="#C05621")
        fig_acf.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_acf, use_container_width=True)
    with c_p2:
        fig_pacf = px.bar(x=list(range(1, 13)), y=pacf_vals, labels={"x": "Lag (k)", "y": "PACF"}, title="Korelogram PACF Δ₁₂Y (Training)", color_discrete_sequence=["#2F855A"])
        fig_pacf.add_hline(y=batas, line_dash="dash", line_color="#C05621")
        fig_pacf.add_hline(y=-batas, line_dash="dash", line_color="#C05621")
        fig_pacf.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_pacf, use_container_width=True)

    col_d1, col_d2 = st.columns([1.1, 1.4])
    with col_d1:
        st.markdown("**Tabel Nilai ACF & PACF per Lag**")
        df_acf_tbl = pd.DataFrame({
            "Lag (k)": np.arange(1, 13),
            "ACF Δ12Y": np.round(acf_vals, 6),
            "PACF Δ12Y": np.round(pacf_vals, 6),
            "Batas ±95%": [f"±{batas:.4f}"] * 12
        })
        st.dataframe(df_acf_tbl, use_container_width=True, hide_index=True, height=320)
    with col_d2:
        st.markdown("**Data Hasil Differencing Musiman (Δ₁₂)**")
        st.dataframe(
            df[["t", "Tahun", "Bulan", "d12_Y", "d12_X1", "d12_X2", "d12_X3", "Set"]].dropna(),
            use_container_width=True, hide_index=True, height=320
        )

# --- TAHAP 3 ---
with tab3:
    st.markdown("""
    <div class="method-note">
        <strong>Tahap 3 — Estimasi Parameter (OLS Awal & Optimasi CSS) serta Seleksi Model:</strong><br>
        Tahap 3A mengestimasi nilai awal koefisien variabel eksogen (β₁, β₂, β₃) melalui regresi OLS tanpa konstanta.
        Tahap 3B mengestimasi 5 kandidat model SARIMAX menggunakan Conditional Sum of Squares (CSS) dan membandingkan nilai AIC serta BIC.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("3A. Estimasi Awal Regresi OLS (Tanpa Konstanta, Data Δ₁₂)")
    train_diff = df.loc[df["Set"] == "Training"].iloc[s:].copy()
    y_ols = train_diff["d12_Y"].values
    X_ols = train_diff[["d12_X1", "d12_X2", "d12_X3"]].values
    beta_ols, _, _, _ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
    resid_ols = y_ols - X_ols @ beta_ols
    dof_ols = len(y_ols) - 3
    s2_ols = np.sum(resid_ols ** 2) / dof_ols
    se_ols = np.sqrt(np.diag(s2_ols * np.linalg.inv(X_ols.T @ X_ols)))
    t_ols = beta_ols / se_ols
    p_ols = 2 * (1 - stats.t.cdf(np.abs(t_ols), df=dof_ols))

    df_ols = pd.DataFrame({
        "Variabel": ["X1 Kelembapan (%)", "X2 Suhu (°C)", "X3 Kec. Angin (m/s)"],
        "Koefisien OLS (β)": np.round(beta_ols, 6),
        "Standard Error": np.round(se_ols, 6),
        "t-hitung": np.round(t_ols, 6),
        "p-value": np.round(p_ols, 6)
    })
    st.dataframe(df_ols, use_container_width=True, hide_index=True)

    st.subheader("3B. Perbandingan 5 Kandidat Model SARIMAX (Metode CSS)")
    st.dataframe(df_seleksi, use_container_width=True, hide_index=True)

# --- TAHAP 4 ---
with tab4:
    st.markdown("""
    <div class="method-note">
        <strong>Tahap 4 — Uji Diagnostik Residual Model Terpilih (White Noise & Normalitas):</strong><br>
        Memverifikasi kelayakan model melalui uji autokorelasi sisaan <strong>Ljung-Box Q</strong> (memenuhi syarat white noise jika p-value &gt; 0.05)
        dan uji kenormalan residual <strong>Jarque-Bera</strong>.
    </div>
    """, unsafe_allow_html=True)

    e_train = fit_train_aktif["e"]
    k_ar_ma = orde_aktif[0] + orde_aktif[2] + orde_aktif[3] + orde_aktif[5]
    df_lb = uji_ljung_box_manual(e_train, k_params=k_ar_ma, max_lag=12)

    jb_stat, jb_pval = stats.jarque_bera(e_train)
    c_diag1, c_diag2, c_diag3 = st.columns(3)
    c_diag1.metric("Statistik Ljung-Box (Lag 12)", f"{df_lb.iloc[-1]['Q Ljung-Box']:.4f}", f"p-value: {df_lb.iloc[-1]['p-value']:.4f}")
    c_diag2.metric("Statistik Jarque-Bera", f"{jb_stat:.4f}", f"p-value: {jb_pval:.4f}")
    c_diag3.metric("Simpangan Baku Galat (σ)", f"{fit_train_aktif['sigma']:.4f} mm", f"SSE: {fit_train_aktif['SSE']:.2f}")

    st.dataframe(df_lb, use_container_width=True, hide_index=True)

# --- TAHAP 5 ---
with tab5:
    st.markdown("""
    <div class="method-note">
        <strong>Tahap 5 — Evaluasi Akurasi Out-of-Sample pada Data Testing:</strong><br>
        Mengukur kinerja ramalan pada data uji menggunakan metrik <strong>RMSE</strong> dan <strong>MAE</strong>, serta membandingkannya terhadap
        <em>Seasonal Naive</em> (<code>Ŷₜ = Yₜ₋₁₂</code>).
    </div>
    """, unsafe_allow_html=True)

    df_eval = pd.DataFrame({
        "Periode": df.loc[df["Set"] == "Testing", "Periode"].dt.strftime("%Y-%m").values,
        "Y Aktual (mm)": np.round(Y_test, 2),
        "Y Prediksi (mm)": np.round(pred_test, 2),
        "Error (mm)": np.round(err_test, 2),
        "|Error| (mm)": np.round(np.abs(err_test), 2),
        "Seasonal Naive (mm)": np.round(naive_test, 2)
    })

    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=Y_test, mode="lines+markers", name="Data Aktual", line=dict(color="#1D3557", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=pred_test, mode="lines+markers", name=f"Prediksi {model_aktif_nama}", line=dict(color="#2F855A", width=2.5)))
    fig_ev.add_trace(go.Scatter(x=df_eval["Periode"], y=naive_test, mode="lines", name="Seasonal Naive", line=dict(color="#C05621", dash="dot", width=2)))
    fig_ev.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), hovermode="x unified", yaxis_title="Curah Hujan (mm)", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_ev, use_container_width=True)
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

# --- TAHAP 6 ---
with tab6:
    b1, b2, b3 = fit_final["beta"]
    st.markdown(f"""
    <div class="method-note">
        <strong>Tahap 6 — Estimasi Ulang ({n_total} Data) & Peramalan Final 12 Bulan ke Depan ({tahun_target}):</strong><br>
        <code>Ŷₜ = Yₜ₋₁₂ + ({b1:.4f})·Δ₁₂X₁ₜ + ({b2:.4f})·Δ₁₂X₂ₜ + ({b3:.4f})·Δ₁₂X₃ₜ + ûₜ</code>
        &nbsp;|&nbsp; <strong>Θ (SMA₁₂)</strong> = {fit_final['Theta']:.4f} &nbsp;|&nbsp; <strong>σ</strong> = {fit_final['sigma']:.2f} mm
    </div>
    """, unsafe_allow_html=True)

    df_fc = pd.DataFrame({
        "t": np.arange(n_total + 1, n_total + 13),
        "Periode": periode_future.strftime("%Y-%m"),
        "Bulan": X_fut_df["Bulan"].values,
        "X1 Kelembapan (%)": np.round(X_fut_arr[:, 0], 3),
        "X2 Suhu (°C)": np.round(X_fut_arr[:, 1], 3),
        "X3 Angin (m/s)": np.round(X_fut_arr[:, 2], 3),
        "Ramalan Y (mm)": np.round(pred_future, 2),
        "Batas Bawah 95%": np.round(low_future, 2),
        "Batas Atas 95%": np.round(high_future, 2)
    })

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=df["Periode"], y=df["Y"], mode="lines+markers",
        name="Data Historis", line=dict(color="#1D3557", width=2.2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=periode_future, y=pred_future, mode="lines+markers",
        name=f"Peramalan {tahun_target}", line=dict(color="#C05621", width=2.8, dash="dash")
    ))
    fig_fc.add_trace(go.Scatter(
        x=list(periode_future) + list(periode_future[::-1]),
        y=list(high_future) + list(low_future[::-1]),
        fill="toself", fillcolor="rgba(192, 86, 33, 0.13)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Selang Kepercayaan 95%"
    ))
    fig_fc.update_layout(
        title=f"Historis & Proyeksi Curah Hujan Kota Surabaya ({tahun_target})",
        height=390, margin=dict(l=20, r=20, t=42, b=20),
        hovermode="x unified", yaxis_title="Curah Hujan (mm)", xaxis_title="Periode",
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF"
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    col_f1, col_f2 = st.columns([2.3, 1])
    with col_f1:
        st.markdown(f"**Tabel Hasil Peramalan 12 Bulan ({tahun_target})**")
        st.dataframe(df_fc, use_container_width=True, hide_index=True)
    with col_f2:
        st.markdown("**Parameter Model Final**")
        df_coef = pd.DataFrame({
            "Parameter": ["β₁ (Kelembapan)", "β₂ (Suhu)", "β₃ (Kec. Angin)", "φ (AR)", "θ (MA)", "Φ (SAR)", "Θ (SMA)", "SSE", "σ Galat"],
            "Nilai": [
                f"{b1:.6f}", f"{b2:.6f}", f"{b3:.6f}",
                f"{fit_final['phi']:.6f}", f"{fit_final['theta']:.6f}",
                f"{fit_final['Phi']:.6f}", f"{fit_final['Theta']:.6f}",
                f"{fit_final['SSE']:.2f}", f"{fit_final['sigma']:.4f}"
            ]
        })
        st.dataframe(df_coef, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh Hasil Peramalan (CSV)",
            data=df_fc.to_csv(index=False).encode("utf-8"),
            file_name=f"Peramalan_SARIMAX_Surabaya_{tahun_target}.csv",
            mime="text/csv",
            use_container_width=True
        )
