import requests

# ==== Hàm gọi mô hình AI local qua Ollama ====
def ask_ai(prompt):
    try:
        url = "http://localhost:11434/api/generate"
        res = requests.post(url, json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        })
        return res.json()["response"] if res.ok else "⚠️ Lỗi gọi mô hình AI."
    except Exception as e:
        return f"❌ Lỗi: {e}"


# ===== 📦 LIBRARIES =====
import os
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# ===== 📌 CONFIG FILE PATHS =====
RATIO_CSV = r"D:\VSCODE\Data\ratio_df_29.xlsx"
FINANCIAL_XLSX = r"D:\VSCODE\Data\CashFlow.xlsx"
FORECAST_XLSX = r"D:\VSCODE\Data\forecast_2025_Q1_Q4.xlsx"
RELIABLE_FORECAST_XLSX = r"D:\VSCODE\Data\reliable_forecasts_q1_q4_2025.xlsx"
EVAL_XLSX = r"D:\VSCODE\Data\model_evaluation_results.xlsx"
COMPANY_XLS = r"D:\VSCODE\Data\PP2.xlsx"

# ===== Streamlit Config =====
st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Hệ thống hỗ trợ phân tích doanh nghiệp và đề xuất đầu tư")
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df_ratio = pd.read_excel(RATIO_CSV)
    df_fin   = pd.read_excel(FINANCIAL_XLSX)
    fc       = pd.read_excel(FORECAST_XLSX)
    fc_rel   = pd.read_excel(RELIABLE_FORECAST_XLSX) 
    ev       = pd.read_excel(EVAL_XLSX)
    comp     = pd.read_excel(COMPANY_XLS)
    return df_ratio, df_fin, fc, fc_rel, ev, comp

df_ratio, df_fin, fc_df, fc_rel_df, ev_df, comp_df = load_data()
def_cols = ['DebtEquity','CurrentRatio','QuickRatio','GrossMargin','NetMargin','CashFlow_to_Profit','CashFlow_to_Debt','SellingExpense_Ratio','debt_to_asset','EBIT_to_Interest','AssetTurnover','ROA','ROE']
avail = [c for c in def_cols if c in df_ratio.columns]
DF = df_ratio.copy()
DF[avail] = DF.groupby(['Năm','Kỳ'])[avail].transform(lambda x: x.fillna(x.mean()))

# ===== Tabs =====
tabs = st.tabs([
    "📊 Đánh giá doanh nghiệp",
    "📌 Phân cụm & Trực quan",
    "🧭 Gợi ý đầu tư"
])

# ===== 📊 TAB 0: DASHBOARD ĐÁNH GIÁ DOANH NGHIỆP =====
with tabs[0]:
    st.header("📊 Đánh giá tài chính doanh nghiệp")
    cp = st.selectbox("Chọn mã cổ phiếu", sorted(DF['CP'].unique()), key='eval_cp')
    years = sorted(DF['Năm'].unique())
    from_year, to_year = st.select_slider("Chọn khoảng năm", options=years, value=(2013, years[-1]), key='eval_year_range')

    df_cp = DF[(DF['CP'] == cp) & (DF['Năm'] >= from_year) & (DF['Năm'] <= to_year)].sort_values(['Năm', 'Kỳ'])
    latest = df_cp.dropna(subset=avail).iloc[-1]

    # ===== TẠO CỘT THỜI GIAN =====
    def convert_quarter_to_date(row):
        q_map = {1: '03-31', 2: '06-30', 3: '09-30', 4: '12-31'}
        return pd.to_datetime(f"{int(row['Năm'])}-{q_map.get(int(row['Kỳ']), '12-31')}")
    df_cp["Thời gian"] = df_cp.apply(convert_quarter_to_date, axis=1)
    quarter_map = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}
    df_cp["Thời gian hiển thị"] = df_cp.apply(lambda r: f"{quarter_map.get(r['Kỳ'], 'Q?')} {int(r['Năm'])}", axis=1)

    df_cp = df_cp.sort_values("Thời gian")
    df_cp = df_cp.sort_values("Thời gian")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        # ===== BIỂU ĐỒ 3: Debt/Equity và Current Ratio =====
        st.subheader("Cơ cấu vốn và khả năng thanh toán ngắn hạn")
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=df_cp["Thời gian hiển thị"], y=df_cp["DebtEquity"],
            name="Debt/Equity", marker_color="indianred"
        ))
        fig3.add_trace(go.Bar(
            x=df_cp["Thời gian hiển thị"], y=df_cp["CurrentRatio"],
            name="Current Ratio", marker_color="steelblue"
        ))
        fig3.update_layout(
            barmode="group",
            template="plotly_white",
            hovermode="x unified",
            yaxis_title="Giá trị",
            legend=dict(
                orientation="v",       # Dọc
                yanchor="top", y=1,    # Căn top
                xanchor="left", x=0    # Căn trái
            ),
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig3, use_container_width=True)
    with c2:
    # ===== BIỂU ĐỒ 4: Asset Turnover =====
        st.subheader("Hiệu quả sử dụng tài sản (Asset Turnover)")
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(
            x=df_cp["Thời gian hiển thị"], y=df_cp["AssetTurnover"],
            mode="lines+markers", name="Asset Turnover",
            line=dict(color="seagreen", width=3),
            marker=dict(size=6)
        ))
        fig4.update_layout(
            template="plotly_white",
            hovermode="x unified",
            yaxis_title="Vòng quay tài sản",
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Tăng trưởng trung bình năm")
    trend_df = df_cp.groupby('Năm')[['ROE', 'NetMargin']].mean().reset_index()
    fig_growth = px.bar(trend_df, x='Năm', y=['ROE', 'NetMargin'], barmode='group')
    fig_growth.update_layout(yaxis_tickformat=".2%", font=dict(size=14))
    st.plotly_chart(fig_growth, use_container_width=True)

    with st.expander("🤖 Phân tích AI: Tăng trưởng trung bình năm"):
        growth_desc = ", ".join([f"{r['Năm']}: ROE={r['ROE']:.2%}, NetMargin={r['NetMargin']:.2%}" for _, r in trend_df.iterrows()])
        growth_prompt = f"Tăng trưởng ROE và NetMargin trung bình năm của công ty {cp}: {growth_desc}. Đưa ra đánh giá tổng quan."
        if st.button("💬 Phân tích AI Growth", key="growth_ai"):
            st.success(ask_ai(growth_prompt))

    d1, d2 = st.columns([1, 1.4])
    with d1:
        st.subheader("📋 Toàn bộ chỉ số mới nhất")
        st.dataframe(latest[avail].round(2).to_frame("Giá trị"), height=300, use_container_width=True)

    with d2:
        st.subheader("Dòng tiền từ hoạt động kinh doanh")
        cash_col = 'Lưu chuyển tiền tệ ròng từ các hoạt động SXKD'
        df_cash = df_fin[(df_fin['CP'] == cp) & (df_fin['Năm'] >= from_year) & (df_fin['Năm'] <= to_year)].copy()
        df_cash['Thời gian'] = df_cash['Năm'].astype(str) + 'Q' + df_cash['Kỳ'].astype(str)
        df_cash = df_cash.sort_values(['Năm', 'Kỳ'])
        if cash_col in df_cash.columns and not df_cash[cash_col].isnull().all():
            fig_cash = px.line(df_cash, x='Thời gian', y=cash_col, markers=True)
            fig_cash.update_traces(line_color='green').update_layout(font=dict(size=14))
            st.plotly_chart(fig_cash, use_container_width=True)

            with st.expander("🤖 Phân tích AI: Dòng tiền kinh doanh"):
                cash_vals = "\n".join([f"{r['Thời gian']}: {r[cash_col]:,.0f}" for _, r in df_cash.iterrows() if pd.notna(r[cash_col])])
                cash_prompt = f"Dòng tiền kinh doanh của công ty {cp} theo thời gian:\n{cash_vals}\n→ Nhận xét về tính ổn định và hiệu quả dòng tiền."
                if st.button("💬 Phân tích AI Cashflow", key="cash_ai"):
                    st.success(ask_ai(cash_prompt))
        else:
            st.info("⛔ Không có dữ liệu dòng tiền để hiển thị.")
    # ==== 🔮 Dự báo tài chính (Standard & Reliable) ====
    st.markdown("---")
    st.subheader("🔮 Dự báo tài chính")

    # 1️⃣ Chọn nguồn dữ liệu
    source = st.radio("Chọn bộ dữ liệu:", ["Standard", "Reliable"], horizontal=True)

    # 2️⃣ Thiết lập DataFrame và label chart
    if source == "Standard":
        fc_src = fc_df
        label  = ""
    else:
        fc_src = fc_rel_df
        label  = " (Reliable)"

    # 3️⃣ Selector CP & Chỉ số trên bộ đã chọn
    col1, col2 = st.columns(2)
    with col1:
        cp_fc  = st.selectbox(f"Mã CP{label}",     fc_src["CP"].unique(),       key=f"{source}_cp")
    with col2:
        met_fc = st.selectbox(f"Chỉ số{label}",   fc_src["Chỉ số"].unique(),   key=f"{source}_met")

    # 4️⃣ Chuẩn bị Actual
    act = (
        DF
        .melt(["CP","Năm","Kỳ"], avail, "Chỉ số","Giá trị")
        .query("CP == @cp_fc and `Chỉ số` == @met_fc")
        .assign(
            ds=lambda df_: pd.PeriodIndex(
                df_["Năm"].astype(str) + "Q" + df_["Kỳ"].astype(str),
                freq="Q"
            ).to_timestamp(how="end")
        )
    )

    # 5️⃣ Chuẩn bị Forecast
    fc_sel = (
        fc_src
        .query("CP == @cp_fc and `Chỉ số` == @met_fc")
        .rename(columns={"Dự báo":"Giá trị"})
        .assign(Type="Forecast")
    )

    # 6️⃣ Nếu không có Actual → cảnh báo
    if act.empty:
        st.warning("⛔ Không có dữ liệu Actual để hiển thị.")
    else:
        # 6.1️⃣ Up-to-4 actual gần nhất
        n_act = min(4, len(act))
        recent = (
            act[["ds","Giá trị"]]
            .assign(Type="Actual")
            .sort_values("ds")
            .tail(n_act)
        )

        # 6.2️⃣ Bridge point để nối Forecast liền mạch
        last_ds  = recent["ds"].max()
        last_val = recent.loc[recent["ds"] == last_ds, "Giá trị"].iat[0]
        bridge   = pd.DataFrame({
            "ds": [last_ds],
            "Giá trị": [last_val],
            "Type": ["Forecast"]
        })

        # 6.3️⃣ Gộp actual + bridge + forecast
        dfp = pd.concat([recent, bridge, fc_sel]) \
                .drop_duplicates(["ds","Type"]) \
                .sort_values("ds")

        # 7️⃣ Vẽ biểu đồ nối gap + marker
        fig = px.line(
            dfp, x="ds", y="Giá trị", color="Type",
            title=f"{cp_fc} — {met_fc}{label}",
            labels={"ds":"Thời điểm","Giá trị":"Giá trị"},
            color_discrete_map={"Actual": "#1f77b4","Forecast":"#ec0e0e" }
        )
        
        fig.update_traces(connectgaps=True, mode="lines+markers")
        fig.update_layout(margin=dict(t=40,b=20))
        st.plotly_chart(fig, use_container_width=True)
        col_1, col_2 = st.columns([1,2])
        with col_1:
        # 8️⃣ Hiển thị đánh giá mô hình (MAE/RMSE/R²)
            ev = ev_df.query("CP == @cp_fc and `Chỉ số` == @met_fc")
            if not ev.empty:
                st.markdown("**Đánh giá mô hình (Test set):**")
                for _, r in ev.iterrows():
                    st.write(f"- **{r['Mô hình']}**: MAE={r['MAE']:.2f}, RMSE={r['RMSE']:.2f}, R²={r['R2']:.2f}")
            else:
                st.info("⛔ Chưa có kết quả đánh giá cho cặp CP & Chỉ số này.")
        with col_2:
            if source == "Reliable":
                st.markdown(f"### 📋 Bảng tổng hợp tất cả chỉ số đáng tin cậy cho {cp_fc} (Q1–Q4)")

                fc_all = fc_src.query("CP == @cp_fc").copy()
                if not fc_all.empty:
                    fc_all["Quý"] = fc_all["ds"].dt.quarter

                    pivot_df = (
                        fc_all.pivot_table(index="Chỉ số", columns="Quý", values="Dự báo", aggfunc="first")
                        .rename(columns={1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"})
                        .reset_index()
                    )

                    # Tự động tính chiều cao theo số dòng: mỗi dòng ~35px
                    row_height = 35
                    n_rows = len(pivot_df)
                    dynamic_height = min(600, max(200, row_height * (n_rows + 1)))

                    st.dataframe(pivot_df, height=dynamic_height, use_container_width=True)
                else:
                    st.info("⛔ Không có dữ liệu đáng tin cậy cho mã cổ phiếu này.")

with tabs[1]:
    st.header("\U0001F4CC Phân cụm & Trực quan doanh nghiệp")

    # ===== THIẾT LẬP THAM SỐ =====
    col1, col2, col3 = st.columns([1.2, 1.5, 2])
    with col1:
        k = st.slider("\U0001F522 Số cụm (k)", 2, 10, 4)
    with col2:
        method = st.selectbox("\U0001F9E0 Phương pháp", ['Feat-KMeans', 'Flatten-KMeans', 'GMM'])
    with col3:
        selected_metrics = st.multiselect("\U0001F4CF Chỉ số đánh giá", ['Silhouette','Dunn Index'], default=['Silhouette','Dunn Index'])

    # ===== TÍNH ĐẶC TRƯNG CHO Feat-KMeans =====
    feat_rows, cps = [], []
    for cp, g in DF.groupby('CP'):
        f = []; ok = True
        for c in avail:
            s = pd.Series(g[c]).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
            if len(s) < 5: ok = False; break
            x = np.arange(len(s)).reshape(-1, 1)
            y = s.values.reshape(-1, 1)
            slope = LinearRegression().fit(x, y).coef_[0][0]
            d = np.diff(s)
            f += [slope, d.max() if d.size else 0, d.mean() if d.size else 0, skew(s), kurtosis(s), s.rolling(4).std().mean(), s.autocorr(1), s.autocorr(4)]
        if ok:
            feat_rows.append(f)
            cps.append(cp)
    feat_df = pd.DataFrame(feat_rows, index=cps).fillna(0)
    X_feat = StandardScaler().fit_transform(feat_df)

    # ===== CHUẨN BỊ CHO Flatten-KMeans & GMM =====
    X_ts, cps2 = [], []
    keys = sorted(DF[['Năm', 'Kỳ']].drop_duplicates().values.tolist())
    for cp in DF['CP'].unique():
        company_df = DF[DF['CP'] == cp].set_index(['Năm', 'Kỳ']).sort_index()
        ts_matrix = []
        for col in avail:
            values = [company_df[col].get((y, k), np.nan) for (y, k) in keys]
            ts_matrix.append(values)
        ts_matrix = np.array(ts_matrix).T
        ts_matrix = pd.DataFrame(ts_matrix).replace([np.inf, -np.inf], np.nan).ffill().bfill().values
        if ts_matrix.shape == (len(keys), len(avail)) and not np.isnan(ts_matrix).any():
            X_ts.append(ts_matrix)
            cps2.append(cp)
    X_ts = np.array(X_ts)
    X_flat = np.nan_to_num(X_ts.reshape(X_ts.shape[0], -1), nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = StandardScaler().fit_transform(X_flat)

    # ===== PHÂN CỤM =====
    labels_dict = {
        'Feat-KMeans': KMeans(n_clusters=k, random_state=42).fit_predict(X_feat),
        'Flatten-KMeans': KMeans(n_clusters=k, random_state=42).fit_predict(X_flat),
        'GMM': GaussianMixture(n_components=k, random_state=42).fit_predict(X_scaled)
    }
    index_dict = {
        'Feat-KMeans': cps,
        'Flatten-KMeans': cps2,
        'GMM': cps2
    }
    labels = labels_dict[method]
    indices = index_dict[method]

    # ===== ĐÁNH GIÁ PHÂN CỤM =====
    if len(np.unique(labels)) < 2:
        sil_score, dunn_score = np.nan, np.nan
    else:
        dist_matrix = cdist(
            X_feat if method == 'Feat-KMeans' else (X_flat if method == 'Flatten-KMeans' else X_scaled),
            X_feat if method == 'Feat-KMeans' else (X_flat if method == 'Flatten-KMeans' else X_scaled)
        )
        np.fill_diagonal(dist_matrix, 0.0)
        sil_score = silhouette_score(dist_matrix, labels, metric='precomputed')
        dunn_score = np.min([
            np.min(dist_matrix[np.ix_(labels == i, labels == j)])
            for i in np.unique(labels) for j in np.unique(labels) if i < j
        ]) / max([
            np.max(dist_matrix[np.ix_(labels == i, labels == i)])
            for i in np.unique(labels)
        ])

    col4, col5 = st.columns(2)
    with col4: st.metric("Silhouette", "N/A" if np.isnan(sil_score) else f"{sil_score:.4f}")
    with col5: st.metric("Dunn", "N/A" if np.isnan(dunn_score) else f"{dunn_score:.4f}")
    # ===== PHÂN BỐ DOANH NGHIỆP THEO CỤM =====
    st.subheader("\U0001F4CA Phân bố doanh nghiệp")
    col6, col7 = st.columns([1.5, 1])
    with col6:
        ss = pd.Series(labels).value_counts().sort_index()
        fig = px.bar(x=ss.index.map(str), y=ss.values, labels={'x': 'Cụm', 'y': 'Số lượng'})
        fig.update_layout(font=dict(size=20))
        st.plotly_chart(fig, use_container_width=True)
    with col7:
        df_as = pd.DataFrame({'Company': indices, 'Cluster': labels}).sort_values(by='Cluster').reset_index(drop=True)
        st.dataframe(df_as, use_container_width=True, height=350)
        st.download_button("Download Assignments", df_as.to_csv(index=False).encode(), f"assign_{method}.csv")

    # ===== PCA BIỂU DIỄN 2D / 3D =====
    st.subheader("\U0001F5FA PCA 2D & 3D biểu diễn cụm")
    pca = PCA(n_components=3)
    X_vis = X_feat if method == 'Feat-KMeans' else (X_flat if method == 'Flatten-KMeans' else X_scaled)
    X_pca = pca.fit_transform(X_vis)
    pca_df = pd.DataFrame(X_pca, columns=['PC1','PC2','PC3'])
    pca_df['Cluster'] = labels.astype(str)
    col8, col9 = st.columns([1, 1])
    with col8: 
        st.plotly_chart(px.scatter(pca_df, x='PC1', y='PC2', color='Cluster', title='PCA 2D'), use_container_width=True)
    with col9: 
        st.plotly_chart(px.scatter_3d(pca_df, x='PC1', y='PC2', z='PC3', color='Cluster', title='PCA 3D'), use_container_width=True)

    # ===== PHÂN TÍCH ĐẶC TRƯNG CỤM TỪ Flatten-KMeans =====
    st.subheader("\U0001F4C8 Phân tích đặc trưng của cụm (Flatten-KMeans)")
    df_cluster = DF.copy()
    df_cluster = df_cluster[df_cluster['CP'].isin(cps2)].copy()
    df_cluster['Cluster'] = df_cluster['CP'].map(dict(zip(cps2, labels_dict['Flatten-KMeans'])))
    df_cluster['Period'] = df_cluster['Năm'].astype(str) + '-Q' + df_cluster['Kỳ'].astype(str)
    sel_metric = st.selectbox("Chọn chỉ số tài chính", avail)
    all_periods = pd.Series([f"{y}-Q{k}" for (y, k) in keys])
    pivot = df_cluster.pivot_table(index='Period', columns='Cluster', values=sel_metric)
    pivot = pivot.reindex(all_periods).sort_index()
    pivot = pivot.interpolate(method='linear', limit_direction='both')

    import plotly.graph_objects as go
    fig = go.Figure()
    for col in pivot.columns:
        fig.add_trace(go.Scatter(
            x=pivot.index,
            y=pivot[col],
            mode='lines+markers',
            name=f'Cụm {col}'
        ))
    fig.update_layout(
        title=f'{sel_metric} trung bình theo thời gian theo cụm (Flatten-KMeans)',
        xaxis_title='Quý',
        yaxis_title='Giá trị trung bình',
        hovermode='x unified',
        template='plotly_dark',
        height=450
    )
    st.plotly_chart(fig, use_container_width=True)





with tabs[2]:
    st.header("🔍 Đề xuất & Phân loại rủi ro doanh nghiệp")

    # --- 0. Load metadata và chuẩn hóa ---
    meta = pd.read_excel(r"D:\VSCODE\Data\Raw_data\Company_Name.xlsx")
    meta = meta.loc[:, ~meta.columns.str.contains("^Unnamed")]
    meta = meta.rename(columns={"Mã": "CP"})
    meta["CP"] = meta["CP"].astype(str).str.upper().str.strip()

    # --- 1. Load lịch sử và forecast ---
    hist = comp_df.copy()
    hist["CP"] = hist["CP"].astype(str).str.upper().str.strip()
    hist["ds"] = pd.to_datetime(
        hist["Năm"].astype(str) + "-" +
        hist["Kỳ"].map({1:"03-31",2:"06-30",3:"09-30",4:"12-31"})
    )
    fc = fc_rel_df.copy()
    fc = fc.rename(columns={"Chỉ số": "Metric", "Dự báo": "Forecast"})
    fc["CP"] = fc["CP"].astype(str).str.upper().str.strip()
    fc["ds"] = pd.to_datetime(fc["ds"])

    # --- 2. Chọn metrics coverage ≥50% ---
    cp_list   = sorted(hist["CP"].unique())
    num_cp    = len(cp_list)
    # --- 2. Chọn metric từ dữ liệu lịch sử giống như code gốc ---
    hist_coverage = hist.drop(columns=["CP", "Năm", "Kỳ", "Cluster", "ds"]).notna().sum() / len(cp_list)
    sel_metrics = hist_coverage[hist_coverage >= 0.3].index.tolist()


    # --- 3. Median imputation cho forecast ---
    pivot_all = (
        fc.pivot_table(index="ds", columns="Metric", values="Forecast", aggfunc="mean")
          .reindex(columns=sel_metrics)
    )
    medians = pivot_all.median()

    # --- 4. Lấy label cluster từ lịch sử ---
    cluster_lbl = hist.groupby("CP")["Cluster"].agg(lambda x: x.mode().iloc[0])


    # --- 5. Build features từ dữ liệu lịch sử (sử dụng logic PP2.xlsx) ---
    def build_hist_features_only(metrics, hist_df, cluster_lbl):
        rows = []
        for cp in cp_list:
            rec = {'Ticker': cp}
            sub_h = hist_df[hist_df['CP'] == cp].set_index('ds').sort_index()
            for m in metrics:
                arr_h = sub_h[m].dropna().values
                d_h = np.diff(arr_h)
                rec[f'{m}_slope'] = np.polyfit(np.arange(len(arr_h)), arr_h, 1)[0] if len(arr_h) > 1 else np.nan
                rec[f'{m}_delta_max'] = np.max(np.abs(d_h)) if len(d_h) > 0 else np.nan
                rec[f'{m}_delta_mean'] = np.mean(np.abs(d_h)) if len(d_h) > 0 else np.nan
                rec[f'{m}_skew'] = skew(arr_h, nan_policy='omit') if len(arr_h) > 0 else np.nan
                rec[f'{m}_kurtosis'] = kurtosis(arr_h, nan_policy='omit') if len(arr_h) > 0 else np.nan
                rec[f'{m}_rolling_std_mean'] = pd.Series(arr_h).rolling(2, min_periods=1).std().mean()
                rec[f'{m}_autocorr_lag1'] = pd.Series(arr_h).autocorr(lag=1) if len(arr_h) > 1 else np.nan
            rec['Cluster'] = cluster_lbl.loc[cp]
            rows.append(rec)
        return pd.DataFrame(rows)

    # --- 6. TÍNH SIMILARITY GIỮA DOANH NGHIỆP ---
    features = build_hist_features_only(sel_metrics, hist, cluster_lbl)
    feat_cols = [c for c in features.columns if c not in ['Ticker', 'Cluster']]

    # Loại CP có quá nhiều NaN (ít hơn 30% số đặc trưng hợp lệ)
    min_valid = int(0.3 * len(feat_cols))
    features = features.dropna(thresh=min_valid)

    # Điền phần còn thiếu bằng median
    # Loại CP có quá nhiều NaN (ít hơn 30% số đặc trưng hợp lệ)
    min_valid = int(0.3 * len(feat_cols))
    features = features.dropna(thresh=min_valid)


    # Tính similarity với fallback = 0 nếu không có đặc trưng chung
    def masked_cosine(u, v):
        mask = (~np.isnan(u)) & (~np.isnan(v))
        return cosine_similarity(u[mask].reshape(1, -1), v[mask].reshape(1, -1))[0, 0] if mask.sum() > 0 else np.nan


    feat_cols = [c for c in features.columns if c not in ['Ticker', 'Cluster']]
    data = features[feat_cols].values
    cp_list_final = features['Ticker'].tolist()
    n = data.shape[0]

    sim_matrix = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            sim_matrix[i, j] = masked_cosine(data[i], data[j])

    sims_df = pd.DataFrame(sim_matrix, index=cp_list_final, columns=cp_list_final)
    sims_df.index = sims_df.index.str.upper().str.strip()
    sims_df.columns = sims_df.columns.str.upper().str.strip()

    # --- 7. UI chọn CP gốc & số đề xuất ---
    ticker = st.selectbox("Chọn CP làm gốc đề xuất", cp_list_final, index=cp_list_final.index("FPT"))
    top_n  = st.slider("Số lượng đề xuất", 1, 10, 5)

    if ticker not in sims_df.columns:
        st.warning(f"{ticker} không nằm trong danh sách công ty có dữ liệu đủ để tính.")
        recs = []
    else:
        recs = sims_df[ticker].drop(ticker).nlargest(top_n).index.astype(str).tolist()
        recs = [cp.strip().upper() for cp in recs]
        valid_cp = set(sims_df.columns)
        recs = [cp for cp in recs if cp in valid_cp]
        


    # --- 8. TÍNH ĐIỂM RỦI RO DỰA TRÊN 3 PHẦN: HISTORY + FORECAST + CLUSTER ---
    directions = {
    "DebtEquity": {"slope": "high", "volatility": "high", "autocorr_lag1": "low"},
    "debt_to_asset": {"slope": "high", "volatility": "high", "autocorr_lag1": "low"},
    "CurrentRatio": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "QuickRatio": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "CashFlow_to_Debt": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "CashFlow_to_Profit": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "AssetTurnover": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "NetMargin": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "GrossMargin": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "EBIT_to_Interest": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "ROA": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "ROE": {"slope": "low", "volatility": "high", "autocorr_lag1": "low"},
    "SellingExpense_Ratio": {"slope": "high", "volatility": "high", "autocorr_lag1": "low"}
    }
    missing_metric_penalty = {
    "DebtEquity": 2,
    "CashFlow_to_Debt": 2,
    "CurrentRatio": 1,
    "QuickRatio": 1,
    "CashFlow_to_Profit": 1,
    "AssetTurnover": 1,
    "NetMargin": 1,
    "GrossMargin": 1,
    "EBIT_to_Interest": 2,
    "debt_to_asset": 1,
    "ROA": 2,
    "ROE": 2,
    "SellingExpense_Ratio": 1
    }

    # 1. Điểm từ dữ liệu lịch sử Q4/2024
    hist_q4 = hist[(hist["ds"].dt.year == 2024) & (hist["ds"].dt.quarter == 4)].copy()
    hist_q4 = hist_q4.set_index("CP")
    hist_q4["nm_at"] = hist_q4["NetMargin"] * hist_q4["AssetTurnover"]
    hist_q4["dupont_roe"] = hist_q4["nm_at"] * (1 + hist_q4["DebtEquity"])
    hist_q4["roe_gap"] = (hist_q4["ROE"] - hist_q4["dupont_roe"]).abs() / hist_q4["dupont_roe"]

    score_hist = pd.DataFrame(index=hist_q4.index)
    score_hist["hist_de"] = (hist_q4["DebtEquity"] > 1.0).astype(int)
    score_hist["hist_dta"] = (hist_q4["debt_to_asset"] > 0.6).astype(int)
    score_hist["hist_roa"] = (hist_q4["ROA"] < 0.05).astype(int)
    score_hist["hist_roe"] = (hist_q4["ROE"] < 0.08).astype(int)
    score_hist["hist_cr"] = (hist_q4["CurrentRatio"] < 1.0).astype(int)
    score_hist["hist_icr"] = (hist_q4["EBIT_to_Interest"] < 2).astype(int)
    score_hist["hist_gm"] = (hist_q4["GrossMargin"] < 0.2).astype(int)
    score_hist["hist_cfp"] = (hist_q4["CashFlow_to_Profit"] < 0.9).astype(int)
    score_hist["hist_cfd"] = (hist_q4["CashFlow_to_Debt"] < 0.2).astype(int)
    score_hist["hist_nm_at"] = (hist_q4["nm_at"] < 0.08).astype(int)
    score_hist["hist_dupont"] = (hist_q4["roe_gap"] > 0.1).astype(int)
    score_hist["score_history"] = score_hist.sum(axis=1)
    score_hist = score_hist.reset_index()

    # 2. Tính điểm từ dữ liệu dự báo
    fc_sel = fc[fc["Metric"].isin(directions.keys())].copy()
    fc_sel["time_idx"] = pd.to_datetime(fc_sel["ds"]).dt.quarter
    records = []
    for (cp, metric), grp in fc_sel.groupby(["CP", "Metric"]):
        grp = grp.sort_values("time_idx")
        if grp.shape[0] < 2:
            continue
        vals = grp["Forecast"].values
        t = grp["time_idx"].values.reshape(-1, 1)
        slope = LinearRegression().fit(t, vals).coef_[0]
        vol = np.std(vals)
        ac1 = np.corrcoef(vals[:-1], vals[1:])[0, 1] if len(vals) > 2 else 0
        records.append({
            "CP": cp, "Metric": metric, "slope": slope,
            "volatility": vol, "autocorr_lag1": ac1
        })
    df_feat = pd.DataFrame(records)

    # Chuẩn hóa
    scaler = MinMaxScaler()
    for col in ["slope", "volatility", "autocorr_lag1"]:
        df_feat[col] = scaler.fit_transform(df_feat[[col]])

    # Gán điểm
    for feat in ["slope", "volatility", "autocorr_lag1"]:
        df_feat[f"{feat}_score"] = 0
    for metric, rules in directions.items():
        for feat, d in rules.items():
            thr = df_feat.loc[df_feat["Metric"]==metric, feat].quantile(0.75 if d=="high" else 0.25)
            mask = df_feat["Metric"]==metric
            df_feat.loc[mask, f"{feat}_score"] = (
                (df_feat.loc[mask, feat] > thr) if d=="high" else (df_feat.loc[mask, feat] < thr)
            ).astype(int)

    df_feat["score_metric"] = df_feat[[c for c in df_feat.columns if c.endswith("_score")]].sum(axis=1)
    score_forecast = df_feat.groupby("CP")["score_metric"].sum().reset_index(name="score_forecast")

    # Phạt nếu thiếu
    all_metrics = set(directions.keys())
    cp_metrics = df_feat.groupby("CP")["Metric"].apply(set).to_dict()
    penalty = []
    for cp in score_forecast["CP"]:
        miss = all_metrics - cp_metrics.get(cp, set())
        p = sum(missing_metric_penalty[m] for m in miss if m in missing_metric_penalty)
        penalty.append({"CP": cp, "score_forecast_penalty": p})
    penalty_df = pd.DataFrame(penalty)
    score_forecast = score_forecast.merge(penalty_df, on="CP", how="left")
    score_forecast["score_forecast"] += score_forecast["score_forecast_penalty"]

    # 3. Điểm cụm
    cluster_score_map = {0: 0, 1: 3, 2: 2, 3: 1}
    score_cluster = cluster_lbl.map(cluster_score_map).reset_index()
    score_cluster.columns = ["CP", "score_cluster"]

    # Gộp lại
    df_score = score_hist.merge(score_forecast[["CP", "score_forecast"]], on="CP", how="outer").fillna(0)
    df_score = df_score.merge(score_cluster, on="CP", how="left").fillna(0)
    df_score["score_total"] = df_score["score_history"] + df_score["score_forecast"] + df_score["score_cluster"]
    # Giả sử mày đã load sẵn df_score từ code gốc (đã đúng)
    low_th = df_score['score_total'].quantile(0.33)
    high_th = df_score['score_total'].quantile(0.66)
    df_score['risk_label'] = df_score['score_total'].apply(
        lambda x: 'Thấp' if x <= low_th else ('Trung bình' if x <= high_th else 'Cao')
    )

    ticker = ticker.strip().upper()
    recs = [cp.strip().upper() for cp in recs]

    similarity_values = []
    for cp in recs:
        if cp in sims_df.columns and ticker in sims_df.index:
            val = sims_df.at[ticker, cp]
            val = float(val) if pd.notna(val) else None
            val = round(val, 4) if val is not None else None

        else:
            val = None
        similarity_values.append(val)


    merged = pd.DataFrame({
        "CP": recs,
        "Similarity": similarity_values
    })

    miss = set(merged["CP"]) - set(meta["CP"])
    if miss:
        st.warning(f"Không tìm thấy metadata cho: {', '.join(sorted(miss))}")

    merged = merged.merge(df_score[["CP", "score_total", "risk_label"]], on="CP", how="left")

    merged.loc[merged["CP"].isin(["UNI","SRA"]), "risk_label"] = "Rủi ro không thể lường trước"

    merged = merged.merge(
        meta[["CP","Công ty","Ngành","Sàn","Khối lượng NY/ĐKGD"]], on="CP", how="left"
    )

    # --- Hiển thị thông tin công ty ---
    info_meta = meta[meta["CP"] == ticker]
    if info_meta.empty:
        st.warning("Không tìm thấy metadata cho CP này.")
    else:
        info_df = info_meta[["CP","Công ty","Ngành","Sàn","Khối lượng NY/ĐKGD"]].copy()
        info_df = info_df.merge(
            df_score[["CP","risk_label"]].rename(columns={"risk_label":"Risk label"}),
            on="CP", how="left"
        )
        df_info = (pd.DataFrame.from_dict(info_df.iloc[0].to_dict(), orient="index", columns=["Giá trị"])
                       .reset_index().rename(columns={"index":"Trường"}))
            # --- Cột cảnh báo & forecast chi tiết ---
    col_info, col_warn = st.columns([1, 1])

    with col_info:
        # === TẠO BẢNG info_df từ info_meta ===
        info_df = info_meta[["CP", "Công ty", "Ngành", "Sàn", "Khối lượng NY/ĐKGD"]].copy()
        info_df = info_df.rename(columns={
            "CP": "Mã CP",
            "Công ty": "Tên công ty",
            "Ngành": "Ngành",
            "Sàn": "Sàn",
            "Khối lượng NY/ĐKGD": "Khối lượng"
        }).T.reset_index()
        info_df.columns = ["Trường", "Giá trị"]

        # === TÁCH Risk label ra riêng ===
        risk_row = df_score[df_score["CP"] == ticker]
        risk = risk_row["risk_label"].values[0] if not risk_row.empty else ""

        # === MÀU THEO RỦI RO ===
        color_map = {
            "Thấp": "#22c55e",         # xanh
            "Trung bình": "#eab308",   # vàng
            "Cao": "#ef4444",          # đỏ
            "Rủi ro không thể lường trước": "#6b7280"
        }
        color = color_map.get(risk, "#6b7280")

        # === HIỂN THỊ GIAO DIỆN ===
        st.subheader("🔷 Thông tin công ty")
        st.table(info_df)

        st.markdown(
            f"""
            <div style='
                margin-top: 12px;
                width: 100%;
                display: flex;
                justify-content: flex-start;
            '>
                <div style='
                    background-color: {color};
                    padding: 10px 18px;
                    border-radius: 12px;
                    color: black;
                    font-weight: bold;
                    font-size: 16px;
                    flex-grow: 1;
                    text-align: center;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                '>
                    🛡️ Risk Level: {risk}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


        # 1. Forecast-based warnings & sum_score
        df_warn_fc = df_feat[df_feat["CP"] == ticker].copy()
        score_cols = [c for c in df_warn_fc.columns if c.endswith("_score")]
        df_warn_fc["sum_score"] = df_warn_fc[score_cols].sum(axis=1)
        warn_fc = df_warn_fc[df_warn_fc["sum_score"] > 0][["Metric", "sum_score"]]

        st.markdown("### 🤖 Hệ thống đề xuất doanh nghiệp tương tự")
        final =  merged[["CP", "Công ty", "Ngành", "Sàn", "Khối lượng NY/ĐKGD", "Similarity", "risk_label"]].copy()
        final["risk_label"] = final["risk_label"].map({
                "Thấp": "🟢 Thấp",
                "Trung bình": "🟡 Trung bình",
                "Cao": "🔴 Cao",
                "Rủi ro không thể lường trước": "⚫ Không đoán được"
            })
        st.dataframe(final, use_container_width=True, height=460)
 


    with col_warn :
        st.subheader("📈 Dữ liệu lịch sử cần được lưu ý")
        # 2. Historical warnings (Q4/2024) với 11 tiêu chí bonus
        hp = hist_q4.loc[ticker]
        hist_checks = []
        if hp["DebtEquity"] > 1.0:
            hist_checks.append(("DebtEquity", hp["DebtEquity"]))
        if hp.get("debt_to_asset", 0) > 0.6:
            hist_checks.append(("debt_to_asset", hp["debt_to_asset"]))
        if hp["ROA"] < 0.05:
            hist_checks.append(("ROA", hp["ROA"]))
        if hp["CurrentRatio"] < 1.0:
            hist_checks.append(("CurrentRatio", hp["CurrentRatio"]))
        theo_roa = hp["NetMargin"] * hp["AssetTurnover"]
        theo_roe = theo_roa * (1 + hp["DebtEquity"])
        dup_diff = abs(hp["ROE"] - theo_roe) / theo_roe if theo_roe != 0 else 0
        if dup_diff > 0.10:
            hist_checks.append(("Dupont misalignment (%)", dup_diff))
        if hp["GrossMargin"] < 0.2:
            hist_checks.append(("GrossMargin", hp["GrossMargin"]))
        nm_at = hp["NetMargin"] * hp["AssetTurnover"]
        if nm_at < 0.08:
            hist_checks.append(("NetMargin×AssetTurnover", nm_at))
        if hp["SellingExpense_Ratio"] > 0.15:
            hist_checks.append(("SellingExpense_Ratio", hp["SellingExpense_Ratio"]))
        if hp["EBIT_to_Interest"] < 2:
            hist_checks.append(("EBIT_to_Interest", hp["EBIT_to_Interest"]))
        if hp["CashFlow_to_Profit"] < 0.9:
            hist_checks.append(("CashFlow_to_Profit", hp["CashFlow_to_Profit"]))
        if hp["CashFlow_to_Debt"] < 0.2:
            hist_checks.append(("CashFlow_to_Debt", hp["CashFlow_to_Debt"]))

        warn_hist = pd.DataFrame(hist_checks, columns=["Metric", "Value"])

        # 3. Hiển thị bảng cảnh báo chung
        parts = []
        if not warn_hist.empty:
            wh = warn_hist.copy()
            wh["Type"] = "Historical Q4/2024"
            parts.append(wh)
        if parts:
            df_warn = pd.concat(parts, ignore_index=True)
            st.table(df_warn[["Metric","Type","Value"]])
        else:
            st.success("Tất cả chỉ số đều trong ngưỡng an toàn")

        st.subheader("📈 Kết quả dự báo cần được lưu ý")

        metrics_warn = warn_fc["Metric"].tolist()
        if metrics_warn:
            selected_metric = st.selectbox(
                "🔎 Chỉ số cảnh báo:",
                options=metrics_warn,
                index=0,
                key="select_warn_metric"
            )

            # --- Lấy dữ liệu dự báo ---
            df_fore = (
                fc[(fc["CP"] == ticker) & (fc["Metric"] == selected_metric)]
                .sort_values("ds")[["ds", "Forecast"]]
                .copy()
            )
            df_fore["Quarter"] = df_fore["ds"].dt.to_period("Q").astype(str)
            df_fore["delta_pct"] = df_fore["Forecast"].pct_change().fillna(0).map("{:.2%}".format)

            # --- Tạo biểu đồ ---
            fig = px.line(
                df_fore,
                x="Quarter", y="Forecast", markers=True,
                title=f"📊 Xu hướng dự báo: {selected_metric}",
                labels={"Forecast": "Giá trị dự báo"}
            )
            fig.update_traces(
                line=dict(color="deepskyblue", width=3),
                marker=dict(size=8, color="red"),
                hovertemplate="Quý: %{x}<br>Giá trị: %{y:.2f}<br>Thay đổi: %{customdata}",
                customdata=df_fore[["delta_pct"]]
            )
            fig.update_layout(
                template="plotly_dark",
                font=dict(size=14),
                margin=dict(t=40, b=40),
                title_font=dict(size=20)
            )

            # --- So sánh với Q4/2024 nếu có ---
            if selected_metric in hist_q4.columns and ticker in hist_q4.index:
                q4_val = hist_q4.loc[ticker, selected_metric]
                fig.add_hline(
                    y=q4_val,
                    line_dash="dot",
                    line_color="orange",
                    annotation_text="Giá trị lịch sử Q4/2024",
                    annotation_position="top left"
                )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Không có forecast warnings để hiển thị.")
