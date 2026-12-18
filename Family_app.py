import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import xml.etree.ElementTree as ET
from datetime import datetime

st.set_page_config(page_title="家族投資戰情室", page_icon="🛡️", layout="wide")

# ==========================================
# 🔒 簡易家族密碼鎖（可自行修改下方密碼）
# ==========================================
FAMILY_PASSWORD = st.secrets.get("FAMILY_PASSWORD", "8888") if hasattr(st, "secrets") else "8888"

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🛡️ 家族投資戰情室")
    st.info("此為家族專屬研究面板，請輸入密碼解鎖。")
    pwd = st.text_input("請輸入存取密碼：", type="password")
    if st.button("🔓 登入系統"):
        if pwd == FAMILY_PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("❌ 密碼錯誤，請重新輸入。")
    st.stop()


# ==========================================
# 共用資料抓取函式 (內建快取，加速載入)
# ==========================================
@st.cache_data(ttl=1800)
def fetch_macro_data(period="1y"):
    symbols = {
        "tnx": "^TNX",
        "dxy": "DX-Y.NYB",
        "copper": "HG=F",
        "gold": "GC=F",
        "hyg": "HYG",
        "ief": "IEF",
        "sp500": "^GSPC",
        "sox": "^SOX",
    }
    series_dict = {}
    for key, sym in symbols.items():
        try:
            hist = yf.Ticker(sym).history(period=period)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                s = hist["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                series_dict[key] = s
        except Exception:
            pass

    if not series_dict:
        return pd.DataFrame()

    df = pd.DataFrame(series_dict).sort_index().ffill()
    return df.dropna(subset=["tnx", "sp500"])


def calc_macro_index(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["score_rate"] = np.clip((5.0 - data["tnx"]) / 1.0, 0.0, 1.0) * 25.0

    data["dxy_ma60"] = data["dxy"].rolling(60, min_periods=20).mean()
    dxy_lvl = np.clip((107.0 - data["dxy"]) / 7.0, 0.0, 1.0) * 15.0
    dxy_trd = np.where(data["dxy"] < data["dxy_ma60"], 10.0, 0.0)
    data["score_liquidity"] = dxy_lvl + dxy_trd

    data["cg_ratio"] = data["copper"] / data["gold"].replace(0, np.nan)
    data["cg_ma60"] = data["cg_ratio"].rolling(60, min_periods=20).mean()
    score_cg = np.clip(((data["cg_ratio"] / data["cg_ma60"]) - 1.0 + 0.05) / 0.05, 0.0, 1.0) * 12.5

    data["credit_ratio"] = data["hyg"] / data["ief"].replace(0, np.nan)
    data["credit_ma60"] = data["credit_ratio"].rolling(60, min_periods=20).mean()
    score_cr = np.clip(((data["credit_ratio"] / data["credit_ma60"]) - 1.0 + 0.03) / 0.03, 0.0, 1.0) * 12.5
    data["score_credit"] = score_cg + score_cr

    data["sp500_ma200"] = data["sp500"].rolling(200, min_periods=60).mean()
    score_sp = np.clip(((data["sp500"] / data["sp500_ma200"]) - 1.0 + 0.05) / 0.05, 0.0, 1.0) * 15.0
    data["sox_ma200"] = data["sox"].rolling(200, min_periods=60).mean()
    score_sox = np.clip(((data["sox"] / data["sox_ma200"]) - 1.0 + 0.08) / 0.08, 0.0, 1.0) * 10.0
    data["score_trend"] = score_sp + score_sox

    for col in ["score_rate", "score_liquidity", "score_credit", "score_trend"]:
        data[col] = np.round(data[col].fillna(0.0), 1)

    data["macro_score"] = np.round(
        data["score_rate"] + data["score_liquidity"] + data["score_credit"] + data["score_trend"], 1
    )
    conditions = [
        data["macro_score"] >= 75.0,
        data["macro_score"] >= 50.0,
        data["macro_score"] >= 25.0,
        data["macro_score"] < 25.0,
    ]
    choices = [
        "🟢 景氣擴張期（順風積極）",
        "🟡 高息震盪／週期中段（中性控倉）",
        "🟠 緊縮警戒／滯脹壓力（防禦留現金）",
        "🔴 系統性衰退期（現金為王）",
    ]
    data["macro_state"] = np.select(conditions, choices, default="資料不足")
    return data


@st.cache_data(ttl=900)
def fetch_us_entropy_data(period="3mo"):
    symbols = {"vix": "^VIX", "vix3m": "^VIX3M", "hyg": "HYG", "ief": "IEF", "iwm": "IWM"}
    dfs = {}
    for k, sym in symbols.items():
        try:
            h = yf.Ticker(sym).history(period=period)
            if h is not None and not h.empty:
                s = h["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                dfs[k] = s
        except Exception:
            pass
    try:
        sp = yf.Ticker("^GSPC").history(period=period)
        sp.index = pd.to_datetime(sp.index).tz_localize(None).normalize()
        dfs["sp_high"] = sp["High"]
        dfs["sp_low"] = sp["Low"]
        dfs["sp_close"] = sp["Close"]
    except Exception:
        return pd.DataFrame()

    df = pd.DataFrame(dfs).sort_index().ffill().dropna()
    return df


def calc_us_entropy(df: pd.DataFrame, lookback=5):
    d = df.copy()
    d["sp_ret5"] = d["sp_close"].pct_change(5) * 100
    d["in_washout"] = (d["vix"].rolling(lookback).max() >= 25.0) | (d["sp_ret5"].rolling(lookback).min() <= -5.0)

    # A. VIX 期限結構退潮
    d["vix_ratio"] = d["vix"] / d["vix3m"].replace(0, np.nan)
    d["score_vix"] = np.clip((1.05 - d["vix_ratio"]) / 0.15, 0.0, 1.0) * 25.0

    # B. 高收益債/公債止血
    d["hy_ratio"] = d["hyg"] / d["ief"].replace(0, np.nan)
    hy_chg = d["hy_ratio"].pct_change(2) * 100
    d["score_hy"] = np.clip((hy_chg + 1.0) / 1.5, 0.0, 1.0) * 25.0

    # C. 羅素 2000 不破前 3 日低點
    iwm_min3 = d["iwm"].rolling(3).min().shift(1)
    d["score_iwm"] = np.where(d["iwm"] >= iwm_min3, 25.0, 0.0)

    # D. 標普真實波幅收斂
    prev_c = d["sp_close"].shift(1)
    tr = np.maximum(d["sp_high"] - d["sp_low"], np.maximum((d["sp_high"] - prev_c).abs(), (d["sp_low"] - prev_c).abs()))
    d["tr_pct"] = tr / prev_c * 100
    max_tr = d["tr_pct"].rolling(lookback).max()
    vol_con = 1.0 - (d["tr_pct"] / max_tr.replace(0, np.nan))
    not_low = d["sp_close"] >= d["sp_low"].rolling(3).min().shift(1)
    d["score_vol"] = np.clip(vol_con / 0.4, 0.0, 1.0) * 25.0 * np.where(not_low, 1.0, 0.3)

    raw = d["score_vix"] + d["score_hy"] + d["score_iwm"] + d["score_vol"]
    d["entropy_score"] = np.where(d["in_washout"], np.round(raw, 1), np.nan)
    conds = [~d["in_washout"], d["entropy_score"] >= 75, d["entropy_score"] >= 50, d["entropy_score"] < 50]
    choices = ["⚪ 常態市場（非恐慌清洗期）", "🟢 熵減落底訊號", "🟡 賣壓消化中", "🔴 熵增失控（避開接刀）"]
    d["state"] = np.select(conds, choices, default="資料不足")
    return d


@st.cache_data(ttl=300)
def fetch_stock_ta(ticker, period="6mo"):
    hist = yf.Ticker(ticker).history(period=period)
    if hist is None or hist.empty:
        return pd.DataFrame()
    df = hist.copy()
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()

    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["MA20"] + 2 * std20
    df["BB_Lower"] = df["MA20"] - 2 * std20

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
    df["RSI"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Hist"] = df["MACD"] - df["Signal"]

    prev_c = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["Stop_2ATR"] = df["High"].rolling(20).max() - 2 * df["ATR"]
    return df


@st.cache_data(ttl=600)
def fetch_news_rss(query, lang="zh-TW", limit=8):
    if lang == "zh-TW":
        url = f"https://news.google.com/rss/search?q={requests.utils.quote(query)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    else:
        url = f"https://news.google.com/rss/search?q={requests.utils.quote(query)}&hl=en-US&gl=US&ceid=US:en"
    items = []
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        root = ET.fromstring(res.content)
        for item in root.findall(".//item")[:limit]:
            title = item.find("title").text if item.find("title") is not None else ""
            link = item.find("link").text if item.find("link") is not None else ""
            pub_date = item.find("pubDate").text if item.find("pubDate") is not None else ""
            source = item.find("source").text if item.find("source") is not None else ""
            items.append({"標題": title, "來源": source, "發布時間": pub_date[:16], "連結": link})
    except Exception:
        pass
    return items


# ==========================================
# 主標題與三大乾淨分頁
# ==========================================
st.title("🛡️ 家族投資研究戰情室（公開乾淨版）")
st.caption(f"系統資料更新時間：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 全自動雲端同步")

tab_macro, tab_entropy, tab_watch = st.tabs([
    "🌍 宏觀週期系統",
    "🌋 市場恐慌與熵減雷達",
    "🔍 個股技術分析與新聞"
])

# --- 分頁 1：🌍 宏觀週期系統 ---
with tab_macro:
    st.subheader("🌍 全球總經戰略層（決定大方向與現金比例）")
    with st.spinner("正在載入全球總經指標..."):
        raw_m = fetch_macro_data("1y")

    if raw_m.empty:
        st.warning("⚠️ 暫時無法取得總經資料，請稍後重整。")
    else:
        m_res = calc_macro_index(raw_m)
        lm = m_res.iloc[-1]
        m_date = m_res.index[-1].strftime("%Y-%m-%d")
        m_score = lm["macro_score"]
        m_state = lm["macro_state"]

        if "🟢" in m_state:
            st.success(f"### {m_state} ｜ 最新日期：{m_date} ｜ 宏觀總分：{m_score:.1f} / 100")
            st.info("✅ **建議策略**：總經順風，可維持較高核心持股水位，回檔時分批布局。")
        elif "🟡" in m_state:
            st.warning(f"### {m_state} ｜ 最新日期：{m_date} ｜ 宏觀總分：{m_score:.1f} / 100")
            st.info("⚖️ **建議策略**：維持現股核心部位，避免開槓桿，保留 **15%～25%** 現金緩衝。")
        elif "🟠" in m_state:
            st.warning(f"### {m_state} ｜ 最新日期：{m_date} ｜ 宏觀總分：{m_score:.1f} / 100")
            st.info("🛡️ **建議策略**：高息或緊縮警戒期，嚴禁開槓桿，建議保留 **30%～40%** 現金防禦。")
        else:
            st.error(f"### {m_state} ｜ 最新日期：{m_date} ｜ 宏觀總分：{m_score:.1f} / 100")
            st.info("🚨 **建議策略**：系統性衰退防禦期，現金為王，等待總經指標落底轉強。")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("1. 利率重力 (滿分25)", f"{lm['score_rate']:.1f} 分", f"10Y美債: {lm['tnx']:.2f}%", delta_color="off")
        c2.metric("2. 全球流動性 (滿分25)", f"{lm['score_liquidity']:.1f} 分", f"美元指數: {lm['dxy']:.2f}", delta_color="off")
        c3.metric("3. 景氣與信用 (滿分25)", f"{lm['score_credit']:.1f} 分", f"HYG/IEF: {lm['credit_ratio']:.3f}", delta_color="off")
        c4.metric("4. 市場大趨勢 (滿分25)", f"{lm['score_trend']:.1f} 分", f"S&P500: {lm['sp500']:.0f}", delta_color="off")

        fig_m = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.55, 0.45],
                              subplot_titles=("宏觀週期總分走勢 (0 ~ 100)", "標普 500 (^GSPC) vs. 200日年線"))
        fig_m.add_trace(go.Scatter(x=m_res.index, y=m_res["macro_score"], line=dict(color="#00d4ff", width=2), name="宏觀總分"), row=1, col=1)
        fig_m.add_hline(y=75, line_dash="dash", line_color="green", row=1, col=1)
        fig_m.add_hline(y=50, line_dash="dash", line_color="yellow", row=1, col=1)
        fig_m.add_hline(y=25, line_dash="dash", line_color="red", row=1, col=1)
        fig_m.add_trace(go.Scatter(x=m_res.index, y=m_res["sp500"], line=dict(color="white", width=1.5), name="S&P 500"), row=2, col=1)
        fig_m.add_trace(go.Scatter(x=m_res.index, y=m_res["sp500_ma200"], line=dict(color="orange", width=1.5, dash="dot"), name="200日年線"), row=2, col=1)
        fig_m.update_layout(height=580, template="plotly_dark", hovermode="x unified")
        st.plotly_chart(fig_m, width="stretch")

# --- 分頁 2：🌋 市場恐慌與熵減雷達 ---
with tab_entropy:
    st.subheader("🇺🇸 美股全自動「恐慌清洗 / 熵減落底」雷達")
    us_raw = fetch_us_entropy_data("3mo")
    if us_raw.empty:
        st.warning("⚠️ 暫時無法取得美股恐慌指標。")
    else:
        us_res = calc_us_entropy(us_raw)
        lu = us_res.iloc[-1]
        u_date = us_res.index[-1].strftime("%Y-%m-%d")
        u_score = f"{lu['entropy_score']:.1f} / 100" if pd.notna(lu["entropy_score"]) else "非清洗期 (N/A)"
        if "🟢" in lu["state"]:
            st.success(f"### {lu['state']} ｜ 日期：{u_date} ｜ 總分：{u_score}")
        elif "🔴" in lu["state"]:
            st.error(f"### {lu['state']} ｜ 日期：{u_date} ｜ 總分：{u_score}")
        else:
            st.info(f"### {lu['state']} ｜ 日期：{u_date} ｜ 總分：{u_score}")

        u1, u2, u3, u4 = st.columns(4)
        u1.metric("VIX 恐慌指數", f"{lu['vix']:.2f}", f"VIX/VIX3M: {lu['vix_ratio']:.2f}", delta_color="off")
        u2.metric("A. 恐慌退潮 (滿分25)", f"{lu['score_vix']:.1f}")
        u3.metric("B. 信用止血 (滿分25)", f"{lu['score_hy']:.1f}")
        u4.metric("C+D. 止跌收斂 (滿分50)", f"{(lu['score_iwm'] + lu['score_vol']):.1f}")

    st.markdown("---")
    st.subheader("🇹🇼 台股融資斷頭警戒快速查詢")
    st.caption("台股大盤融資維持率若跌破 145% 進入清洗區、跌破 130% 為斷頭追繳警戒線。")
    st.link_button("🔗 前往玩股網查看今日「台股扣除ETF融資維持率」", "https://www.wantgoo.com/stock/margin-trading/exclude-etf/taiex", width="stretch")

# --- 分頁 3：🔍 個股技術分析與新聞 ---
with tab_watch:
    st.subheader("🔍 台美股即時技術分析與新聞查詢")
    w1, w2, w3 = st.columns([2, 2, 1])
    preset = w1.selectbox("快速選擇關注標的", ["自訂輸入", "2330.TW (台積電)", "2308.TW (台達電)", "0050.TW (台灣50)", "NVDA (輝達)", "SPCX (SpaceX)", "TSLA (特斯拉)", "AVGO (博通)"])
    if preset == "自訂輸入":
        ticker_in = w2.text_input("輸入股票代號（台股上市加 .TW、上櫃加 .TWO，美股直接打英文）", value="2330.TW").strip().upper()
    else:
        ticker_in = preset.split(" ")[0]
        w2.text_input("目前查詢代號", value=ticker_in, disabled=True)
    period_sel = w3.selectbox("線圖區間", ["3mo", "6mo", "1y"], index=1)

    if ticker_in:
        df_s = fetch_stock_ta(ticker_in, period=period_sel)
        if df_s.empty:
            st.error(f"找不到 `{ticker_in}` 的報價，請確認代號（例如台積電為 `2330.TW`，輝達為 `NVDA`）。")
        else:
            ls = df_s.iloc[-1]
            ps = df_s.iloc[-2] if len(df_s) > 1 else ls
            chg = ls["Close"] - ps["Close"]
            chg_pct = (chg / ps["Close"]) * 100 if ps["Close"] != 0 else 0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"{ticker_in} 最新收盤", f"{ls['Close']:.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
            k2.metric("RSI (14)", f"{ls['RSI']:.1f}", "超賣 (<30)" if ls["RSI"] < 30 else ("過熱 (>70)" if ls["RSI"] > 70 else "中性"))
            k3.metric("2×ATR 防守價", f"{ls['Stop_2ATR']:.2f}" if pd.notna(ls["Stop_2ATR"]) else "N/A")
            k4.metric("月線趨勢 (20MA)", "站上月線 (偏多)" if ls["Close"] >= ls["MA20"] else "跌破月線 (偏空)")

            # K 線 + MACD + RSI 圖表
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.2, 0.2],
                                subplot_titles=(f"{ticker_in} K線 + 均線 + 布林通道 + 2×ATR防守線", "MACD (12, 26, 9)", "RSI (14)"))
            fig.add_trace(go.Candlestick(x=df_s.index, open=df_s["Open"], high=df_s["High"], low=df_s["Low"], close=df_s["Close"], name=ticker_in), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["MA5"], line=dict(color="yellow", width=1), name="MA5"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["MA20"], line=dict(color="cyan", width=1.5), name="MA20"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["MA60"], line=dict(color="magenta", width=1.5), name="MA60"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["Stop_2ATR"], line=dict(color="red", width=1.2, dash="dot"), name="2×ATR防守"), row=1, col=1)

            colors = ["green" if v >= 0 else "red" for v in df_s["Hist"]]
            fig.add_trace(go.Bar(x=df_s.index, y=df_s["Hist"], marker_color=colors, name="MACD柱"), row=2, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["MACD"], line=dict(color="orange", width=1.2), name="MACD"), row=2, col=1)
            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["Signal"], line=dict(color="white", width=1.2), name="Signal"), row=2, col=1)

            fig.add_trace(go.Scatter(x=df_s.index, y=df_s["RSI"], line=dict(color="violet", width=1.5), name="RSI(14)"), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
            fig.update_layout(height=680, template="plotly_dark", xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, width="stretch")

            # 白話文技術面診斷
            d1, d2, d3 = st.columns(3)
            macd_str = "多頭動能（黃金交叉／紅柱）" if ls["Hist"] > 0 else "空方修正（死亡交叉／綠柱）"
            bb_str = "位於月線之上（多方控盤）" if ls["Close"] >= ls["MA20"] else "位於月線之下（空方控盤）"
            stop_str = "安全（守在防守線之上）" if ls["Close"] >= ls["Stop_2ATR"] else "⚠️ 已跌破 2×ATR 防守線"
            d1.info(f"**MACD 趨勢**：{macd_str}")
            d2.info(f"**布林／均線**：{bb_str}")
            d3.info(f"**風險防守**：{stop_str}")

            # 每日即時新聞
            st.markdown("---")
            clean_code = ticker_in.replace(".TW", "").replace(".TWO", "")
            nc1, nc2 = st.columns(2)
            with nc1:
                st.subheader(f"🇹🇼 {clean_code} 最新中文新聞")
                for n in fetch_news_rss(f"{clean_code} 股價 OR 財報", lang="zh-TW"):
                    st.markdown(f"- [{n['標題']}]({n['連結']})  \n  `{n['來源']}` · {n['發布時間']}")
            with nc2:
                st.subheader(f"🇺🇸 {clean_code} 外電快訊")
                for n in fetch_news_rss(f"{clean_code} stock", lang="en-US"):
                    st.markdown(f"- [{n['標題']}]({n['連結']})  \n  `{n['來源']}` · {n['發布時間']}")
