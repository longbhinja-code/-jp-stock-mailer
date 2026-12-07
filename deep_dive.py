"""
Phân tích chuyên sâu một cổ phiếu (mặc định 6976 Taiyo Yuden) + dự báo phiên hôm nay.

Dự báo là XÁC SUẤT, không phải điều chắc chắn:
  - Biên độ: từ biến động EWMA (RiskMetrics, lambda 0.94) của chính cổ phiếu.
  - Thiên hướng: hồi quy ridge theo diễn biến đêm qua của SOX, Nasdaq và USD/JPY.
    Mô hình được kiểm tra NGOÀI MẪU (120 phiên gần nhất). Nếu không vượt được cách đoán
    đơn giản, thiên hướng bị bỏ (xác suất tăng = 50%) và email nói rõ điều đó.
  - Mỗi ngày dự báo được lưu vào predictions.json và đối chiếu với kết quả thực tế.

Dùng: python deep_dive.py 6976      (in kết quả, không gửi mail)
"""

import html as _html
import io
import json
import math
import os
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

import daily_events as de
import jp_stock_analyzer as jsa

JST = ZoneInfo("Asia/Tokyo")
esc = _html.escape
PRED_FILE = os.getenv("PRED_FILE", "predictions.json")
BENCH = "1306.T"  # ETF TOPIX làm chuẩn so sánh sức mạnh tương đối
FEATURES = [("SOX", "^SOX"), ("Nasdaq", "^IXIC"), ("USDJPY", "JPY=X")]
OVERNIGHT = [("SOX (bán dẫn Mỹ)", "^SOX"), ("Nasdaq", "^IXIC"),
             ("S&P 500", "^GSPC"), ("USD/JPY", "JPY=X")]
DEFAULT_PEERS = {"6976": {"6981": "Murata", "6762": "TDK", "6971": "Kyocera"}}
INDUSTRY_NOTE = {
    "6976": ("Bối cảnh ngành (kiến thức chung, không lấy từ dữ liệu): Taiyo Yuden sản xuất linh kiện "
             "điện tử thụ động, nổi bật là tụ gốm nhiều lớp (MLCC), dùng trong điện thoại, ô tô/xe điện, "
             "máy chủ và hạ tầng AI, thiết bị công nghiệp. Nhu cầu mang tính chu kỳ (tồn kho của khách "
             "hàng), lợi nhuận nhạy với tỷ giá yên.")
}


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def _num(x):
    try:
        x = float(x)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _ret(c, n):
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None


def _dates(idx):
    """Chuyển index (có/không múi giờ) thành ngày địa phương, kiểu datetime64[ns]."""
    return pd.DatetimeIndex(idx).tz_localize(None).normalize().astype("datetime64[ns]")


def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def ewma_sigma(ret, lam=0.94):
    r = ret.dropna().values[-500:]
    if len(r) < 30:
        return float(np.std(r)) if len(r) else None
    var = float(np.var(r[:30]))
    for x in r[30:]:
        var = lam * var + (1 - lam) * x * x
    return math.sqrt(var)


def f_pct(x, nd=1):
    return "N/A" if x is None else f"{x:+.{nd}%}"


def f_px(x):
    return "N/A" if x is None else f"¥{x:,.1f}"


def f_n(x, nd=1):
    return "N/A" if x is None else f"{x:,.{nd}f}"


def oku(x):
    return "N/A" if x is None else f"{x / 1e8:,.0f} 億円"


# ----------------------------------------------------------------------------
# Kỹ thuật chuyên sâu
# ----------------------------------------------------------------------------
def _atr(h, n=14):
    pc = h["Close"].shift(1)
    tr = pd.concat([h["High"] - h["Low"], (h["High"] - pc).abs(), (h["Low"] - pc).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def technical_deep(h, bench=None) -> dict:
    c, v = h["Close"], h["Volume"]
    last = float(c.iloc[-1])
    out = {"price": last}
    out["returns"] = {k: _ret(c, n) for k, n in
                      (("1d", 1), ("5d", 5), ("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252))}

    ma = {}
    for n in (20, 50, 100, 200):
        if len(c) >= n:
            m = float(c.rolling(n).mean().iloc[-1])
            ma[f"MA{n}"] = {"value": m, "dist": last / m - 1}
    out["ma"] = ma

    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    rising = s50.iloc[-1] > s50.iloc[-21]
    if last > s50.iloc[-1] > s200.iloc[-1] and rising:
        trend = "Xu hướng tăng rõ (giá > MA50 > MA200, MA50 dốc lên)"
    elif last > s200.iloc[-1] and last < s50.iloc[-1]:
        trend = "Tăng dài hạn nhưng đang điều chỉnh (giá dưới MA50, trên MA200)"
    elif last < s50.iloc[-1] < s200.iloc[-1] and not rising:
        trend = "Xu hướng giảm rõ (giá < MA50 < MA200, MA50 dốc xuống)"
    elif last < s200.iloc[-1] and last > s50.iloc[-1]:
        trend = "Hồi phục trong xu hướng giảm (giá trên MA50, dưới MA200)"
    else:
        trend = "Đi ngang / chưa rõ xu hướng"
    out["trend"] = trend

    out["rsi14"] = float(jsa.rsi(c).iloc[-1])
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = {"macd": float(macd.iloc[-1]), "signal": float(sig.iloc[-1]),
                   "hist": float((macd - sig).iloc[-1])}

    m20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    up, lo = m20 + 2 * sd20, m20 - 2 * sd20
    bw = (up - lo) / m20
    bw_hist = bw.dropna().tail(252)
    out["bollinger"] = {
        "upper": float(up.iloc[-1]), "lower": float(lo.iloc[-1]),
        "pct_b": float((last - lo.iloc[-1]) / (up.iloc[-1] - lo.iloc[-1])),
        "bandwidth_pctile": float((bw_hist < bw.iloc[-1]).mean()),  # thấp = nén chặt (squeeze)
    }

    atr = _atr(h)
    ret = c.pct_change()
    real20 = float(ret.tail(20).std() * math.sqrt(252))
    roll = (ret.rolling(20).std() * math.sqrt(252)).dropna().tail(252)
    out["volatility"] = {
        "atr14": float(atr.iloc[-1]), "atr_pct": float(atr.iloc[-1] / last),
        "realized_20d_ann": real20,
        "ewma_ann": (ewma_sigma(ret) or 0) * math.sqrt(252),
        "pctile_1y": float((roll < real20).mean()),
    }

    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    obv_up, px_up = bool(obv.iloc[-1] > obv.iloc[-21]), bool(c.iloc[-1] > c.iloc[-21])
    base = float(v.iloc[-21:-1].mean())
    out["volume"] = {
        "ratio_1d_vs_20d": float(v.iloc[-1] / base) if base > 0 else None,
        "ratio_5d_vs_60d": float(v.tail(5).mean() / v.tail(60).mean()),
        "obv_trend_20d": "tăng" if obv_up else "giảm",
        "obv_diverges_from_price": obv_up != px_up,
    }

    hi52, lo52 = float(c.tail(252).max()), float(c.tail(252).min())
    out["range"] = {"high_52w": hi52, "low_52w": lo52,
                    "from_high": last / hi52 - 1, "from_low": last / lo52 - 1,
                    "high_20d": float(h["High"].tail(20).max()), "low_20d": float(h["Low"].tail(20).min()),
                    "high_60d": float(h["High"].tail(60).max()), "low_60d": float(h["Low"].tail(60).min())}

    H, L, C = float(h["High"].iloc[-1]), float(h["Low"].iloc[-1]), last
    P = (H + L + C) / 3
    piv = {"P": P, "R1": 2 * P - L, "R2": P + (H - L), "S1": 2 * P - H, "S2": P - (H - L)}
    out["pivots"] = piv

    cand = [(f"Pivot {k}", p) for k, p in piv.items()]
    cand += [("Đỉnh 20 phiên", out["range"]["high_20d"]), ("Đáy 20 phiên", out["range"]["low_20d"]),
             ("Đỉnh 60 phiên", out["range"]["high_60d"]), ("Đáy 60 phiên", out["range"]["low_60d"]),
             ("Đỉnh 52 tuần", hi52), ("Đáy 52 tuần", lo52),
             ("Bollinger trên", out["bollinger"]["upper"]), ("Bollinger dưới", out["bollinger"]["lower"])]
    cand += [(k, d["value"]) for k, d in ma.items() if k in ("MA50", "MA200")]
    above = sorted([x for x in cand if x[1] > last], key=lambda x: x[1])
    below = sorted([x for x in cand if x[1] < last], key=lambda x: -x[1])
    out["levels"] = {"above": above[:3], "below": below[:3]}

    if bench is not None and len(bench) > 130:
        out["relative_strength_vs_topix"] = {
            k: (_ret(c, n) - _ret(bench, n)) if _ret(c, n) is not None and _ret(bench, n) is not None else None
            for k, n in (("1m", 21), ("3m", 63), ("6m", 126))}
    return out


# ----------------------------------------------------------------------------
# Cơ bản, ngành
# ----------------------------------------------------------------------------
def _row(df, names):
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def quarterly(tk) -> list:
    try:
        q = tk.quarterly_income_stmt
    except Exception:
        return []
    if q is None or q.empty:
        return []
    q = q.sort_index(axis=1)
    rev = _row(q, ["Total Revenue", "Operating Revenue"])
    op, ni = _row(q, ["Operating Income"]), _row(q, ["Net Income"])
    if rev is None:
        return []
    cols, out = list(q.columns), []
    for i in range(max(0, len(cols) - 6), len(cols)):
        r = _num(rev.iloc[i])
        o = _num(op.iloc[i]) if op is not None else None
        n = _num(ni.iloc[i]) if ni is not None else None
        r4 = _num(rev.iloc[i - 4]) if i >= 4 else None
        o4 = _num(op.iloc[i - 4]) if (op is not None and i >= 4) else None
        out.append({
            "period": pd.Timestamp(cols[i]).strftime("%Y-%m"),
            "revenue": r, "op_income": o, "net_income": n,
            "rev_yoy": (r / r4 - 1) if r and r4 else None,
            "op_yoy": (o / o4 - 1) if (o is not None and o4 not in (None, 0)) else None,
            "op_margin": (o / r) if (o is not None and r) else None,
        })
    return out


def fundamentals(tk, info) -> dict:
    keys = ["trailingPE", "forwardPE", "priceToBook", "enterpriseToEbitda", "returnOnEquity",
            "profitMargins", "operatingMargins", "debtToEquity", "currentRatio", "marketCap", "beta"]
    val = {k: _num(info.get(k)) for k in keys}
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    dr = _num(info.get("dividendRate"))
    val["dividend_yield"] = dr / price if dr and price else None
    fcf = None
    try:
        cf = tk.quarterly_cashflow
        r = _row(cf.sort_index(axis=1), ["Free Cash Flow"]) if cf is not None and not cf.empty else None
        if r is not None and len(r.dropna()) >= 4:
            fcf = float(r.dropna().iloc[-4:].sum())
    except Exception:
        pass
    analyst = {k: info.get(k) for k in ("targetMeanPrice", "targetHighPrice", "targetLowPrice",
                                        "recommendationKey", "numberOfAnalystOpinions")
               if info.get(k) is not None}
    return {"valuation": val, "quarters": quarterly(tk), "fcf_ttm": fcf, "analyst": analyst}


def peer_table(peers: dict) -> list:
    rows = []
    for code, name in peers.items():
        try:
            tk = yf.Ticker(f"{code}.T")
            c = tk.history(period="1y")["Close"].dropna()
            info = tk.info or {}
            rows.append({"code": code, "name": name, "r1d": _ret(c, 1), "r5d": _ret(c, 5),
                         "r1m": _ret(c, 21), "r3m": _ret(c, 63),
                         "PER": _num(info.get("trailingPE")), "PBR": _num(info.get("priceToBook")),
                         "ROE": _num(info.get("returnOnEquity"))})
        except Exception as e:
            print(f"[peers] {code}: {e}")
    return rows


def overnight_snapshot() -> list:
    out = []
    for label, sym in OVERNIGHT:
        try:
            c = yf.Ticker(sym).history(period="10d")["Close"].dropna()
            if len(c) >= 2:
                out.append({"name": label, "chg": float(c.iloc[-1] / c.iloc[-2] - 1),
                            "last": float(c.iloc[-1]), "date": c.index[-1].strftime("%Y-%m-%d")})
        except Exception as e:
            print(f"[overnight] {sym}: {e}")
    return out


# ----------------------------------------------------------------------------
# Dự báo phiên
# ----------------------------------------------------------------------------
def aligned_dataset(stock_close, feats: dict):
    """Ghép lợi suất cổ phiếu ngày t với lợi suất của phiên Mỹ/FX gần nhất TRƯỚC ngày t."""
    r = stock_close.pct_change().dropna()
    X = pd.DataFrame({"date": _dates(r.index), "y": r.values}).sort_values("date")
    for name, c in feats.items():
        rr = c.pct_change().dropna()
        right = (pd.DataFrame({"date": _dates(rr.index), name: rr.values})
                 .drop_duplicates("date").sort_values("date"))
        X = pd.merge_asof(X, right, on="date", allow_exact_matches=False,
                          direction="backward", tolerance=pd.Timedelta(days=5))
    return X.dropna().reset_index(drop=True)


def _fit_ridge(F, y, alpha):
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (F - mu) / sd
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return {"mu": mu, "sd": sd, "beta": beta, "intercept": ym}


def _predict(m, F):
    return m["intercept"] + ((F - m["mu"]) / m["sd"]) @ m["beta"]


def _latest_before(close, today):
    r = close.pct_change().dropna()
    d = _dates(r.index)
    idx = np.where(d < pd.Timestamp(today))[0]
    if len(idx) == 0:
        return None, None
    i = idx[-1]
    return float(r.iloc[i]), d[i].strftime("%Y-%m-%d")


def predict_session(stock_close, feats, today, sigma, prev_close) -> dict:
    res = {"session_date": str(today), "prev_close": prev_close, "sigma": sigma,
           "model_ok": False, "reliable": False, "mu_raw": 0.0, "mu": 0.0, "p_up": 0.5,
           "drivers": [], "oos": None}
    names = list(feats.keys())
    if sigma and prev_close:
        res["range68"] = (prev_close * math.exp(-sigma), prev_close * math.exp(sigma))
        res["range90"] = (prev_close * math.exp(-1.645 * sigma), prev_close * math.exp(1.645 * sigma))
    if len(names) < 2:
        res["reliability_text"] = "Không đủ dữ liệu đêm qua (SOX/Nasdaq/USDJPY) để dựng mô hình."
        return res
    X = aligned_dataset(stock_close, feats)
    if len(X) < 250:
        res["reliability_text"] = f"Chỉ có {len(X)} quan sát, chưa đủ để dựng mô hình đáng tin."
        return res

    y = X["y"].clip(-4 * X["y"].std(), 4 * X["y"].std()).values
    F = X[names].values
    alpha = 50.0
    H = min(120, len(X) // 4)
    m_tr = _fit_ridge(F[:-H], y[:-H], alpha)
    pred = _predict(m_tr, F[-H:])
    yt = y[-H:]
    acc = float(np.mean(np.sign(pred) == np.sign(yt)))
    up_rate = float(np.mean(yt > 0))
    base = max(up_rate, 1 - up_rate)
    r2 = 1 - float(np.sum((yt - pred) ** 2) / np.sum((yt - y[:-H].mean()) ** 2))
    res["oos"] = {"n": H, "dir_acc": acc, "base_rate": base, "up_rate": up_rate, "r2": r2}
    res["reliable"] = bool(acc >= base + 0.03 and r2 > 0)

    m = _fit_ridge(F, y, alpha)
    x, drivers = [], []
    for i, n in enumerate(names):
        v, d = _latest_before(feats[n], today)
        if v is None:
            res["reliability_text"] = f"Thiếu dữ liệu mới nhất của {n}."
            return res
        x.append(v)
        z = (v - m["mu"][i]) / m["sd"][i]
        drivers.append({"name": n, "ret": v, "date": d, "contribution": float(m["beta"][i] * z)})
    mu_raw = float(_predict(m, np.array([x]))[0])
    res.update(model_ok=True, mu_raw=mu_raw, drivers=drivers)
    if res["reliable"]:
        res["mu"] = mu_raw
        res["reliability_text"] = ("Mô hình vượt cách đoán đơn giản ở 120 phiên gần nhất, "
                                   "nhưng lợi thế vẫn nhỏ và có thể biến mất.")
    else:
        res["mu"] = 0.0
        res["reliability_text"] = ("Ngoài mẫu, mô hình KHÔNG vượt được cách đoán đơn giản, nên thiên hướng "
                                   "bị bỏ qua (xác suất tăng giữ ở 50%). Chỉ biên độ dao động là có ý nghĩa.")
    if sigma:
        res["p_up"] = _norm_cdf(res["mu"] / sigma)
        c = prev_close
        res["range68"] = (c * math.exp(res["mu"] - sigma), c * math.exp(res["mu"] + sigma))
        res["range90"] = (c * math.exp(res["mu"] - 1.645 * sigma), c * math.exp(res["mu"] + 1.645 * sigma))
    return res


# ----------------------------------------------------------------------------
# Lưu & đối chiếu dự báo
# ----------------------------------------------------------------------------
def load_predictions() -> dict:
    try:
        with open(PRED_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ValueError):
        return {}


def save_predictions(preds: dict):
    keep = dict(sorted(preds.items())[-150:])
    with open(PRED_FILE, "w", encoding="utf-8") as fh:
        json.dump(keep, fh, ensure_ascii=False, indent=1)


def update_and_stats(preds: dict, close) -> dict:
    """Điền kết quả thực tế cho các dự báo cũ và tính thống kê độ chính xác."""
    s = close.copy()
    s.index = _dates(s.index)
    ret = s.pct_change()
    for d, p in preds.items():
        if p.get("actual") is None:
            ts = pd.Timestamp(d)
            if ts in ret.index and not math.isnan(ret[ts]):
                p["actual"] = float(ret[ts])
    done = [(d, p) for d, p in sorted(preds.items()) if p.get("actual") is not None]
    st = {"n": len(done), "rows": [(d, p) for d, p in done[-10:]]}
    if done:
        a = np.array([p["actual"] for _, p in done])
        mu_raw = np.array([p.get("mu_raw", 0.0) for _, p in done])
        sg = np.array([p.get("sigma") or np.nan for _, p in done])
        mu = np.array([p.get("mu", 0.0) for _, p in done])
        st.update(
            dir_acc=float(np.mean(np.sign(mu_raw) == np.sign(a))),
            up_rate=float(np.mean(a > 0)),
            cov68=float(np.nanmean(np.abs(a - mu) <= sg)),
            cov90=float(np.nanmean(np.abs(a - mu) <= 1.645 * sg)),
            mae_pred=float(np.mean(np.abs(a - mu))),
            mae_zero=float(np.mean(np.abs(a))),
        )
    return st


# ----------------------------------------------------------------------------
# Thu thập toàn bộ dữ liệu
# ----------------------------------------------------------------------------
def collect(code: str, now: datetime) -> tuple:
    tk = yf.Ticker(f"{code}.T")
    info = tk.info or {}
    hist = tk.history(period="3y", auto_adjust=True).dropna(subset=["Close"])
    today = now.date()
    h = hist[_dates(hist.index) < pd.Timestamp(today)]  # chỉ dùng các phiên đã đóng cửa
    if len(h) < 260:
        raise ValueError(f"{code}: chỉ có {len(h)} phiên dữ liệu, cần >= 260")

    try:
        bench = yf.Ticker(BENCH).history(period="1y")["Close"].dropna()
    except Exception:
        bench = None
    tech = technical_deep(h, bench)
    ev = de.detect_events(h)
    events = list(ev.get("events", [])) + de.upcoming_events(tk, info)
    news = de.fetch_news(tk, max_items=6, max_age_hours=96)
    fund = fundamentals(tk, info)

    peers_cfg = DEFAULT_PEERS.get(code, {})
    env_peers = os.getenv("DEEP_PEERS", "")
    if env_peers:
        peers_cfg = {c.strip(): c.strip() for c in env_peers.split(",") if c.strip()}
    peers = peer_table(peers_cfg) if peers_cfg else []

    feats = {}
    for name, sym in FEATURES:
        try:
            feats[name] = yf.Ticker(sym).history(period="3y")["Close"].dropna()
        except Exception as e:
            print(f"[features] {sym}: {e}")

    sigma = ewma_sigma(h["Close"].pct_change())
    prev_close = float(h["Close"].iloc[-1])
    pred = predict_session(h["Close"], feats, today, sigma, prev_close)

    preds = load_predictions()
    track = update_and_stats(preds, h["Close"])
    preds[str(today)] = {"prev_close": prev_close, "mu_raw": pred["mu_raw"], "mu": pred["mu"],
                         "sigma": sigma, "p_up": pred["p_up"], "actual": None}

    d = {
        "code": code, "name": info.get("shortName") or info.get("longName") or f"{code}.T",
        "sector": info.get("sector"), "industry": info.get("industry"),
        "session_prev_date": h.index[-1].strftime("%Y-%m-%d"), "today": str(today),
        "technical": tech, "events": [{"loai": t, "noi_dung": x} for t, x in events],
        "news": news, "fundamentals": fund, "peers": peers,
        "overnight": overnight_snapshot(), "prediction": pred, "track_record": {
            k: v for k, v in track.items() if k != "rows"},
        "industry_note": INDUSTRY_NOTE.get(code, ""),
    }
    return d, h, preds, track


# ----------------------------------------------------------------------------
# Biểu đồ
# ----------------------------------------------------------------------------
def make_chart(h, d):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    hh = h.tail(130)
    full = h["Close"]
    ix = hh.index
    m20, sd = full.rolling(20).mean().reindex(ix), full.rolling(20).std().reindex(ix)
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.fill_between(ix, m20 - 2 * sd, m20 + 2 * sd, color="#0969da", alpha=0.08, label="Bollinger(20,2)")
    ax.plot(ix, hh["Close"], color="#0969da", lw=1.6, label="Close")
    ax.plot(ix, full.rolling(50).mean().reindex(ix), color="#bf8700", lw=1, label="SMA50")
    ax.plot(ix, full.rolling(200).mean().reindex(ix), color="#8250df", lw=1, label="SMA200")
    for label, p in d["technical"]["levels"]["above"][:2]:
        ax.axhline(p, color="#cf222e", ls="--", lw=0.8, alpha=0.7)
        ax.text(ix[0], p, f" {label} {p:,.0f}", color="#cf222e", fontsize=7, va="bottom")
    for label, p in d["technical"]["levels"]["below"][:2]:
        ax.axhline(p, color="#1a7f37", ls="--", lw=0.8, alpha=0.7)
        ax.text(ix[0], p, f" {label} {p:,.0f}", color="#1a7f37", fontsize=7, va="top")
    ax.set_title(f"{d['code']}.T  Close, SMA50/200, Bollinger, key levels", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=4, frameon=False)
    ax.grid(alpha=0.2)
    axv.bar(ix, hh["Volume"], color="#8c959f", width=0.8)
    axv.set_ylabel("Volume", fontsize=8)
    axv.grid(alpha=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Diễn giải
# ----------------------------------------------------------------------------
def rule_based_narrative(d) -> str:
    t, p, f = d["technical"], d["prediction"], d["fundamentals"]
    lv = t["levels"]
    lines = ["## Tóm tắt", f"- {t['trend']}. RSI {t['rsi14']:.0f}, giá cách MA50 "
             f"{f_pct(t['ma'].get('MA50', {}).get('dist'))}, cách MA200 {f_pct(t['ma'].get('MA200', {}).get('dist'))}.",
             f"- Biến động thực tế 20 phiên {t['volatility']['realized_20d_ann']:.0%}/năm; "
             f"ATR14 = {t['volatility']['atr_pct']:.1%} giá.",
             "## Điều mới nhất"]
    lines += [f"- {e['noi_dung']}" for e in d["events"]] or ["- Không có sự kiện kỹ thuật nổi bật."]
    lines += [f"- Tin: {n['title']} ({n['publisher']})" for n in d["news"][:3]]
    lines += ["## Mức giá cần theo dõi",
              "- Kháng cự: " + ", ".join(f"{l} {f_px(x)}" for l, x in lv["above"]),
              "- Hỗ trợ: " + ", ".join(f"{l} {f_px(x)}" for l, x in lv["below"]),
              "## Dự báo phiên hôm nay"]
    if p.get("range68"):
        lines.append(f"- Biên độ 68%: {f_px(p['range68'][0])} đến {f_px(p['range68'][1])}.")
    lines.append(f"- {p.get('reliability_text', '')}")
    return "\n".join(lines)


def llm_narrative(d) -> str:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return rule_based_narrative(d)
    try:
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=jsa.LLM_MODEL, max_tokens=2400,
            system=(
                "Bạn là chuyên viên phân tích cổ phiếu Nhật Bản viết báo cáo chuyên sâu buổi sáng "
                "về MỘT cổ phiếu, bằng tiếng Việt, khoảng 700-900 từ. Chỉ dùng số liệu trong JSON; "
                "không bịa số liệu, không đoán tin tức. Mục 'industry_note' là kiến thức chung, "
                "khi dùng phải nói rõ đó là bối cảnh chung. Định dạng: các mục bắt đầu bằng '## ', "
                "gạch đầu dòng bằng '- ', không dùng bảng. Các mục theo thứ tự:\n"
                "## Tóm tắt luận điểm\n## Điều mới nhất (phiên gần nhất, tin tức, diễn biến đêm qua)\n"
                "## Kỹ thuật chuyên sâu (xu hướng, động lượng, biến động, khối lượng/OBV, sức mạnh tương "
                "đối so với TOPIX, hỗ trợ/kháng cự)\n## Cơ bản và định giá (xu hướng doanh thu, lợi nhuận "
                "hoạt động, biên, dòng tiền, định giá, ý kiến phân tích viên nếu có)\n## So sánh với nhóm "
                "ngành (dùng peers)\n## Rủi ro và chất xúc tác\n## Dự báo phiên hôm nay (3 kịch bản: tăng, "
                "cơ sở, giảm; mỗi kịch bản nêu điều kiện kích hoạt và các mức giá lấy từ levels, "
                "prediction.range68/range90)\n## Điều cần theo dõi trong phiên\n"
                "Khi nói về dự báo: trình bày thành xác suất; nêu thẳng độ tin cậy của mô hình theo "
                "prediction.oos và track_record; nếu prediction.reliable là false thì nói rõ không có "
                "lợi thế dự báo hướng và chỉ dựa vào biên độ. Không đưa ra khuyến nghị mua/bán."),
            messages=[{"role": "user", "content": json.dumps(d, ensure_ascii=False, default=str)}])
        txt = "".join(b.text for b in msg.content if b.type == "text").strip()
        return txt or rule_based_narrative(d)
    except Exception as e:
        return rule_based_narrative(d) + f"\n\n(LLM lỗi: {e})"


def _inline(t):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(t))


def md_to_html(md: str) -> str:
    out, in_list = [], False

    def close():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for line in md.splitlines():
        s = line.strip()
        if s.startswith("## "):
            close()
            out.append(f"<h3 style='margin:22px 0 6px;border-bottom:1px solid #d0d7de;padding-bottom:4px'>"
                       f"{esc(s[3:])}</h3>")
        elif s.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul style='margin:6px 0;padding-left:22px'>")
                in_list = True
            out.append(f"<li>{_inline(s[2:])}</li>")
        elif not s:
            close()
        else:
            close()
            out.append(f"<p style='margin:6px 0'>{_inline(s)}</p>")
    close()
    return "".join(out)


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
GREEN, RED, GREY = "#1a7f37", "#cf222e", "#57606a"


def col(x, nd=1):
    if x is None:
        return "N/A"
    c = GREEN if x > 0 else RED if x < 0 else GREY
    return f"<span style='color:{c}'>{x:+.{nd}%}</span>"


def _table(headers, rows, aligns=None):
    aligns = aligns or ["left"] * len(headers)
    th = "".join(f"<th align='{a}'>{esc(h)}</th>" for h, a in zip(headers, aligns))
    body = "".join("<tr>" + "".join(f"<td align='{a}'>{c}</td>" for c, a in zip(r, aligns)) + "</tr>"
                   for r in rows)
    return ("<table cellpadding='5' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:13px'>"
            f"<tr style='background:#f6f8fa'>{th}</tr>{body}</table>")


def prediction_html(d) -> str:
    p = d["prediction"]
    rows = [("Đóng cửa phiên trước", f"{f_px(p['prev_close'])} ({esc(d['session_prev_date'])})")]
    if p.get("range68"):
        lo, hi = p["range68"]
        rows.append(("Biên độ dự kiến 68%", f"<b>{f_px(lo)} đến {f_px(hi)}</b> "
                     f"({f_pct(lo / p['prev_close'] - 1)} đến {f_pct(hi / p['prev_close'] - 1)})"))
        lo9, hi9 = p["range90"]
        rows.append(("Biên độ dự kiến 90%", f"{f_px(lo9)} đến {f_px(hi9)}"))
    rows.append(("Xác suất đóng cửa cao hơn hôm qua", f"<b>{p['p_up']:.0%}</b>"))
    if p["model_ok"]:
        rows.append(("Thiên hướng thô của mô hình",
                     f"{f_pct(p['mu_raw'], 2)} ({'được dùng' if p['reliable'] else 'KHÔNG được dùng, xem bên dưới'})"))
    o = p.get("oos")
    if o:
        rows.append(("Kiểm tra ngoài mẫu", f"{o['n']} phiên: đoán đúng hướng {o['dir_acc']:.0%} "
                     f"so với mức cơ sở {o['base_rate']:.0%}; R² ngoài mẫu {o['r2']:.1%}"))
    box = _table(["Chỉ tiêu", "Giá trị"], rows)
    drv = ""
    if p["drivers"]:
        drv = ("<p style='margin:10px 0 4px'><b>Tín hiệu đêm qua đưa vào mô hình</b></p>" + _table(
            ["Yếu tố", "Ngày", "Biến động", "Đóng góp vào dự báo"],
            [(esc(x["name"]), esc(x["date"]), col(x["ret"], 2), f_pct(x["contribution"], 2)) for x in p["drivers"]],
            ["left", "left", "right", "right"]))
    return ("<div style='background:#f6f8fa;border-radius:8px;padding:14px 18px;margin:14px 0'>"
            f"<h2 style='margin:0 0 8px'>Dự báo phiên {esc(d['today'])}</h2>{box}{drv}"
            f"<p style='margin:10px 0 0;color:{GREY};font-size:13px'>{esc(p.get('reliability_text', ''))}</p>"
            f"<p style='margin:6px 0 0;color:{RED};font-size:12px'>Đây là ước lượng xác suất từ dữ liệu "
            "quá khứ, không phải lời khuyên đầu tư. Giá thực tế có thể vượt ngoài biên độ, đặc biệt khi "
            "có tin tức bất ngờ.</p></div>")


def tables_html(d, track) -> str:
    t, f = d["technical"], d["fundamentals"]
    parts = []

    lv = t["levels"]
    parts.append("<h3>Các mức giá chính</h3>" + _table(
        ["Kháng cự (trên giá)", "Giá", "Hỗ trợ (dưới giá)", "Giá"],
        [(esc(lv["above"][i][0]) if i < len(lv["above"]) else "", f_px(lv["above"][i][1]) if i < len(lv["above"]) else "",
          esc(lv["below"][i][0]) if i < len(lv["below"]) else "", f_px(lv["below"][i][1]) if i < len(lv["below"]) else "")
         for i in range(3)], ["left", "right", "left", "right"]))

    r = t["returns"]
    parts.append("<h3>Hiệu suất và chỉ báo</h3>" + _table(
        ["1 ngày", "5 ngày", "1 tháng", "3 tháng", "6 tháng", "1 năm"],
        [tuple(col(r[k]) for k in ("1d", "5d", "1m", "3m", "6m", "1y"))], ["right"] * 6))
    v, b, m = t["volatility"], t["bollinger"], t["macd"]
    vol = t["volume"]
    parts.append(_table(
        ["Chỉ báo", "Giá trị"],
        [("Xu hướng", esc(t["trend"])),
         ("RSI14 / MACD hist", f"{t['rsi14']:.0f} / {m['hist']:+.2f}"),
         ("Bollinger %B / độ nén", f"{b['pct_b']:.2f} / phân vị {b['bandwidth_pctile']:.0%} (thấp = nén chặt)"),
         ("ATR14", f"{f_px(v['atr14'])} ({v['atr_pct']:.1%} giá)"),
         ("Biến động 20 phiên / EWMA (năm)", f"{v['realized_20d_ann']:.0%} / {v['ewma_ann']:.0%} "
                                              f"(phân vị 1 năm: {v['pctile_1y']:.0%})"),
         ("Khối lượng hôm qua / 20 phiên", f"{f_n(vol['ratio_1d_vs_20d'], 2)}x; 5d/60d {f_n(vol['ratio_5d_vs_60d'], 2)}x"),
         ("OBV 20 phiên", esc(vol["obv_trend_20d"]) + (" (phân kỳ với giá)" if vol["obv_diverges_from_price"] else "")),
         ("So với đỉnh / đáy 52 tuần", f"{f_pct(t['range']['from_high'])} / {f_pct(t['range']['from_low'])}")]
        + ([("Sức mạnh so với TOPIX 1T/3T/6T", " / ".join(
            f_pct(t["relative_strength_vs_topix"][k]) for k in ("1m", "3m", "6m")))]
           if t.get("relative_strength_vs_topix") else [])))

    q = f["quarters"]
    if q:
        parts.append("<h3>Kết quả kinh doanh theo quý</h3>" + _table(
            ["Quý", "Doanh thu", "YoY", "LN hoạt động", "YoY", "Biên HĐ", "LN ròng"],
            [(esc(x["period"]), oku(x["revenue"]), col(x["rev_yoy"]), oku(x["op_income"]),
              col(x["op_yoy"]), f_pct(x["op_margin"]).replace("+", ""), oku(x["net_income"])) for x in q],
            ["left"] + ["right"] * 6))
    val = f["valuation"]
    an = f["analyst"]
    vrows = [("PER (trailing / forward)", f"{f_n(val['trailingPE'])} / {f_n(val['forwardPE'])}"),
             ("PBR / EV/EBITDA", f"{f_n(val['priceToBook'], 2)} / {f_n(val['enterpriseToEbitda'])}"),
             ("ROE / biên lợi nhuận ròng", f"{f_pct(val['returnOnEquity']).replace('+', '')} / "
                                           f"{f_pct(val['profitMargins']).replace('+', '')}"),
             ("Nợ/vốn (%) / hệ số thanh toán hiện hành", f"{f_n(val['debtToEquity'])} / {f_n(val['currentRatio'], 2)}"),
             ("Cổ tức / dòng tiền tự do 4 quý", f"{f_pct(val['dividend_yield']).replace('+', '')} / {oku(f['fcf_ttm'])}")]
    if an:
        vrows.append(("Phân tích viên", esc(", ".join(f"{k}: {v}" for k, v in an.items()))))
    parts.append("<h3>Định giá và chất lượng</h3>" + _table(["Chỉ tiêu", "Giá trị"], vrows))

    if d["peers"]:
        me = {"code": d["code"], "name": d["name"], "r1d": r["1d"], "r5d": r["5d"], "r1m": r["1m"],
              "r3m": r["3m"], "PER": val["trailingPE"], "PBR": val["priceToBook"], "ROE": val["returnOnEquity"]}
        rows = []
        for i, x in enumerate([me] + d["peers"]):
            nm = f"<b>{esc(x['code'])} {esc(x['name'][:18])}</b>" if i == 0 else f"{esc(x['code'])} {esc(x['name'][:18])}"
            rows.append((nm, col(x["r1d"]), col(x["r5d"]), col(x["r1m"]), col(x["r3m"]),
                         f_n(x["PER"]), f_n(x["PBR"], 2), f_pct(x["ROE"]).replace("+", "")))
        parts.append("<h3>So sánh với nhóm ngành</h3>" + _table(
            ["Mã", "1N", "5N", "1T", "3T", "PER", "PBR", "ROE"], rows, ["left"] + ["right"] * 7))

    if d["news"]:
        parts.append("<h3>Tin mới</h3><ul>" + "".join(
            f"<li>{esc(n['title'])} <i style='color:{GREY}'>({esc(n['publisher'])}, {esc(n['time'])} JST)</i></li>"
            for n in d["news"]) + "</ul>")

    if track["n"]:
        rows = []
        for dt, p in track["rows"]:
            hit = "đúng" if (p.get("mu_raw", 0) > 0) == (p["actual"] > 0) else "sai"
            inside = abs(p["actual"] - p.get("mu", 0)) <= (p.get("sigma") or 0)
            rows.append((esc(dt), f_pct(p.get("mu_raw"), 2), col(p["actual"], 2), hit, "trong" if inside else "ngoài"))
        parts.append(
            f"<h3>Độ chính xác dự báo thực tế (từ khi chạy hệ thống, {track['n']} phiên)</h3>"
            f"<p>Đúng hướng: <b>{track['dir_acc']:.0%}</b> (tỷ lệ phiên tăng thực tế {track['up_rate']:.0%}); "
            f"giá nằm trong biên độ 68%: <b>{track['cov68']:.0%}</b> (kỳ vọng ~68%); "
            f"sai số tuyệt đối trung bình {track['mae_pred']:.2%} so với {track['mae_zero']:.2%} nếu dự báo 0%. "
            f"Mẫu còn nhỏ nên chỉ mang tính tham khảo.</p>"
            + _table(["Phiên", "Dự báo thô", "Thực tế", "Hướng", "Biên 68%"], rows,
                     ["left", "right", "right", "left", "left"]))
    else:
        parts.append("<h3>Độ chính xác dự báo thực tế</h3><p style='color:#57606a'>Chưa có dữ liệu: "
                     "hệ thống bắt đầu lưu dự báo từ hôm nay và sẽ đối chiếu với kết quả các ngày sau.</p>")
    return "".join(parts)


def build_html(d, narrative, track, has_chart) -> str:
    chart = ("<img src='cid:chart' alt='chart' style='max-width:100%;margin:10px 0'>" if has_chart else "")
    return (
        "<html><body style=\"font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:800px;"
        "margin:auto;color:#24292f\">"
        f"<h1 style='font-size:22px;margin-bottom:2px'>Phân tích chuyên sâu: {esc(d['name'])} ({esc(d['code'])})</h1>"
        f"<p style='color:{GREY};margin-top:0'>{esc(d.get('sector') or '')} {('| ' + esc(d['industry'])) if d.get('industry') else ''}"
        f" &middot; dữ liệu đến phiên {esc(d['session_prev_date'])} &middot; dành cho phiên {esc(d['today'])}</p>"
        + prediction_html(d) + chart + md_to_html(narrative) + tables_html(d, track)
        + f"<p style='color:{GREY};font-size:12px;margin-top:24px'>Nguồn dữ liệu: Yahoo Finance (không chính thức, "
          "có thể thiếu hoặc trễ). Công cụ hỗ trợ phân tích, không phải lời khuyên đầu tư.</p></body></html>")


def build_text(d, narrative) -> str:
    p = d["prediction"]
    head = [f"PHÂN TÍCH CHUYÊN SÂU {d['name']} ({d['code']}), phiên {d['today']}"]
    if p.get("range68"):
        head.append(f"Biên độ 68%: {f_px(p['range68'][0])} đến {f_px(p['range68'][1])}; "
                    f"xác suất tăng {p['p_up']:.0%}")
    head.append(p.get("reliability_text", ""))
    return "\n".join(head) + "\n\n" + narrative


# ----------------------------------------------------------------------------
def build_email(code: str = "6976", market=None, now: datetime = None) -> dict:
    now = now or datetime.now(JST)
    d, h, preds, track = collect(code, now)
    narrative = llm_narrative(d)
    png = make_chart(h, d)
    subject = f"[JP Deep] {d['name']} ({code}) | dự báo phiên {d['today']}"
    return {
        "subject": subject,
        "html": build_html(d, narrative, track, png is not None),
        "text": build_text(d, narrative),
        "images": {"chart": png} if png else {},
        "on_sent": lambda: save_predictions(preds),
        "data": d,
    }


if __name__ == "__main__":
    code = sys.argv[1] if len(sys.argv) > 1 else "6976"
    mail = build_email(code)
    with open(f"deep_{code}.html", "w", encoding="utf-8") as fh:
        fh.write(mail["html"].replace("cid:chart", "chart.png"))
    if mail["images"]:
        with open("chart.png", "wb") as fh:
            fh.write(mail["images"]["chart"])
    print(mail["text"][:1500])
    print(f"\nĐã lưu deep_{code}.html")
