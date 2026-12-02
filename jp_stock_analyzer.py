"""
Hệ thống phân tích & nhận xét cổ phiếu Nhật Bản (MVP)
Kết hợp: điểm dài hạn (cơ bản) + điểm ngắn hạn (kỹ thuật) + nhận xét bằng LLM.

Cài đặt:
    pip install yfinance pandas numpy anthropic

Chạy:
    python jp_stock_analyzer.py                    # dùng danh sách mặc định
    python jp_stock_analyzer.py 7203 6758 8306     # mã tự chọn (không cần đuôi .T)

Đặt biến môi trường ANTHROPIC_API_KEY để bật nhận xét bằng Claude.
Nếu không có, hệ thống dùng nhận xét theo luật (rule-based).

Lưu ý: chỉ là công cụ hỗ trợ phân tích, không phải lời khuyên đầu tư.
"""

import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
DEFAULT_TICKERS = [
    "7203", "6758", "8306", "9984", "6861", "9432", "8035", "6501",
    "7974", "4063", "8058", "9983", "6098", "4519", "8001",
]  # Toyota, Sony, MUFG, SoftBank G, Keyence, NTT, TEL, Hitachi, Nintendo, ...

WEIGHT_LONG = 0.6   # trọng số điểm dài hạn trong điểm tổng hợp
WEIGHT_SHORT = 0.4  # trọng số điểm ngắn hạn
LLM_MODEL = "claude-sonnet-5-5"


# ----------------------------------------------------------------------------
# Tiện ích chấm điểm
# ----------------------------------------------------------------------------
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def scale(x, lo, hi, invert=False):
    """Quy đổi x về thang 0-100 tuyến tính giữa lo (0 điểm) và hi (100 điểm)."""
    if not _ok(x):
        return None
    s = (x - lo) / (hi - lo)
    s = min(max(s, 0.0), 1.0)
    return (1 - s) * 100 if invert else s * 100


def avg(values):
    vals = [v for v in values if _ok(v)]
    return float(np.mean(vals)) if vals else None


# ----------------------------------------------------------------------------
# Chỉ báo kỹ thuật
# ----------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_hist(close: pd.Series) -> pd.Series:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    return macd - macd.ewm(span=9, adjust=False).mean()


def technical_metrics(hist: pd.DataFrame) -> dict:
    close = hist["Close"].dropna()
    if len(close) < 210:
        return {}
    last = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    ret = close.pct_change().dropna()
    roll_max = close.cummax()
    return {
        "price": last,
        "sma50": sma50,
        "sma200": sma200,
        "rsi14": float(rsi(close).iloc[-1]),
        "macd_hist": float(macd_hist(close).iloc[-1]),
        "mom_6m": float(close.iloc[-1] / close.iloc[-126] - 1),
        # động lượng 12-1: bỏ tháng gần nhất để tránh nhiễu đảo chiều ngắn hạn
        "mom_12_1": float(close.iloc[-21] / close.iloc[-252] - 1) if len(close) >= 252 else None,
        "vol_annual": float(ret.tail(252).std() * math.sqrt(252)),
        "drawdown": float(close.iloc[-1] / roll_max.iloc[-1] - 1),
        "avg_value_traded_jpy": float((hist["Close"] * hist["Volume"]).tail(60).mean()),
    }


# ----------------------------------------------------------------------------
# Chấm điểm
# ----------------------------------------------------------------------------
def long_term_scores(info: dict, price: float) -> dict:
    roe = info.get("returnOnEquity")
    margin = info.get("profitMargins")
    de = info.get("debtToEquity")           # yfinance trả về dạng % (80 = 0.8x)
    per = info.get("trailingPE")
    pbr = info.get("priceToBook")
    rev_g = info.get("revenueGrowth")
    eps_g = info.get("earningsGrowth")
    div_rate = info.get("dividendRate")
    payout = info.get("payoutRatio")
    fcf = info.get("freeCashflow")
    mcap = info.get("marketCap")

    div_yield = (div_rate / price) if _ok(div_rate) and price else None
    fcf_yield = (fcf / mcap) if _ok(fcf) and _ok(mcap) and mcap else None

    quality = avg([
        scale(roe, 0.03, 0.18),
        scale(margin, 0.02, 0.20),
        scale(de, 150, 30, ) if _ok(de) else None,
    ])
    # PER thấp / PBR thấp / FCF yield cao => rẻ (PER âm bị loại)
    value = avg([
        scale(per, 30, 8, ) if _ok(per) and per > 0 else None,
        scale(pbr, 3.0, 0.8),
        scale(fcf_yield, 0.0, 0.07),
    ])
    growth = avg([scale(rev_g, 0.0, 0.12), scale(eps_g, 0.0, 0.20)])
    dividend = avg([
        scale(div_yield, 0.01, 0.04),
        scale(payout, 0.8, 0.3) if _ok(payout) and payout > 0 else None,
    ])
    return {
        "quality": quality, "value": value, "growth": growth, "dividend": dividend,
        "raw": {"ROE": roe, "profit_margin": margin, "debt_to_equity_pct": de,
                "PER": per, "PBR": pbr, "FCF_yield": fcf_yield,
                "revenue_growth": rev_g, "EPS_growth": eps_g,
                "dividend_yield": div_yield, "payout_ratio": payout},
    }


def short_term_score(t: dict):
    """Điểm kỹ thuật 0-100 theo cách cộng điểm đơn giản, dễ giải thích."""
    if not t:
        return None
    pts = 0.0
    pts += 20 if t["price"] > t["sma200"] else 0           # xu hướng dài
    pts += 15 if t["price"] > t["sma50"] else 0            # xu hướng trung
    pts += 10 if t["sma50"] > t["sma200"] else 0           # golden-cross state
    pts += 15 if t["macd_hist"] > 0 else 0                 # động lượng MACD
    r = t["rsi14"]                                         # RSI: vùng khỏe 45-65
    pts += 20 if 45 <= r <= 65 else (10 if 35 <= r < 45 or 65 < r <= 72 else 0)
    pts += (scale(t["mom_6m"], -0.10, 0.25) or 0) * 0.20   # tối đa 20 điểm
    return min(pts, 100.0)


def combine(long_score, short_score):
    if not _ok(long_score) or not _ok(short_score):
        return avg([long_score, short_score])
    return WEIGHT_LONG * long_score + WEIGHT_SHORT * short_score


def signal(long_score, short_score) -> str:
    if not _ok(long_score) or not _ok(short_score):
        return "Không đủ dữ liệu"
    if long_score >= 65 and short_score >= 55:
        return "TÍCH LŨY: nền tảng tốt, xu hướng ủng hộ"
    if long_score >= 65:
        return "THEO DÕI: nền tảng tốt nhưng kỹ thuật yếu, chờ điểm vào"
    if short_score >= 65:
        return "NGẮN HẠN: kỹ thuật tốt nhưng nền tảng trung bình/yếu, thận trọng"
    if long_score < 45 and short_score < 45:
        return "TRÁNH: cả nền tảng lẫn kỹ thuật đều yếu"
    return "TRUNG LẬP"


# ----------------------------------------------------------------------------
# Cờ cảnh báo đặc thù Nhật Bản
# ----------------------------------------------------------------------------
def japan_flags(info: dict, raw: dict, tech: dict) -> list:
    flags = []
    pbr, roe = raw.get("PBR"), raw.get("ROE")
    if _ok(pbr) and pbr < 1:
        flags.append("PBR < 1: nằm trong diện TSE yêu cầu cải thiện hiệu quả vốn; "
                     "cần xem công ty có kế hoạch mua lại cổ phiếu/tăng cổ tức không")
    if _ok(pbr) and pbr < 1 and _ok(roe) and roe < 0.08:
        flags.append("PBR thấp đi kèm ROE thấp: có thể là 'bẫy giá trị'")
    sector = (info.get("sector") or "")
    if sector in ("Consumer Cyclical", "Technology", "Industrials"):
        flags.append("Nhóm thiên xuất khẩu: lợi nhuận nhạy với tỷ giá USD/JPY")
    if tech and tech.get("avg_value_traded_jpy", 1e12) < 3e8:
        flags.append("Thanh khoản thấp (GTGD bình quân < 300 triệu yên/ngày)")
    return flags


# ----------------------------------------------------------------------------
# Đối tượng kết quả
# ----------------------------------------------------------------------------
@dataclass
class StockReport:
    code: str
    name: str
    sector: str
    long_score: float = None
    short_score: float = None
    total_score: float = None
    signal: str = ""
    sub_scores: dict = field(default_factory=dict)
    fundamentals: dict = field(default_factory=dict)
    technicals: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    commentary: str = ""
    # --- phân tích theo phiên ---
    last_date: str = ""          # ngày của phiên giao dịch gần nhất
    ret_1d: float = None         # % thay đổi của phiên gần nhất
    vol_ratio: float = None      # khối lượng / trung bình 20 phiên
    priority: float = 0.0        # mức đáng chú ý (để sắp xếp)
    events: list = field(default_factory=list)   # [(tone, text)]
    news: list = field(default_factory=list)     # [{title, publisher, time}]
    prev: dict = field(default_factory=dict)     # trạng thái phiên trước (từ state.json)


def analyze(code: str, with_extras: bool = True) -> StockReport:
    symbol = f"{code}.T"
    tk = yf.Ticker(symbol)
    info = tk.info or {}
    hist = tk.history(period="2y", auto_adjust=True)

    tech = technical_metrics(hist) if not hist.empty else {}
    price = tech.get("price") or info.get("currentPrice")
    lt = long_term_scores(info, price)
    long_score = weighted(
        {"quality": 0.35, "value": 0.30, "growth": 0.20, "dividend": 0.15}, lt)
    short_score = short_term_score(tech)

    rep = StockReport(
        code=code,
        name=info.get("shortName") or info.get("longName") or symbol,
        sector=info.get("sector") or "N/A",
        long_score=long_score,
        short_score=short_score,
        total_score=combine(long_score, short_score),
        signal=signal(long_score, short_score),
        sub_scores={k: lt[k] for k in ("quality", "value", "growth", "dividend")},
        fundamentals=lt["raw"],
        technicals=tech,
        flags=japan_flags(info, lt["raw"], tech),
    )
    try:  # lớp sự kiện theo phiên; lỗi ở đây không được làm hỏng phần còn lại
        import daily_events
        daily_events.enrich(rep, hist, tk, info, with_extras=with_extras)
    except Exception as e:
        print(f"[events] {code}: {e}")
    return rep


def weighted(weights: dict, scores: dict):
    """Trung bình có trọng số, tự bỏ các thành phần thiếu dữ liệu và chuẩn hoá lại."""
    num = den = 0.0
    for k, w in weights.items():
        v = scores.get(k)
        if _ok(v):
            num += v * w
            den += w
    return num / den if den else None


# ----------------------------------------------------------------------------
# Nhận xét bằng ngôn ngữ tự nhiên
# ----------------------------------------------------------------------------
def _delta(r: StockReport):
    p = (r.prev or {}).get("total")
    return r.total_score - p if _ok(r.total_score) and _ok(p) else None


def rule_based_comment(r: StockReport) -> str:
    f, t = r.fundamentals, r.technicals
    parts = []
    if r.last_date and _ok(r.ret_1d):
        parts.append(f"Phiên {r.last_date}: {r.ret_1d:+.1%}.")
    if r.events:
        parts.append("Sự kiện: " + "; ".join(e[1] for e in r.events) + ".")
    elif r.last_date:
        parts.append("Không có biến động kỹ thuật đáng chú ý.")
    if r.news:
        parts.append("Tin mới: " + "; ".join(n["title"] for n in r.news[:2]) + ".")
    d = _delta(r)
    parts.append(f"Điểm tổng hợp {fmt(r.total_score)}/100"
                 + (f" ({d:+.0f} so với phiên trước)" if d is not None else "")
                 + f", dài hạn {fmt(r.long_score)}, ngắn hạn {fmt(r.short_score)}. {r.signal}.")
    if t:
        trend = "trên" if t["price"] > t["sma200"] else "dưới"
        parts.append(f"Giá đang {trend} MA200, RSI {t['rsi14']:.0f}.")
    parts.extend(f"Lưu ý: {x}." for x in r.flags)
    return " ".join(parts)


def llm_comment(r: StockReport, market=None) -> str:
    """Bản tin sáng: tập trung vào điều VỪA thay đổi. Số liệu do code tính, LLM chỉ diễn giải."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return rule_based_comment(r)
    try:
        import anthropic
        client = anthropic.Anthropic()
        d = _delta(r)
        payload = {
            "ma": r.code, "ten": r.name, "nganh": r.sector,
            "phien_gan_nhat": r.last_date,
            "bien_dong_1_phien": r.ret_1d,
            "khoi_luong_so_voi_tb20": r.vol_ratio,
            "su_kien": [{"loai": tone, "noi_dung": text} for tone, text in r.events],
            "tin_tuc": r.news,
            "boi_canh_thi_truong": market or [],
            "diem": {"tong_hop": r.total_score, "dai_han": r.long_score,
                     "ngan_han": r.short_score, "thay_doi_tong_so_voi_phien_truoc": d,
                     "tin_hieu_truoc": (r.prev or {}).get("signal"), "tin_hieu_nay": r.signal},
            "co_ban": r.fundamentals, "ky_thuat": r.technicals,
            "canh_bao_dac_thu_nhat": r.flags,
        }
        msg = client.messages.create(
            model=LLM_MODEL,
            max_tokens=600,
            system=(
                "Bạn là chuyên viên phân tích cổ phiếu Nhật Bản viết bản tin buổi sáng trước giờ "
                "mở cửa. Viết tiếng Việt, 100-150 từ, theo thứ tự: (1) điều gì đã THAY ĐỔI ở phiên "
                "gần nhất (dựa trên su_kien, bien_dong_1_phien, tin_tuc); (2) điều đó tác động thế "
                "nào tới luận điểm dài hạn và góc nhìn ngắn hạn; (3) điều cần theo dõi trong phiên "
                "hôm nay, gắn với boi_canh_thi_truong (chỉ nhắc tỷ giá nếu cổ phiếu thiên xuất khẩu "
                "và USD/JPY biến động rõ). CHỈ dùng dữ liệu trong JSON; không bịa số liệu. Không khẳng "
                "định nguyên nhân của biến động nếu tin tức không nêu rõ, hãy nói 'chưa rõ nguyên "
                "nhân'. Nếu su_kien và tin_tuc đều trống, chỉ viết 1-2 câu rằng không có thay đổi "
                "đáng kể và đừng nhắc lại các chỉ số cơ bản. Không đưa ra khuyến nghị mua/bán tuyệt đối."
            ),
            messages=[{"role": "user",
                       "content": json.dumps(payload, ensure_ascii=False, default=str)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()
    except Exception as e:  # lỗi mạng/key => quay về rule-based
        return rule_based_comment(r) + f" (LLM lỗi: {e})"


def fmt(x, nd=0):
    return "N/A" if not _ok(x) else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------
# Chạy chính
# ----------------------------------------------------------------------------
def main():
    codes = sys.argv[1:] or DEFAULT_TICKERS
    reports = []
    for c in codes:
        try:
            print(f"Đang phân tích {c}...")
            reports.append(analyze(c))
        except Exception as e:
            print(f"  Bỏ qua {c}: {e}")

    reports.sort(key=lambda r: (r.total_score is None, -(r.total_score or 0)))

    table = pd.DataFrame([{
        "Mã": r.code, "Tên": r.name[:22], "Dài hạn": fmt(r.long_score),
        "Ngắn hạn": fmt(r.short_score), "Tổng": fmt(r.total_score), "Tín hiệu": r.signal,
    } for r in reports])
    print("\n" + table.to_string(index=False))

    lines = ["# Báo cáo phân tích cổ phiếu Nhật Bản\n",
             "_Công cụ hỗ trợ phân tích, không phải lời khuyên đầu tư._\n",
             table.to_markdown(index=False) if hasattr(table, "to_markdown") else table.to_string(index=False),
             ""]
    for r in reports:
        r.commentary = llm_comment(r)
        lines += [f"## {r.name} ({r.code})", r.commentary, ""]

    with open("report.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\nĐã lưu báo cáo vào report.md")


if __name__ == "__main__":
    main()
