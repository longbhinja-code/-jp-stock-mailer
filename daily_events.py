"""
Lớp phân tích theo phiên: điều gì VỪA thay đổi ở từng cổ phiếu và ở thị trường.

- detect_events(): biến động giá, khối lượng đột biến, gap, cắt MA, golden/death cross,
  RSI vào/ra vùng quá mua/quá bán, MACD đảo chiều, đỉnh/đáy 52 tuần.
- upcoming_events(): kết quả kinh doanh / ngày giao dịch không hưởng cổ tức sắp tới (<= 7 ngày).
- fetch_news(): tiêu đề tin trong 48 giờ gần nhất từ Yahoo Finance (có thể thưa với mã Nhật).
- market_snapshot(): Nikkei, TOPIX (qua ETF 1306), S&P 500, Nasdaq, USD/JPY.

Mỗi sự kiện là tuple (tone, text) với tone in {"pos", "neg", "neutral"}.
"""

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import yfinance as yf

import jp_stock_analyzer as jsa

JST = ZoneInfo("Asia/Tokyo")

MARKET_SYMBOLS = [
    ("Nikkei 225", "^N225"),
    ("TOPIX (qua ETF 1306)", "1306.T"),
    ("S&P 500 (Mỹ)", "^GSPC"),
    ("Nasdaq (Mỹ)", "^IXIC"),
    ("USD/JPY", "JPY=X"),
]


def _crossed(prev_a, prev_b, a, b) -> int:
    """+1 nếu a vừa cắt lên trên b, -1 nếu cắt xuống dưới, 0 nếu không."""
    if prev_a <= prev_b and a > b:
        return 1
    if prev_a >= prev_b and a < b:
        return -1
    return 0


def detect_events(h) -> dict:
    """h: DataFrame có cột Open, Close, Volume (đã bỏ dòng thiếu Close)."""
    close, vol = h["Close"], h["Volume"]
    if len(close) < 30:
        return {}
    ret = close.pct_change()
    ret_1d = float(ret.iloc[-1])
    sigma = float(ret.iloc[-61:-1].std())  # biến động thường ngày, không tính phiên cuối
    z = ret_1d / sigma if sigma and sigma > 0 else 0.0
    ev = []

    if abs(ret_1d) >= max(0.03, 2 * sigma):
        up = ret_1d > 0
        ev.append(("pos" if up else "neg",
                   f"{'Tăng' if up else 'Giảm'} mạnh {ret_1d:+.1%} trong phiên "
                   f"(gấp {abs(z):.1f} lần biến động thường ngày)"))

    base = float(vol.iloc[-21:-1].mean()) if len(vol) > 21 else 0.0
    vol_ratio = float(vol.iloc[-1]) / base if base > 0 else None
    if vol_ratio and vol_ratio >= 2:
        tone = "pos" if ret_1d > 0.005 else "neg" if ret_1d < -0.005 else "neutral"
        ev.append((tone, f"Khối lượng gấp {vol_ratio:.1f} lần trung bình 20 phiên"))

    if "Open" in h:
        gap = float(h["Open"].iloc[-1] / close.iloc[-2] - 1)
        if abs(gap) >= 0.02:
            ev.append(("pos" if gap > 0 else "neg",
                       f"Gap {'tăng' if gap > 0 else 'giảm'} {gap:+.1%} lúc mở cửa"))

    for n in (50, 200):
        if len(close) > n:
            ma = close.rolling(n).mean()
            c = _crossed(close.iloc[-2], ma.iloc[-2], close.iloc[-1], ma.iloc[-1])
            if c > 0:
                ev.append(("pos", f"Vượt lên trên MA{n}"))
            elif c < 0:
                ev.append(("neg", f"Thủng xuống dưới MA{n}"))

    if len(close) > 200:
        m50, m200 = close.rolling(50).mean(), close.rolling(200).mean()
        c = _crossed(m50.iloc[-2], m200.iloc[-2], m50.iloc[-1], m200.iloc[-1])
        if c > 0:
            ev.append(("pos", "Golden cross (MA50 cắt lên MA200)"))
        elif c < 0:
            ev.append(("neg", "Death cross (MA50 cắt xuống MA200)"))

    r = jsa.rsi(close)
    p, c = r.iloc[-2], r.iloc[-1]
    if p < 70 <= c:
        ev.append(("neg", f"RSI vượt 70 ({c:.0f}): vùng quá mua, rủi ro điều chỉnh ngắn hạn"))
    elif p >= 70 > c:
        ev.append(("neutral", f"RSI rời vùng quá mua ({c:.0f})"))
    elif p > 30 >= c:
        ev.append(("neutral", f"RSI xuống dưới 30 ({c:.0f}): vùng quá bán"))
    elif p < 30 <= c:
        ev.append(("pos", f"RSI thoát vùng quá bán ({c:.0f})"))

    m = jsa.macd_hist(close)
    if m.iloc[-2] <= 0 < m.iloc[-1]:
        ev.append(("pos", "MACD cắt lên đường tín hiệu"))
    elif m.iloc[-2] >= 0 > m.iloc[-1]:
        ev.append(("neg", "MACD cắt xuống đường tín hiệu"))

    if len(close) >= 253:
        hi, lo = close.iloc[-253:-1].max(), close.iloc[-253:-1].min()
        if close.iloc[-1] > hi:
            ev.append(("pos", "Đóng cửa cao nhất 52 tuần"))
        elif close.iloc[-1] < lo:
            ev.append(("neg", "Đóng cửa thấp nhất 52 tuần"))

    return {"ret_1d": ret_1d, "vol_ratio": vol_ratio, "events": ev,
            "priority": abs(z) + 0.5 * len(ev)}


def _to_date(d):
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, (int, float)):
        return datetime.fromtimestamp(d, JST).date()
    return None


def upcoming_events(tk, info=None, today=None, horizon=7) -> list:
    today = today or datetime.now(JST).date()
    out = []
    try:
        cal = tk.calendar
        cal = cal if isinstance(cal, dict) else {}
        e = cal.get("Earnings Date")
        e = e[0] if isinstance(e, (list, tuple)) and e else e
        d = _to_date(e)
        if d and 0 <= (d - today).days <= horizon:
            out.append(("neutral", f"Dự kiến công bố kết quả kinh doanh ngày {d} "
                                   f"(còn {(d - today).days} ngày)"))
        x = cal.get("Ex-Dividend Date") or (info or {}).get("exDividendDate")
        d = _to_date(x)
        if d and 0 <= (d - today).days <= horizon:
            out.append(("neutral", f"Ngày giao dịch không hưởng cổ tức {d} "
                                   f"(còn {(d - today).days} ngày)"))
    except Exception:
        pass
    return out


def _parse_time(v):
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(v, timezone.utc)
        if isinstance(v, str):
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        pass
    return None


def fetch_news(tk, max_items=3, max_age_hours=48) -> list:
    """Hỗ trợ cả hai định dạng của yfinance (phẳng và lồng trong 'content')."""
    try:
        items = tk.news or []
    except Exception:
        return []
    now = datetime.now(timezone.utc)
    out = []
    for it in items:
        c = it.get("content") or it
        title = c.get("title")
        t = _parse_time(c.get("pubDate") or it.get("providerPublishTime"))
        if not title or not t:
            continue
        if now - t > timedelta(hours=max_age_hours):
            continue
        prov = c.get("provider")
        publisher = (prov.get("displayName") if isinstance(prov, dict) else None) \
            or it.get("publisher") or ""
        out.append({"title": title.strip(), "publisher": publisher,
                    "time": t.astimezone(JST).strftime("%m-%d %H:%M")})
        if len(out) >= max_items:
            break
    return out


def enrich(rep, hist, tk, info, with_extras=True):
    """Gắn sự kiện theo phiên (và tuỳ chọn tin tức, lịch công bố) vào StockReport."""
    h = hist.dropna(subset=["Close"])
    if len(h) < 30:
        return
    d = detect_events(h)
    rep.last_date = h.index[-1].strftime("%Y-%m-%d")
    rep.ret_1d = d["ret_1d"]
    rep.vol_ratio = d["vol_ratio"]
    rep.priority = d["priority"]
    rep.events = list(d["events"])
    if with_extras:
        rep.events += upcoming_events(tk, info)
        rep.news = fetch_news(tk)
        rep.priority += 0.5 * len(rep.news)


def add_extras(rep):
    """Bổ sung tin tức + lịch công bố cho mã đã được chọn (tránh gọi cho cả rổ quét)."""
    try:
        tk = yf.Ticker(f"{rep.code}.T")
        rep.events = rep.events + upcoming_events(tk)
        rep.news = fetch_news(tk)
    except Exception as e:
        print(f"[extras] {rep.code}: {e}")


def market_snapshot() -> list:
    out = []
    for name, sym in MARKET_SYMBOLS:
        try:
            c = yf.Ticker(sym).history(period="10d")["Close"].dropna()
            if len(c) < 2:
                continue
            out.append({"name": name, "symbol": sym, "last": float(c.iloc[-1]),
                        "chg": float(c.iloc[-1] / c.iloc[-2] - 1),
                        "date": c.index[-1].strftime("%Y-%m-%d")})
        except Exception as e:
            print(f"[market] {sym}: {e}")
    return out
