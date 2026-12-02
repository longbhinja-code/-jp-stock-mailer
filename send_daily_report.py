"""
Bản tin cổ phiếu Nhật buổi sáng: phân tích theo phiên + gửi email.

Biến môi trường:
    SMTP_USER, SMTP_PASSWORD, MAIL_TO   thông tin gửi mail (Gmail: dùng App Password)
    SMTP_HOST (smtp.gmail.com), SMTP_PORT (465)
    WATCHLIST       mã theo dõi, vd: 7203,6758,8306
    SUGGEST_N       số mã gợi ý ngoài danh sách (mặc định 5, 0 = tắt)
    MAX_DETAIL      số mã biến động tối đa được viết nhận xét chi tiết (mặc định 8)
    SEND_AT         giờ gửi theo JST (mặc định 08:00); MAX_WAIT_MIN: chờ tối đa (mặc định 120)
    ANTHROPIC_API_KEY  (tuỳ chọn) bật nhận xét bằng Claude
    FORCE_SEND=1    gửi ngay, kể cả ngày nghỉ (dùng khi thử nghiệm)
"""

import html
import json
import os
import smtplib
import sys
import time
from datetime import datetime
from email.message import EmailMessage
from zoneinfo import ZoneInfo

import daily_events
import jp_stock_analyzer as jsa
import screener

JST = ZoneInfo("Asia/Tokyo")
STATE_FILE = os.getenv("STATE_FILE", "state.json")
esc = html.escape


# ----------------------------------------------------------------------------
# Lịch & trạng thái
# ----------------------------------------------------------------------------
def is_market_day(now: datetime) -> bool:
    if now.weekday() >= 5:
        return False
    try:
        import jpholiday
        if jpholiday.is_holiday(now.date()):
            return False
    except ImportError:
        pass
    return True


def sig_key(sig: str) -> str:
    return sig.split(":")[0].strip()


def load_state() -> dict:
    try:
        with open(STATE_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ValueError):
        return {}


def norm_prev(x) -> dict:
    """Tương thích state.json cũ (chỉ lưu chuỗi tín hiệu)."""
    return {"signal": x} if isinstance(x, str) else (x or {})


def save_state(reports):
    data = {r.code: {"signal": sig_key(r.signal), "total": r.total_score,
                     "long": r.long_score, "short": r.short_score, "date": r.last_date}
            for r in reports}
    with open(STATE_FILE, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)


def diff_signals(reports):
    return [(r.code, r.name, r.prev["signal"], sig_key(r.signal))
            for r in reports if r.prev.get("signal") and r.prev["signal"] != sig_key(r.signal)]


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
TONE = {"pos": "#1a7f37", "neg": "#cf222e", "neutral": "#57606a"}


def signal_color(sig: str) -> str:
    if sig.startswith("TÍCH LŨY"):
        return TONE["pos"]
    if sig.startswith("THEO DÕI"):
        return "#9a6700"
    if sig.startswith("TRÁNH"):
        return TONE["neg"]
    return TONE["neutral"]


def pct_html(x, nd=1) -> str:
    if not jsa._ok(x):
        return "N/A"
    color = TONE["pos"] if x > 0 else TONE["neg"] if x < 0 else TONE["neutral"]
    return f"<span style='color:{color}'>{x:+.{nd}%}</span>"


def delta_txt(r) -> str:
    d = jsa._delta(r)
    return "" if d is None or abs(d) < 0.5 else f" ({d:+.0f})"


def events_html(events) -> str:
    if not events:
        return ""
    return "<ul style='margin:6px 0;padding-left:20px'>" + "".join(
        f"<li style='color:{TONE.get(t, TONE['neutral'])}'>{esc(x)}</li>" for t, x in events) + "</ul>"


def news_html(news) -> str:
    if not news:
        return ""
    return ("<div style='font-size:13px;color:#57606a'>Tin mới:<ul style='margin:4px 0;padding-left:20px'>"
            + "".join(f"<li>{esc(n['title'])} <i>({esc(n['publisher'])}, {esc(n['time'])} JST)</i></li>"
                      for n in news) + "</ul></div>")


def card(r, extra_line="") -> str:
    return (
        "<div style='border:1px solid #d0d7de;border-radius:8px;padding:12px 16px;margin:12px 0'>"
        f"<div style='font-size:16px'><b>{esc(r.name)}</b> ({esc(r.code)}) &nbsp; {pct_html(r.ret_1d)} "
        f"<span style='color:#57606a;font-size:13px'>phiên {esc(r.last_date or 'N/A')}</span></div>"
        f"<div style='font-size:13px;color:{signal_color(r.signal)}'>{esc(r.signal)}"
        f"{esc(delta_txt(r))}</div>"
        f"{('<div style=font-size:13px;color:#57606a>' + esc(extra_line) + '</div>') if extra_line else ''}"
        f"{events_html(r.events)}{news_html(r.news)}"
        f"<p style='margin:8px 0 0'>{esc(r.commentary).replace(chr(10), '<br>')}</p></div>")


def market_html(market) -> str:
    if not market:
        return ""
    rows = "".join(
        f"<tr><td>{esc(m['name'])}</td><td align='right'>{m['last']:,.2f}</td>"
        f"<td align='right'>{pct_html(m['chg'], 2)}</td>"
        f"<td style='color:#57606a'>{esc(m['date'])}</td></tr>" for m in market)
    fx = next((m for m in market if m["symbol"] == "JPY=X"), None)
    note = ""
    if fx and abs(fx["chg"]) >= 0.005:
        note = ("<p style='color:#9a6700'>USD/JPY biến động "
                f"{fx['chg']:+.2%}: "
                + ("yên yếu đi, thường có lợi cho nhóm xuất khẩu." if fx["chg"] > 0
                   else "yên mạnh lên, thường gây áp lực lên nhóm xuất khẩu.") + "</p>")
    return ("<h3>Bối cảnh thị trường</h3>"
            "<table cellpadding='4' cellspacing='0' style='border-collapse:collapse;font-size:14px'>"
            "<tr style='background:#f6f8fa;text-align:left'><th>Chỉ số</th><th align='right'>Đóng cửa</th>"
            f"<th align='right'>% phiên</th><th>Ngày</th></tr>{rows}</table>{note}")


def overview_table(reports) -> str:
    rows = "".join(
        "<tr>"
        f"<td>{esc(r.code)}</td><td>{esc(r.name[:22])}</td>"
        f"<td align='right'>{pct_html(r.ret_1d)}</td>"
        f"<td align='right'>{jsa.fmt(r.long_score)}</td><td align='right'>{jsa.fmt(r.short_score)}</td>"
        f"<td align='right'><b>{jsa.fmt(r.total_score)}</b>{esc(delta_txt(r))}</td>"
        f"<td style='color:{signal_color(r.signal)}'>{esc(sig_key(r.signal))}</td></tr>"
        for r in reports)
    return ("<h3>Tổng quan danh sách theo dõi</h3>"
            "<table cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:14px'>"
            "<tr style='background:#f6f8fa;text-align:left'><th>Mã</th><th>Tên</th><th align='right'>% phiên</th>"
            "<th align='right'>Dài hạn</th><th align='right'>Ngắn hạn</th><th align='right'>Tổng (Δ)</th>"
            f"<th>Tín hiệu</th></tr>{rows}</table>"
            "<p style='color:#57606a;font-size:12px'>Δ = thay đổi điểm tổng hợp so với phiên trước. "
            "Điểm cơ bản đổi chậm theo quý nên phần lớn Δ đến từ yếu tố kỹ thuật.</p>")


def suggestion_html(picks, scanned) -> str:
    head = "<h2 style='margin-top:32px'>Gợi ý ngoài danh sách theo dõi</h2>"
    note = (f"<p style='color:#57606a'>Quét {scanned} cổ phiếu vốn hoá lớn; giữ mã có điểm dài hạn &ge; 60, "
            "ngắn hạn &ge; 45, đủ dữ liệu, thanh khoản ổn, tối đa 2 mã mỗi ngành; ưu tiên nhẹ mã có "
            "sự kiện tích cực mới trong phiên. Đây là kết quả lọc định lượng, không phải khuyến nghị mua.</p>")
    if not picks:
        return head + note + "<p><b>Hôm nay không có mã nào đạt đủ tiêu chí.</b></p>"
    return head + note + "".join(
        card(r, f"{r.sector} | {screener.reason(r)}") for r in picks)


def build_html(reports, now, market, movers, quiet, changes, extra_html="") -> str:
    parts = [market_html(market)]

    parts.append("<h2 style='margin-top:28px'>Biến động đáng chú ý ở phiên gần nhất</h2>")
    if movers:
        parts.append("".join(card(r) for r in movers))
    else:
        parts.append("<p>Không có cổ phiếu nào trong danh sách có biến động hay sự kiện đáng chú ý.</p>")
    if quiet:
        parts.append("<p style='color:#57606a'>Không có biến động đáng kể: " + ", ".join(
            f"{esc(r.code)} ({pct_html(r.ret_1d)})" for r in quiet) + "</p>")

    if changes:
        items = "".join(f"<li><b>{esc(c)}</b> {esc(n[:24])}: {esc(a)} &rarr; <b>{esc(b)}</b></li>"
                        for c, n, a, b in changes)
        parts.append(f"<h3>Thay đổi tín hiệu so với phiên trước</h3><ul>{items}</ul>")

    parts.append(overview_table(reports))
    parts.append(extra_html)
    return (
        "<html><body style=\"font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:780px;"
        "margin:auto;color:#24292f\">"
        f"<h1 style='font-size:22px'>Bản tin cổ phiếu Nhật Bản, {now:%Y-%m-%d} (trước giờ mở cửa)</h1>"
        "<p style='color:#57606a'>Dữ liệu tính đến phiên đóng cửa gần nhất. "
        "Công cụ hỗ trợ phân tích, không phải lời khuyên đầu tư.</p>"
        + "".join(parts) + "</body></html>")


def build_text(reports, market, movers, picks) -> str:
    lines = ["BỐI CẢNH: " + "; ".join(f"{m['name']} {m['chg']:+.2%}" for m in market)] if market else []
    lines.append("=== BIẾN ĐỘNG ĐÁNG CHÚ Ý ===")
    lines += [f"[{r.code}] {r.name} {jsa.fmt((r.ret_1d or 0) * 100, 1)}%: {r.signal}\n{r.commentary}"
              for r in movers] or ["(không có)"]
    if picks:
        lines.append("=== GỢI Ý NGOÀI DANH SÁCH ===")
        lines += [f"[{r.code}] {r.name} ({screener.reason(r)})\n{r.commentary}" for r in picks]
    return "\n\n".join(lines)


# ----------------------------------------------------------------------------
# Gửi mail
# ----------------------------------------------------------------------------
def wait_until_send_time():
    send_at = os.getenv("SEND_AT") or "08:00"
    max_wait = float(os.getenv("MAX_WAIT_MIN") or 120) * 60
    hh, mm = (int(x) for x in send_at.split(":"))
    now = datetime.now(JST)
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    wait = (target - now).total_seconds()
    if wait <= 0:
        print(f"Đã quá {send_at} JST ({now:%H:%M}), gửi ngay.")
        return
    wait = min(wait, max_wait)
    print(f"Phân tích xong lúc {now:%H:%M} JST, chờ {wait/60:.1f} phút để gửi đúng {send_at} JST.")
    time.sleep(wait)


def send_mail(subject: str, html_body: str, text_body: str):
    user = os.environ["SMTP_USER"]
    password = os.environ["SMTP_PASSWORD"]
    recipients = [x.strip() for x in os.environ["MAIL_TO"].split(",") if x.strip()]
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "465"))
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    with smtplib.SMTP_SSL(host, port, timeout=30) as smtp:
        smtp.login(user, password)
        smtp.send_message(msg)


# ----------------------------------------------------------------------------
def main():
    now = datetime.now(JST)
    if not is_market_day(now) and os.getenv("FORCE_SEND") != "1":
        print(f"{now:%Y-%m-%d} là ngày nghỉ của thị trường, bỏ qua.")
        return

    codes = [c.strip() for c in os.getenv("WATCHLIST", "").split(",") if c.strip()]
    codes = codes or jsa.DEFAULT_TICKERS

    market = daily_events.market_snapshot()

    state = load_state()
    reports = []
    for c in codes:
        try:
            r = jsa.analyze(c)
            r.prev = norm_prev(state.get(c))
            reports.append(r)
        except Exception as e:
            print(f"Bỏ qua {c}: {e}", file=sys.stderr)
    if not reports:
        print("Không phân tích được mã nào, không gửi mail.", file=sys.stderr)
        sys.exit(1)

    # mã có sự kiện/tin tức được đưa lên đầu; mã yên tĩnh gom gọn
    reports.sort(key=lambda r: -(r.priority or 0))
    max_detail = int(os.getenv("MAX_DETAIL") or 8)
    active = [r for r in reports if r.events or r.news]
    movers = active[:max_detail]
    quiet = [r for r in reports if r not in movers]
    for r in movers:
        r.commentary = jsa.llm_comment(r, market)
    for r in quiet:
        r.commentary = jsa.rule_based_comment(r)

    picks, scanned = [], 0
    n_suggest = int(os.getenv("SUGGEST_N") or 5)
    if n_suggest > 0:
        try:
            picks, scanned = screener.find_candidates(exclude=codes, n=n_suggest)
            for r in picks:
                r.commentary = jsa.llm_comment(r, market)
        except Exception as e:
            print(f"Không tạo được phần gợi ý: {e}", file=sys.stderr)
    extra = suggestion_html(picks, scanned) if n_suggest > 0 and scanned else ""

    changes = diff_signals(reports)
    subject = f"[JP Stocks] Bản tin sáng {now:%Y-%m-%d}"
    if movers:
        subject += f" | {len(movers)} mã biến động"
    if changes:
        subject += f" | {len(changes)} đổi tín hiệu"

    html_body = build_html(reports, now, market, movers, quiet, changes, extra)
    text_body = build_text(reports, market, movers, picks)
    if os.getenv("FORCE_SEND") != "1":
        wait_until_send_time()
    send_mail(subject, html_body, text_body)
    save_state(reports)
    print(f"Đã gửi bản tin ({len(reports)} mã theo dõi, {len(movers)} biến động, {len(picks)} gợi ý).")


if __name__ == "__main__":
    main()
