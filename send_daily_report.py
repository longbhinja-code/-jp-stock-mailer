"""
Chạy phân tích và gửi báo cáo qua email.

Biến môi trường:
    SMTP_USER       địa chỉ gửi (vd: yourname@gmail.com)
    SMTP_PASSWORD   mật khẩu ứng dụng (Gmail: App Password, cần bật xác minh 2 bước)
    MAIL_TO         người nhận, nhiều người ngăn cách bằng dấu phẩy
    SMTP_HOST       mặc định smtp.gmail.com
    SMTP_PORT       mặc định 465 (SSL)
    WATCHLIST       mã theo dõi, ngăn cách bằng dấu phẩy, vd: 7203,6758,8306
    ANTHROPIC_API_KEY  (tuỳ chọn) bật nhận xét bằng Claude
    FORCE_SEND      đặt =1 để gửi cả ngày nghỉ (dùng khi thử nghiệm)

Cài thêm (tuỳ chọn, để bỏ qua ngày lễ Nhật):  pip install jpholiday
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

import jp_stock_analyzer as jsa
import screener

JST = ZoneInfo("Asia/Tokyo")
STATE_FILE = os.getenv("STATE_FILE", "state.json")


def sig_key(sig: str) -> str:
    """Rút gọn tín hiệu: 'TÍCH LŨY: ...' -> 'TÍCH LŨY'."""
    return sig.split(":")[0].strip()


def load_state() -> dict:
    try:
        with open(STATE_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, ValueError):
        return {}


def save_state(reports):
    with open(STATE_FILE, "w", encoding="utf-8") as fh:
        json.dump({r.code: sig_key(r.signal) for r in reports}, fh, ensure_ascii=False, indent=1)


def diff_signals(reports, old: dict):
    return [(r.code, r.name, old[r.code], sig_key(r.signal))
            for r in reports if r.code in old and old[r.code] != sig_key(r.signal)]


def is_market_day(now: datetime) -> bool:
    if now.weekday() >= 5:
        return False
    try:
        import jpholiday
        if jpholiday.is_holiday(now.date()):
            return False
    except ImportError:
        pass  # không có jpholiday thì chỉ bỏ qua cuối tuần
    return True


def signal_color(sig: str) -> str:
    if sig.startswith("TÍCH LŨY"):
        return "#1a7f37"
    if sig.startswith("THEO DÕI"):
        return "#9a6700"
    if sig.startswith("TRÁNH"):
        return "#cf222e"
    return "#57606a"


def build_suggestion_html(picks, scanned: int, n_requested: int) -> str:
    head = "<h2 style='margin-top:32px'>Gợi ý ngoài danh sách theo dõi</h2>"
    note = (f"<p style='color:#57606a'>Quét {scanned} cổ phiếu vốn hoá lớn bằng cùng hệ thống chấm điểm; "
            "chỉ giữ mã có điểm dài hạn &ge; 60, điểm ngắn hạn &ge; 45, đủ dữ liệu, thanh khoản ổn, "
            "tối đa 2 mã mỗi ngành. Đây là kết quả lọc định lượng, không phải khuyến nghị mua.</p>")
    if not picks:
        return head + note + "<p><b>Hôm nay không có mã nào đạt đủ tiêu chí.</b></p>"
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(r.code)}</td><td>{html.escape(r.name[:24])}</td>"
        f"<td>{html.escape(r.sector)}</td>"
        f"<td align='right'>{jsa.fmt(r.long_score)}</td><td align='right'>{jsa.fmt(r.short_score)}</td>"
        f"<td align='right'><b>{jsa.fmt(r.total_score)}</b></td></tr>"
        f"<tr><td></td><td colspan='5' style='color:#57606a;font-size:13px'>"
        f"{html.escape(screener.reason(r))}</td></tr>"
        for r in picks)
    table = ("<table cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:14px'>"
             "<tr style='background:#f6f8fa;text-align:left'><th>Mã</th><th>Tên</th><th>Ngành</th>"
             "<th align='right'>Dài hạn</th><th align='right'>Ngắn hạn</th><th align='right'>Tổng</th></tr>"
             f"{rows}</table>")
    details = "".join(
        f"<h3>{html.escape(r.name)} ({html.escape(r.code)})</h3>"
        f"<p>{html.escape(r.commentary).replace(chr(10), '<br>')}</p>"
        + (f"<ul style='color:#57606a'>{''.join('<li>'+html.escape(x)+'</li>' for x in r.flags)}</ul>"
           if r.flags else "")
        for r in picks)
    return head + note + table + details


def build_html(reports, now: datetime, changes=None, extra_html: str = "") -> str:
    rows = []
    for r in reports:
        rows.append(
            "<tr>"
            f"<td>{html.escape(r.code)}</td>"
            f"<td>{html.escape(r.name[:24])}</td>"
            f"<td align='right'>{jsa.fmt(r.long_score)}</td>"
            f"<td align='right'>{jsa.fmt(r.short_score)}</td>"
            f"<td align='right'><b>{jsa.fmt(r.total_score)}</b></td>"
            f"<td style='color:{signal_color(r.signal)}'>{html.escape(r.signal)}</td>"
            "</tr>"
        )
    details = []
    for r in reports:
        flags = "".join(f"<li>{html.escape(f)}</li>" for f in r.flags)
        details.append(
            f"<h3>{html.escape(r.name)} ({html.escape(r.code)})</h3>"
            f"<p>{html.escape(r.commentary).replace(chr(10), '<br>')}</p>"
            + (f"<ul style='color:#57606a'>{flags}</ul>" if flags else "")
        )
    if changes:
        items = "".join(
            f"<li><b>{html.escape(c)}</b> {html.escape(n[:24])}: "
            f"{html.escape(a)} &rarr; <b>{html.escape(b)}</b></li>" for c, n, a, b in changes)
        change_html = f"<h3>Thay đổi tín hiệu so với phiên trước</h3><ul>{items}</ul>"
    else:
        change_html = "<p style='color:#57606a'>Không có mã nào đổi tín hiệu so với phiên trước.</p>"
    return f"""\
<html><body style="font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:760px;margin:auto;color:#24292f">
<h2>Báo cáo cổ phiếu Nhật Bản, {now:%Y-%m-%d} (trước giờ mở cửa)</h2>
<p style="color:#57606a">Dữ liệu tính đến phiên đóng cửa gần nhất.
Công cụ hỗ trợ phân tích, không phải lời khuyên đầu tư.</p>
<table cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:14px">
<tr style="background:#f6f8fa;text-align:left">
<th>Mã</th><th>Tên</th><th align="right">Dài hạn</th><th align="right">Ngắn hạn</th>
<th align="right">Tổng</th><th>Tín hiệu</th></tr>
{''.join(rows)}
</table>
{change_html}
<hr style="margin:24px 0;border:none;border-top:1px solid #d0d7de">
{''.join(details)}
{extra_html}
</body></html>"""


def build_text(reports, picks=None) -> str:
    txt = "\n\n".join(f"[{r.code}] {r.name}: {r.signal}\n{r.commentary}" for r in reports)
    if picks:
        txt += "\n\n=== GỢI Ý NGOÀI DANH SÁCH ===\n\n" + "\n\n".join(
            f"[{r.code}] {r.name} ({screener.reason(r)})\n{r.commentary}" for r in picks)
    return txt


def wait_until_send_time():
    """Chờ đến giờ gửi (mặc định 08:00 JST). Nếu đã quá giờ thì gửi ngay.
    Giới hạn chờ tối đa MAX_WAIT_MIN phút để không tốn quá nhiều phút chạy của Actions."""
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


def main():
    now = datetime.now(JST)
    if not is_market_day(now) and os.getenv("FORCE_SEND") != "1":
        print(f"{now:%Y-%m-%d} là ngày nghỉ của thị trường, bỏ qua.")
        return

    codes = [c.strip() for c in os.getenv("WATCHLIST", "").split(",") if c.strip()]
    codes = codes or jsa.DEFAULT_TICKERS

    reports = []
    for c in codes:
        try:
            reports.append(jsa.analyze(c))
        except Exception as e:
            print(f"Bỏ qua {c}: {e}", file=sys.stderr)

    if not reports:
        print("Không phân tích được mã nào, không gửi mail.", file=sys.stderr)
        sys.exit(1)

    reports.sort(key=lambda r: (r.total_score is None, -(r.total_score or 0)))
    for r in reports:
        r.commentary = jsa.llm_comment(r)

    picks, scanned = [], 0
    n_suggest = int(os.getenv("SUGGEST_N") or 5)
    if n_suggest > 0:
        try:
            picks, scanned = screener.find_candidates(exclude=codes, n=n_suggest)
            for r in picks:
                r.commentary = jsa.llm_comment(r)
        except Exception as e:  # lỗi phần gợi ý không được làm hỏng mail chính
            print(f"Không tạo được phần gợi ý: {e}", file=sys.stderr)
    extra = build_suggestion_html(picks, scanned, n_suggest) if n_suggest > 0 and scanned else ""

    changes = diff_signals(reports, load_state())
    subject = f"[JP Stocks] Báo cáo sáng {now:%Y-%m-%d}"
    if changes:
        subject += f" ({len(changes)} mã đổi tín hiệu)"
    html_body = build_html(reports, now, changes, extra)
    text_body = build_text(reports, picks)
    if os.getenv("FORCE_SEND") != "1":
        wait_until_send_time()
    send_mail(subject, html_body, text_body)
    save_state(reports)
    print(f"Đã gửi báo cáo ({len(reports)} mã).")


if __name__ == "__main__":
    main()
