"""Gửi mail (SMTP) và chờ đến giờ gửi. Dùng chung cho bản tin sáng và bản phân tích chuyên sâu."""

import os
import smtplib
import time
from datetime import datetime
from email.message import EmailMessage
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")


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


def send_mail(subject: str, html_body: str, text_body: str, images: dict = None):
    """images: {cid: png_bytes}, tham chiếu trong HTML bằng <img src="cid:ten">."""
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
    if images:
        html_part = msg.get_payload()[1]
        for cid, data in images.items():
            html_part.add_related(data, maintype="image", subtype="png", cid=f"<{cid}>")

    with smtplib.SMTP_SSL(host, port, timeout=30) as smtp:
        smtp.login(user, password)
        smtp.send_message(msg)
