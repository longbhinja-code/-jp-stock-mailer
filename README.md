# JP Stock Mailer

Phân tích cổ phiếu Nhật (điểm dài hạn + ngắn hạn), gửi email lúc 8:00 JST các ngày giao dịch.

## Cài đặt tự động (GitHub Actions, ~10 phút)
1. Tạo repo **private** trên GitHub, đẩy toàn bộ thư mục này lên.
2. Gmail: bật xác minh 2 bước, tạo App Password (myaccount.google.com/apppasswords).
3. Repo > Settings > Secrets and variables > Actions:
   - Secrets: `SMTP_USER`, `SMTP_PASSWORD`, `MAIL_TO`, (tuỳ chọn) `ANTHROPIC_API_KEY`
   - Variables: `WATCHLIST` = `7203,6758,8306,...`
4. Tab Actions > daily-jp-stock-report > **Run workflow** để chạy thử ngay.

## Chạy thử trên máy
    pip install -r requirements.txt
    export $(grep -v '^#' .env | xargs)
    FORCE_SEND=1 python send_daily_report.py
