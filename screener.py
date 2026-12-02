"""
Bộ lọc gợi ý cổ phiếu ngoài danh sách theo dõi.

Quét một rổ cổ phiếu vốn hoá lớn của Nhật, chấm điểm bằng cùng hệ thống với
jp_stock_analyzer, rồi chọn ra các mã đạt ngưỡng chất lượng. KHÔNG ép đủ số lượng:
nếu hôm đó ít mã đạt chuẩn thì chỉ gợi ý ít mã (hoặc không có mã nào).

Tuỳ chỉnh rổ quét:
  - biến môi trường UNIVERSE="7203,6758,..."  hoặc
  - file universe.txt (mỗi dòng hoặc cách nhau dấu phẩy là một mã) cạnh file này.
"""

import os
import time

import daily_events
import jp_stock_analyzer as jsa

# Rổ mặc định: các cổ phiếu vốn hoá lớn, thanh khoản cao (gần với Nikkei 225 / TOPIX Core).
# Đây là danh sách tham khảo do người viết tổng hợp, không phải danh mục chính thức;
# hãy chỉnh qua UNIVERSE hoặc universe.txt khi cần.
DEFAULT_UNIVERSE = """
7203 6758 8306 9984 6861 9432 8035 6501 7974 4063 8058 9983 6098 4519 8001
8316 8411 8031 8053 2914 9433 9434 7267 7011 7013 6367 6954 6981 6594 6857
6723 6902 6301 6326 4502 4568 4661 4543 4901 4452 3382 8766 8725 8801 8802
9020 9022 9101 9104 5401 5108 7741 7751 7733 6971 6762 6920 6146 4684 2802
2502 2503 1925 1928 1802 1801 1812 8591 8604 8601 8750 5019 5020 9503 3407
4005 5713 6503 6702 6752 7201 7269 7270 7309 4578 4523 4507 9735 6869 7832
9766 2413 4755 3659 6178 7182 9613 8002
""".split()


def load_universe() -> list:
    env = os.getenv("UNIVERSE", "").strip()
    if env:
        return [c.strip() for c in env.replace("\n", ",").split(",") if c.strip()]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "universe.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            codes = fh.read().replace("\n", ",").replace(" ", ",").split(",")
        codes = [c.strip() for c in codes if c.strip() and not c.startswith("#")]
        if codes:
            return codes
    return DEFAULT_UNIVERSE


def rank_key(r) -> float:
    """Điểm tổng hợp + cộng/trừ nhẹ theo sự kiện mới của phiên (để danh sách thay đổi theo ngày)."""
    pos = sum(1 for tone, _ in r.events if tone == "pos")
    neg = sum(1 for tone, _ in r.events if tone == "neg")
    return r.total_score + 2 * min(pos, 3) - 2 * min(neg, 3)


def find_candidates(exclude, n=5, max_per_sector=2, min_long=60.0, min_short=45.0,
                    pause=0.4):
    """Trả về (danh sách StockReport được gợi ý, số mã đã quét thành công)."""
    exclude = set(exclude)
    scanned = []
    for code in load_universe():
        if code in exclude:
            continue
        try:
            r = jsa.analyze(code, with_extras=False)
        except Exception as e:
            print(f"[screener] bỏ qua {code}: {e}")
            continue
        finally:
            time.sleep(pause)  # tránh bị giới hạn tần suất
        scanned.append(r)

    def eligible(r) -> bool:
        if not (jsa._ok(r.long_score) and jsa._ok(r.short_score)):
            return False
        # cần đủ dữ liệu: ít nhất 3/4 nhóm điểm dài hạn có giá trị
        if sum(jsa._ok(v) for v in r.sub_scores.values()) < 3:
            return False
        if any("Thanh khoản thấp" in f for f in r.flags):
            return False
        return r.long_score >= min_long and r.short_score >= min_short

    qualified = sorted((r for r in scanned if eligible(r)),
                       key=rank_key, reverse=True)
    picks, per_sector = [], {}
    for r in qualified:
        if per_sector.get(r.sector, 0) >= max_per_sector:  # đa dạng hoá ngành
            continue
        picks.append(r)
        per_sector[r.sector] = per_sector.get(r.sector, 0) + 1
        if len(picks) >= n:
            break
    for r in picks:           # chỉ lấy tin/lịch công bố cho mã được chọn
        daily_events.add_extras(r)
    return picks, len(scanned)


def reason(r) -> str:
    """Một dòng lý do được chọn, chỉ dùng số liệu đã tính."""
    f, t = r.fundamentals, r.technicals
    bits = []
    if jsa._ok(f.get("ROE")):
        bits.append(f"ROE {f['ROE']:.1%}")
    if jsa._ok(f.get("PBR")):
        bits.append(f"PBR {f['PBR']:.2f}")
    if jsa._ok(f.get("PER")):
        bits.append(f"PER {f['PER']:.1f}")
    if jsa._ok(f.get("dividend_yield")):
        bits.append(f"cổ tức {f['dividend_yield']:.1%}")
    if t:
        bits.append("giá trên MA200" if t["price"] > t["sma200"] else "giá dưới MA200")
    return ", ".join(bits)
