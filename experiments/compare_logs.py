"""
دو لاگ run_stage10 رو مقایسه می‌کنه: «رفتار» باید دقیقاً یکی باشه.
ستون‌های زمان (ث/هزار) و حافظه‌ی پروسه (MB) و خط نتیجه‌ی «سرعت» نادیده گرفته می‌شن، چون به ماشین بستگی دارن.

    python -m experiments.compare_logs logs/stage10_seed7.log logs/stage10_seed7_after.log
"""
import sys


def _norm(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "سرعت" in line:
                continue
            t = line.split()
            if len(t) > 8 and t[0].isdigit() and t[2].count("/") == 1:      # ردیف جدول: ستون ۶ و ۷ = زمان و MB
                t = t[:5] + t[7:]
            out.append(" ".join(t))
    return out


def main(a, b):
    la, lb = _norm(a), _norm(b)
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y]
    if not bad and len(la) == len(lb):
        print(f"یکسانه ({len(la)} خط مقایسه شد)")
        return 0
    print("تفاوت پیدا شد:")
    for i, x, y in bad[:5]:
        print(f"  خط {i}:\n    قبل : {x}\n    بعد : {y}")
    if len(la) != len(lb):
        print(f"  تعداد خط‌ها فرق داره: {len(la)} و {len(lb)}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
