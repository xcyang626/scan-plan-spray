# -*- coding: utf-8 -*-
"""75 = 汇总 57g 逐行扫描日志: 每行可行区间 + 最大等宽矩形.

用法:
  python3 scripts/75_range_summary.py /tmp/scan_stand3.log /tmp/scan_low2.log

日志行格式:
  [57g] h=1.75 pz=0.99: 绿+象限 10/27 最大区间 u∈[a,b] 宽 Wm | 各段 [a,b] [c,d]
同一 h 可能扫了多个 pz: 取该 h 下最宽的那条作为该行的代表(矩形要求每行一个 pz).
矩形候选: 行距 0.14 的连续行组合, 宽度=各行区间的最大公共交集.
"""
import re
import sys

LINE = re.compile(
    r"h=([\d.]+)\s+pz=([\d.]+):.*?各段\s+(.*)$")


def parse(path):
    rows = {}
    for ln in open(path, encoding="utf8", errors="ignore"):
        m = LINE.search(ln)
        if not m:
            continue
        h, pz = float(m.group(1)), float(m.group(2))
        segs = []
        for a, b in re.findall(r"\[([-\d.]+),([-\d.]+)\]", m.group(3)):
            segs.append((float(a), float(b)))
        rows.setdefault(h, []).append((pz, segs))
    # 每个 h 取最宽区间的那次 pz
    best = {}
    for h, lst in rows.items():
        cand = max(lst, key=lambda t: max((b - a for a, b in t[1]), default=-1))
        w = max((b - a for a, b in cand[1]), default=0.0)
        best[h] = (cand[0], cand[1], w)
    return best


def common_interval(seg_lists):
    """各行区间列表的最大公共连续交集."""
    # 取第一行的每段作为起点, 依次与其余行求交
    base = seg_lists[0]
    out = []
    for a, b in base:
        lo, hi = a, b
        for segs in seg_lists[1:]:
            inter = [(max(lo, c), min(hi, d)) for c, d in segs if min(hi, d) > max(lo, c)]
            if not inter:
                lo, hi = 1.0, 0.0
                break
            lo = max(x[0] for x in inter)
            hi = min(x[1] for x in inter)
        if hi > lo:
            out.append((lo, hi))
    return out


def main():
    logs = sys.argv[1:] or ["/tmp/scan_stand3.log", "/tmp/scan_low2.log"]
    best = {}
    for p in logs:
        for h, v in parse(p).items():
            if h not in best or v[2] > best[h][2]:
                best[h] = v
    print("== 逐行可行区间 (取该行最宽 pz) ==")
    print(f"{'h':>5s} {'pz':>5s} {'width':>6s}  段")
    for h in sorted(best, reverse=True):
        pz, segs, w = best[h]
        segtxt = " ".join(f"[{a:.3f},{b:.3f}]" for a, b in segs)
        print(f"{h:5.2f} {pz:5.2f} {w:6.3f}  {segtxt}")

    hs = sorted(best, reverse=True)
    print("\n== 最大等宽矩形候选 (行距≈0.14, 取连续行组合) ==")
    cands = []
    for i in range(len(hs)):
        for j in range(i + 1, len(hs) + 1):
            band = hs[i:j]
            if len(band) < 2:
                continue
            # 检查行距是否 14cm 左右
            if any(abs((band[k] - band[k + 1]) - 0.14) > 0.011
                   for k in range(len(band) - 1)):
                continue
            com = common_interval([best[h][1] for h in band])
            if not com:
                continue
            w = max(b - a for a, b in com)
            cands.append((w, len(band) * 0.14, band, com))
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    for w, height, band, com in cands[:8]:
        segtxt = " ".join(f"[{a:.3f},{b:.3f}]" for a, b in com)
        print(f"  宽 {w:.3f}m x 高 {height:.2f}m  行 {band}  公共段 {segtxt}")
    if not cands:
        print("  无连续 14cm 等宽组合")


if __name__ == "__main__":
    main()
