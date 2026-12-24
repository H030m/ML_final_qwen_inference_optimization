#!/usr/bin/env python3
"""從 gamma_sweep.csv 與 step_breakdown.csv 畫出兩張 SVG，只用 Python 標準函式庫。

用法: python3 plot.py   (輸出到 figures/)
"""
import csv
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
FONT = 'font-family="Helvetica, Arial, sans-serif"'
INK, GRID = "#222222", "#dddddd"


def text(x, y, s, size=13, anchor="middle", color=INK, extra=""):
    return '<text x="%.1f" y="%.1f" font-size="%d" text-anchor="%s" fill="%s" %s %s>%s</text>' % (x, y, size, anchor, color, FONT, extra, s)


def svg(w, h, body):
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d"><rect width="100%%" height="100%%" fill="white"/>%s</svg>\n' % (w, h, w, h, "".join(body))


def panel(x0, title, pts, top, color, fmt):
    """一格折線圖。pts 是 [(gamma, 值)]，y 軸從 0 開始。"""
    w, y0, h = 210, 60, 200
    px = lambda g: x0 + (g - 2) / 6 * w
    py = lambda v: y0 + h - v / top * h
    out = [text(x0 + w / 2, 36, title, 15)]
    for k in range(5):
        v = top * k / 4
        out.append('<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s"/>' % (x0, x0 + w, py(v), py(v), GRID))
        out.append(text(x0 - 8, py(v) + 4, "%g" % v, 11, "end"))
    out.append('<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>' % (color, " ".join("%.1f,%.1f" % (px(g), py(v)) for g, v in pts)))
    for g, v in pts:
        out.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (px(g), py(v), color))
        out.append(text(px(g), py(v) - 10, fmt % v, 11))
        out.append(text(px(g), y0 + h + 18, str(g), 11))
    out.append(text(x0 + w / 2, y0 + h + 40, "gamma", 12))
    return out


def main():
    rows = [r for r in csv.DictReader(open(HERE / "gamma_sweep.csv")) if r["drafter"] == "DFlash2"]
    get = lambda k: [(int(r["gamma"]), float(r[k])) for r in rows]
    body = panel(50, "Accepted tokens per step", get("accept_len"), 4, "#1f6fb2", "%.2f")
    body += panel(320, "Step time (ms)", get("step_ms"), 48, "#b2531f", "%.1f")
    body += panel(590, "Time per token (ms)", get("itl_ms"), 20, "#2f8f4e", "%.1f")
    (HERE / "figures/gamma-sweep.svg").write_text(svg(830, 315, body))

    rows = list(csv.DictReader(open(HERE / "step_breakdown.csv")))
    parts = [("draft_ms", "draft", "#8a8a8a"), ("verify_attention_ms", "attention", "#1f6fb2"), ("verify_moe_ms", "MoE", "#b2531f"),
             ("verify_allreduce_ms", "all-reduce", "#2f8f4e"), ("verify_other_ms", "other", "#c9a227")]
    body, scale = [text(400, 30, "GPU time of one decode step (ms)", 15)], 12.0
    for i, r in enumerate(rows):
        y, x = 60 + i * 52, 140.0
        body.append(text(130, y + 21, "%s, gamma %s" % (r["drafter"], r["gamma"]), 12, "end"))
        for key, _, color in parts:
            v = float(r[key])
            body.append('<rect x="%.1f" y="%d" width="%.1f" height="32" fill="%s"/>' % (x, y, v * scale, color))
            if v * scale > 30:
                body.append(text(x + v * scale / 2, y + 21, "%.1f" % v, 12, color="white"))
            x += v * scale
        body.append(text(x + 6, y + 21, "%.1f" % sum(float(r[k]) for k, _, _ in parts), 12, "start"))
    x = 140
    for _, name, color in parts:
        body.append('<rect x="%d" y="228" width="12" height="12" fill="%s"/>' % (x, color) + text(x + 18, 239, name, 12, "start"))
        x += 110
    (HERE / "figures/step-breakdown.svg").write_text(svg(800, 260, body))
    print("wrote figures/gamma-sweep.svg, figures/step-breakdown.svg")


if __name__ == "__main__":
    main()
