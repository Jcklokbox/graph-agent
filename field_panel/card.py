"""One-page reader of a checked summary. Optional: ReportLab and DejaVu Sans."""

import argparse
import json
from pathlib import Path

from field_panel.report import FIRST
from field_panel.worlds import BUNDLES, HORIZON, TASKS

ORDER = ("main", "v60", "effect", "outcome", "renew", "discount", "two", "coin")
NAMES = (
    "Основной",
    "Архив v60",
    "Опыт · действие",
    "Опыт · исход",
    "Опыт · смена",
    "Таблица",
    "Таблица 2 шага",
    "Монета",
)
LABELS = (
    ("Отсечь", "шум"),
    ("Смена", "местами"),
    ("Скрытый", "рост"),
    ("Новые", "сочетания"),
    ("Запомнить", "сигнал"),
    ("Поздняя", "награда"),
    ("Запас", "на потом"),
)
TOTAL = BUNDLES * 15 * HORIZON


def num(x, prec=1, signed=False):
    return (f"{x:+.{prec}f}" if signed else f"{x:.{prec}f}").replace(".", ",").replace("-", "−")


def digits(n):
    return f"{n:,}".replace(",", " ")


def band(interval, prec=1):
    _, lo, hi = interval
    return f"[{num(lo, prec)}; {num(hi, prec)}]"


def render(report, out, fonts, edition):
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for face, file in (("normal", "DejaVuSans.ttf"), ("bold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(face, str(fonts / file)))
    width, height = 1180, 818
    c = Canvas(str(out), pagesize=(width, height), invariant=True)
    c.setTitle("Graph Agent • Сравнение поведения 1.0")
    c.setAuthor("Astra")
    paper = "#F9FAF7"
    ink = "#182E3C"
    dim = "#50636D"
    faint = "#D6DFDD"
    teal = "#006D61"
    tint = "#DCEFE9"
    pale = "#EAF0F2"
    orange = "#93451F"

    def box(x, y, w, h, color, r=0):
        c.setFillColor(HexColor(color))
        c.roundRect(x, height - y - h, w, h, r, fill=1, stroke=0)

    def label(x, y, s, size=14, color=ink, strong=False, align="left", limit=None):
        s = str(s)
        face = "bold" if strong else "normal"
        length = pdfmetrics.stringWidth(s, face, size)
        if limit is not None and length > limit:
            raise ValueError(f"{s!r}: text width {length:.1f} > {limit}")
        left = x - {"left": 0, "mid": length / 2, "right": length}[align]
        if not (0 <= left and left + length <= width and 0 < y < height):
            raise ValueError(f"Outside page: {s}")
        c.setFillColor(HexColor(color))
        c.setFont(face, size)
        c.drawString(left, height - y, s)

    box(0, 0, width, height, paper)
    box(0, 0, width, 7, teal)
    label(35, 36, "GRAPH AGENT    /    ПОВЕДЕНИЕ    1.0", 13, teal, True)
    label(
        1145,
        36,
        edition + ("" if report["cohort"] == "first" else "    /    " + report["cohort"]),
        13,
        dim,
        False,
        "right",
        540,
    )
    label(35, 78, "Сколько наград приносит выбор?", 31, ink, True)
    label(
        1145,
        75,
        f"{digits(TOTAL)} решений на участника  ·  12 наборов  ·  2 действия",
        15,
        dim,
        False,
        "right",
        475,
    )
    rows = report["actors"]
    main = rows["main"]
    for i, (k, title) in enumerate(
        (
            ("main", "ОСНОВНОЙ  /  НА 100 ХОДОВ"),
            ("v60", "РАЗНИЦА С V60"),
            ("discount", "РАЗНИЦА С ТАБЛИЦЕЙ"),
            ("two", "С ТАБЛИЦЕЙ НА 2 ШАГА"),
        )
    ):
        x = 35 + 280 * i
        box(x, 99, 270, 91, ink if not i else pale, 10)
        values = main["rewards"] if not i else main["deltas"][k]["interval"]
        label(x + 17, 124, title, 12, "#BCEBE1" if not i else dim, True, limit=238)
        label(x + 17, 170, num(values[0], 2, bool(i)), 26, "#FFFFFF" if not i else ink, True, limit=108)
        label(x + 256, 166, band(values, 2), 14, "#FFFFFF" if not i else ink, False, "right", 173)

    label(
        35,
        215,
        "В скобках 95%-е интервалы по наборам. Разница — основной минус соперник. Если интервал включает ноль, вывод о преимуществе слабый.",
        13,
        dim,
        limit=1110,
    )
    label(35, 253, "Семь проверок", 21, ink, True)
    label(
        242,
        252,
        "Числа — доля удачных выборов после изменения, %. Зелёная ячейка — выполнены все условия зачёта.",
        14,
        dim,
        limit=902,
    )
    box(35, 267, 1110, 49, ink, 7)
    label(48, 297, "Кто", 14, "#FFFFFF", True)
    heads = (
        ("Наград", "на 100"),
        ("Зачёт", "из 7"),
        *LABELS,
        ("Условия /", "с числом"),
        ("Потери", "от шума"),
    )
    pos = (242, 325, 403, 484, 565, 646, 727, 808, 889, 992, 1097)
    for x, pair in zip(pos, heads, strict=True):
        for j, s in enumerate(pair):
            label(x, 287 + 16 * j, s, 12, "#FFFFFF", True, "mid", 89 if x >= 985 else 80)

    for i, (k, name) in enumerate(zip(ORDER, NAMES, strict=True)):
        y = 316 + 35 * i
        row = rows[k]
        if not i:
            box(35, y, 1110, 35, "#E7EFF1")
        if i in (0, 2, 5, 7):
            box(35, y, 1110, 1.1, faint)
        label(48, y + 23, name, 14, ink, not i, limit=152)
        label(242, y + 23, num(row["rewards"][0], 2), 15, ink, True, "mid")
        label(325, y + 23, str(row["coverage"]) + "/7", 15, teal if row["coverage"] else dim, True, "mid")
        for t, x in zip(TASKS, pos[2:9], strict=True):
            result = row["scores"][t]
            ok = result["passed"]
            if ok:
                box(x - 36, y + 3, 72, 29, tint, 6)
            label(
                x,
                y + 23,
                num(100 * result["b"]) + (" ✓" if ok else ""),
                14,
                teal if ok else dim,
                ok,
                "mid",
                71,
            )
        label(992, y + 23, f"{row['guards']} / {row['numeric_guards']}", 14, dim, False, "mid", 96)
        label(1097, y + 23, num(100 * row["distractor"][0], 1, True), 14, dim, False, "mid", 85)
    box(35, 596, 1110, 1.1, faint)
    label(
        35,
        619,
        "Для зачёта нужно не менее 70% до и после изменения, подходящее поведение без закономерности или без перемены",
        13,
        dim,
        limit=1110,
    )
    label(
        35,
        637,
        "и устойчивое различие от контроля минимум на 15 п.п. При подсчёте награды учтены все ходы, включая ожидание и обучение.",
        13,
        dim,
        limit=1110,
    )
    box(35, 655, 535, 111, "#FBEDDF", 9)
    box(581, 655, 564, 111, pale, 9)
    label(51, 681, "Переучился или сразу перенёс?", 16, orange, True, limit=500)
    first = {k: round(BUNDLES * rows[k]["scores"]["cue"]["first"]) for k in ORDER}
    early = [first[k] for k in ("effect", "outcome", "renew")]
    label(51, 704, f"Первый ответ в новом сочетании: основной {first['main']}/12,", 14, ink, limit=502)
    label(
        51,
        724,
        f"v60 {first['v60']}/12, прототипы {min(early)}–{max(early)}/12. Дальше уже можно",
        14,
        ink,
        limit=502,
    )
    label(51, 744, "учиться заново. По 12 ответам рано судить о переносе.", 14, ink, limit=502)
    label(597, 681, "Что значат две правые колонки?", 16, ink, True, limit=528)
    label(597, 704, "Условия в коде / из них с числом, кроме 0 и ±1. Это объём", 14, ink, limit=531)
    label(597, 724, "проверки кода, не число «костылей». Потери — на сколько п.п.", 14, ink, limit=531)
    label(597, 744, "упала точность, когда замигал бесполезный сигнал.", 14, ink, limit=531)
    label(
        35,
        787,
        f"Отдельный расчёт для неизменной сцены сработал у основного {digits(main['split'])} раз из {digits(TOTAL)}. Это частота использования, не доказательство пользы.",
        13,
        ink,
        limit=1110,
    )
    label(
        35,
        806,
        "Три строки «Опыт» — отдельные прототипы. Проверены только короткие задачи с двумя действиями и наградой 0 или 1.",
        12,
        dim,
        limit=1110,
    )
    c.showPage()
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=FIRST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/truetype/dejavu"))
    parser.add_argument("--edition", default="13.12.2026    /    первый замер")
    args = parser.parse_args()
    render(json.loads((args.data / "summary.json").read_bytes()), args.out, args.fonts, args.edition)


if __name__ == "__main__":
    main()
