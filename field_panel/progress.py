"""Interruption-safe progress: compare only the same *initial* bundles. No early passes."""

import argparse
from pathlib import Path

from field_panel.card import NAMES, ORDER
from field_panel.report import check_lock, collect, inspect
from field_panel.worlds import BUNDLES, HORIZON


def common_prefix(data):
    for n in range(BUNDLES):
        if not all(k in data and str(n) in data[k]["blocks"] for k in ORDER):
            return n
    return BUNDLES


def preview(folder):
    check_lock()
    if not folder.is_dir():
        raise ValueError("Missing raw folder")
    data = collect(folder)
    cohorts = {d["id"]["cohort"] for d in data.values()}
    if len(cohorts) > 1:
        raise ValueError("Mixed cohorts")
    count = sum(len(d["blocks"]) for d in data.values())
    n = common_prefix(data)
    print(f"Готово пакетов: {count}/{BUNDLES * len(ORDER)}. Совпадающее начало у всех: {n}/{BUNDLES}.")
    if n == 0:
        return
    print("Только предварительные числа. Зачёты и интервалы: полная проверка field_panel.report.")
    print("Участник             Готово   Наград на 100 в общей части")
    for k, name in zip(ORDER, NAMES, strict=True):
        d = data[k]
        won = 0
        for i in range(n):
            rows = d["blocks"][str(i)]
            inspect(rows, d["id"]["cohort"], i, k)
            won += sum(r["rewards"].count("1") for r in rows)
        print(f"{name:20} {len(d['blocks']):2}/{BUNDLES}       {100 * won / (15 * HORIZON * n):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    preview(parser.parse_args().out)
