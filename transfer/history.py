"""Cross-check paid actions against the earlier private synthetic archive.

The compact Git reports and registered source can be used without the
archive. This compares the entire overlap, not a sampled action repeat.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from transfer.panel import panel


HISTORICAL = "652e616c78862a7af5f2bd37e830f33b2923301d57787cb64811e26f23a59d2f"


def compare(archive, root, names):
    if sha256(archive.read_bytes()).hexdigest() != HISTORICAL:
        raise ValueError("Wrong historical archive")
    counts = Counter()
    ticks = Counter()
    with ZipFile(archive) as z:
        def load(name):
            return json.loads(gzip.decompress(z.read(name)))

        release = load("graph-agent/field_panel/data/first/records.json.gz")
        for study in names:
            plan, rows = panel(root/study)
            for (area,i,task,law,method), d in rows.items():
                if task == "field" and method in ("main","two"):
                    old = release[method]["blocks"][str(i)]
                elif task == "relay" and method in ("context","books"):
                    idx = 20*("reed","clay","dune").index(area) + i - 260
                    who = {"context":"candidate","books":"books"}[method]
                    head,(actor,old),_ = load(f"study/finaltransfer/{idx:04d}-{who}.gz")
                    if head[-2:] != [idx,who] or actor != who:
                        raise ValueError("Wrong overlap key")
                else:
                    continue
                if old != d["tapes"]:
                    raise ValueError(f"Tape drift {study} {area} {i} {method}")
                counts[method] += 1
                ticks[method] += d["score"]["turns"]
    expected = {"yard":{"main":12,"two":12},"services":{"context":6,"books":6}}
    if counts != {k:n for study in names for k,n in expected[study].items()}:
        raise ValueError("Incomplete comparison")
    for policy in sorted(counts):
        print(policy, counts[policy], "cases", ticks[policy], "ticks")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("names",choices=("yard","services"),nargs="+")
    compare(**vars(cli.parse_args()))
