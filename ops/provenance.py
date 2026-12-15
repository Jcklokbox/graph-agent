"""Check original open evidence without unpacking or executing old code.

At a trusted checkout of this period's closure (full history), pass
one or more of the companion archives. Reading one archive proves
nothing about the others. A match is not a repeat of the actions.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import product
import gzip
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


ROOT=Path(__file__).resolve().parents[1]
INDEX="archives-20261214.json"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def matrix(z,name,report):
    lock=z.read(name+"/lock.json")
    data=json.loads(lock)
    need(digest(lock)==report["key"] and data["plan"]==report["plan"],"Wrong lock: "+name)
    hashes=[]
    for case in product(*(data["plan"][k] for k in ("areas","calendars","tasks","laws","methods"))):
        raw=gzip.decompress(z.read(name+"/"+"-".join(map(str,case))+".json.gz"))
        need(json.loads(raw)[0]==[report["key"],*case],"Wrong cell: "+name)
        hashes.append(digest(raw))
    evidence=digest((json.dumps(hashes,separators=(",",":"))+"\n").encode())
    need(len(hashes)==report["cells"] and evidence==report["evidence"],"Missing or changed data: "+name)
    return data["sources"]


def verify(paths,root=ROOT):
    public=root/"transfer/results"
    index=json.loads((public/INDEX).read_bytes())
    known={r["name"]:k for k,r in index["archive"].items()}

    def git(*args):
        return subprocess.check_output(["git","-C",root,*args])

    history=set(git("rev-list","HEAD").decode().splitlines())
    blobs={}
    seen=set()
    runs=cells=files=0
    for path in paths:
        need(not path.is_symlink() and path.is_file() and path.name in known,"Use an indexed regular file")
        key=known[path.name]
        record=index["archive"][key]
        need(key not in seen and path.stat().st_size==record["size"],"Duplicate or wrong size")
        seen.add(key)
        raw=path.read_bytes()
        need(digest(raw)==record["sha256"],"Wrong archive digest")
        with ZipFile(BytesIO(raw)) as z:
            names={s for s,k in index["study"].items() if k==key}
            need(names and sorted(n for n in z.namelist() if n.endswith("/lock.json"))==
                 sorted(s+"/lock.json" for s in names),"Unexpected coverage")
            for name in sorted(names):
                summary=z.read(name+"/summary.json")
                need(summary==(public/(name+".json")).read_bytes(),"Summary differs: "+name)
                report=json.loads(summary)
                receipts=json.loads((public/(name+"-cost.json")).read_bytes())
                revisions={r["revision"] for r in receipts}
                need(len(revisions)==1 and revisions<=history,"Need full matching history: "+name)
                rev,=revisions
                need(all(r["summary_sha256"]==digest(summary) and r["stage"].endswith("@"+rev)
                         for r in receipts),"Wrong receipt: "+name)
                tree={s.split("\t")[1]:s.split("\t")[0].split()[2]
                      for s in git("ls-tree","-r",rev).decode().splitlines() if s.endswith(".py")}
                for filename,h in matrix(z,name,report).items():
                    if filename=="dependencies":
                        continue  # package versions are recorded, not installed or verified here
                    obj=tree[filename]
                    if obj not in blobs:
                        blobs[obj]=digest(git("cat-file","blob",obj))
                    need(blobs[obj]==h,"Different source: "+filename)
                    files+=1
                runs+=1
                cells+=report["cells"]
    return dict(archives=len(seen),studies=runs,cells=cells,source_entries=files,git_blobs=len(blobs))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("archive",nargs="+",type=Path)
    print(json.dumps(verify(cli.parse_args().archive),sort_keys=True))
