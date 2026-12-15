"""Build a small Git tree delta for an authorized connector. No upload or ref change.

Review the diff and the destination yourself. Paths, file shapes, the
parent and the staged tree are checked here; this cannot classify all
private material. Never use --content as a human-readable progress log.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ALLOWED=re.compile(r"ops/(?:period\.json|TRIAL\.md|[a-z_]+\.py)|"
                   r"transfer/(?:[A-Za-z0-9_-]+\.(?:md|py)|results/[a-z0-9_-]+\.json)")
OID=re.compile(r"[0-9a-f]{40}")


def git(*a):
    return subprocess.check_output(["git","-C",ROOT,*a],stderr=subprocess.PIPE,timeout=20)


def check(path,raw):
    if not ALLOWED.fullmatch(path) or re.search(r"holdout|secret|private",path,re.I):
        raise ValueError("Unexpected research path")
    if not 0<len(raw)<=600_000 or b"\x00" in raw:
        raise ValueError("Expected small text")
    text=raw.decode("utf8")
    if re.search(r"(?:/work[s]pace/|/ho[m]e/|lib[f]ile_|github_[p]at_|gh[pousr]_[A-Za-z0-9]{20}|-----BEGIN [A-Z ]*KEY-----|[01]{120})",text):
        raise ValueError("Possible local reference, credential or raw history")
    if path.endswith(".json"):
        json.loads(text)
    return text


def encode(parent,tree,paths,content=False):
    if not OID.fullmatch(parent) or not OID.fullmatch(tree):
        raise ValueError("Use full parent and tree IDs")
    if (git("branch","--show-current").strip()!=b"research/transfer"
            or git("rev-parse","HEAD").strip().decode()!=parent
            or git("cat-file","-t",tree)!=b"tree\n"):
        raise ValueError("Unexpected checkout")
    git("diff-index","--cached","--quiet",tree,"--")
    git("diff-files","--quiet","--")
    git("diff-tree","-r","--check",parent+"^{tree}",tree)
    data=git("diff-tree","-r","--no-renames","--no-abbrev","--raw","-z",parent+"^{tree}",tree)
    fields=data.decode().split("\0")
    if fields[-1] or not paths or sorted(paths)!=sorted(fields[1::2]):
        raise ValueError("List all and only reviewed staged paths, no duplicates")
    manifest=[]
    items=[]
    for header,path in zip(fields[:-1:2],fields[1::2],strict=True):
        before,after,old,oid,status=header.split()
        if (before not in (":000000",":100644") or after!="100644" or status not in ("A","M")
                or not OID.fullmatch(oid) or not ALLOWED.fullmatch(path)):
            raise ValueError("Only non-executable research text additions and edits")
        raw=git("cat-file","blob",oid)
        items.append(dict(path=path,mode=after,type="blob",content=check(path,raw)))
        manifest.append(dict(path=path,bytes=len(raw),oid=oid))
    packet=json.dumps(items,ensure_ascii=False,separators=(",",":"))
    if len(packet.encode())>800_000:
        raise ValueError("Use a separately reviewed transfer for larger changes")
    return packet if content else json.dumps(dict(parent=parent,tree=tree,files=manifest))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--content",action="store_true",help="return the reviewed tree entries, not a log")
    cli.add_argument("parent")
    cli.add_argument("tree")
    cli.add_argument("paths",nargs="+")
    args=cli.parse_args()
    try:
        print(encode(args.parent,args.tree,args.paths,args.content))
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        cli.error(str(e))
