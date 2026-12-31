"""Checks the reph / ja-phala rule of the skeleton normaliser. Run from the repository root."""
import re, unicodedata, collections as C
from pathlib import Path
src = Path("corpus_md_build/16v2_normaliser.py").read_text(encoding="utf-8")
ns = {"re": re, "C": C, "unicodedata": unicodedata}
exec(src[src.index("BN = {}"):src.index("ids = []")], ns)
skel_bn, skel_lat = ns["skel_bn"], ns["skel_lat"]
assert skel_bn("পর্যন্ত") == "prjnt" == skel_lat("porjonto")   # reph: j sound kept
assert skel_bn("ব্যবসা") == "bs"                               # ja-phala: skipped
assert skel_bn("র\u200d্যাব") == "rb"                           # ra + ZWJ + ja-phala: skipped
for bn, lat in (("ঢাকা", "dhaka"), ("ডাল", "dal"), ("যায়", "jay"), ("বড়", "boro"), ("সময়", "somoy"), ("গাড়ি", "gari")):
    assert skel_bn(bn) == skel_lat(lat), (bn, lat, skel_bn(bn), skel_lat(lat))
assert skel_bn("\u09ac\u09dc") == skel_bn("\u09ac\u09a1\u09bc")          # precomposed and split ড় agree
print("skeleton rule: ok")
