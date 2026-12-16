"""Take some members out of a zip file on Edmond by HTTP range requests, without downloading the rest."""
import json, sys, zipfile, shutil, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "remote_zip.py")).read().split("meta = json.load")[0]
exec(src.replace("60_000_000", "900_000_000").replace("4_000_000", "32_000_000"))
meta, name, out, wanted = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4:]
os.makedirs(out, exist_ok=True)
for x in meta["data"]["latestVersion"]["files"]:
    if x["dataFile"]["filename"] != name: continue
    r = Remote(f'https://edmond.mpg.de/api/access/datafile/{x["dataFile"]["id"]}')
    z = zipfile.ZipFile(r)
    for i in z.infolist():
        if i.is_dir() or not any(w in i.filename for w in wanted): continue
        target = os.path.join(out, os.path.basename(i.filename))
        with z.open(i) as a, open(target + ".part", "wb") as b:
            shutil.copyfileobj(a, b, 1 << 22)
        os.replace(target + ".part", target)
        print(f"{i.filename}: {os.path.getsize(target)/1e6:.1f} MB (crc checked by zipfile), fetched so far {r.fetched/1e6:.0f} MB", flush=True)
