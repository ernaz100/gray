"""Print every member of some Edmond zip files (central directory only, by HTTP range requests)."""
import json, sys, zipfile
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "remote_zip.py")).read().split("meta = json.load")[0]
exec(src)
meta = json.load(open(sys.argv[1]))
for x in meta["data"]["latestVersion"]["files"]:
    name = x["dataFile"]["filename"]
    if name not in sys.argv[2:]: continue
    r = Remote(f'https://edmond.mpg.de/api/access/datafile/{x["dataFile"]["id"]}')
    z = zipfile.ZipFile(r)
    infos = [i for i in z.infolist() if not i.is_dir()]
    print(f"== {name}: {len(infos)} files, {sum(i.file_size for i in infos)/1e9:.2f} GB unpacked")
    for i in infos:
        print(f"   {i.file_size/1e6:10.2f} MB  {i.compress_size/1e6:10.2f} MB packed  {i.filename}")
