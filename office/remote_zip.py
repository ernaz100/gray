"""List the contents of zip files on Edmond without downloading them (HTTP range requests on the central directory)."""
import io, json, sys, urllib.request, zipfile, collections

class Remote:
    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "curl"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if not cr:
                raise RuntimeError("no range support")
            self.size = int(cr.split("/")[1])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b""
        lo, blk = getattr(self, "blk", (0, b""))
        if not (lo <= self.pos and self.pos + n <= lo + len(blk)):
            want = min(max(n, 4_000_000), self.size - self.pos)
            if self.fetched + want > 60_000_000:
                raise RuntimeError("would fetch more than 60 MB; stopping")
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + want - 1}", "User-Agent": "curl"})
            with urllib.request.urlopen(req, timeout=120) as r:
                blk = r.read()
            lo = self.pos; self.blk = (lo, blk); self.fetched += len(blk)
        out = blk[self.pos - lo:self.pos - lo + n]
        self.pos += len(out)
        return out

meta = json.load(open(sys.argv[1]))
want = sys.argv[2:]
for x in meta["data"]["latestVersion"]["files"]:
    name = x["dataFile"]["filename"]
    if name not in want: continue
    url = f'https://edmond.mpg.de/api/access/datafile/{x["dataFile"]["id"]}'
    print(f"== {name} ({x['dataFile']['filesize']/1e9:.2f} GB)")
    try:
        r = Remote(url)
        z = zipfile.ZipFile(r)
        infos = [i for i in z.infolist() if not i.is_dir()]
        ext = collections.Counter(i.filename.rsplit(".", 1)[-1].lower() if "." in i.filename else "(none)" for i in infos)
        print(f"   {len(infos)} files; by extension: {dict(ext.most_common(12))}; fetched {r.fetched/1e6:.1f} MB")
        big = sorted(infos, key=lambda i: -i.file_size)[:12]
        for i in big:
            print(f"   {i.file_size/1e6:10.1f} MB  {i.filename[:140]}")
        names = sorted(i.filename for i in infos)
        step = max(1, len(names) // 12)
        print("   sample:", [n[:90] for n in names[::step][:12]])
    except Exception as e:
        print("   could not list:", type(e).__name__, str(e)[:200])
