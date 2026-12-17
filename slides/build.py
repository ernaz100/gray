#!/usr/bin/env python3
"""A deck's slide files as one page that opens in a browser: slides/<deck>/index.html.

    python3 slides/build.py slides/2026-12-17

A deck folder holds project/deck.json (title, order), project/deck.css, project/slides/<id>.html (one <section> each, as the
slide editor keeps them), assets/ (pictures and clips) and assets.json (the editor's asset ids -> file names in assets/).
The page shows one slide at a time, scaled to the window. Keys: right, space, page down: next; left, page up: back; home, end;
n: the speaker notes; f: full screen. Clips play while their slide is shown. Printing gives one slide per page.
"""
import json
import re
import sys
from pathlib import Path

BASE = """* { margin: 0 }
html, body { height: 100%; background: #0d1117; overflow: hidden }
body { font: 32px/1.2 sans-serif }
#stage { position: fixed; left: 50%; top: 50%; width: 1920px; height: 1080px; transform-origin: center }
section { width: 1920px !important; height: 1080px !important; overflow: hidden; box-sizing: border-box; position: absolute; left: 0; top: 0; isolation: isolate; display: none }
section.on { display: block }
aside { display: none }
h1 { font-size: 96px; font-weight: 600 }
h2 { font-size: 64px; font-weight: 600 }
h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
video { display: block }
"""
CHROME = """#count { position: fixed; right: 14px; bottom: 10px; color: #9aa4b3; font: 14px sans-serif }
#notes { position: fixed; left: 0; right: 0; bottom: 0; max-height: 34%; overflow: auto; background: #0d1117ee; color: #e9ecf1; font: 18px/1.45 sans-serif; padding: 16px 24px; display: none }
#notes.on { display: block }
@media print {
  @page { size: 1920px 1080px; margin: 0 }
  html, body { height: auto; overflow: visible; background: none }
  #stage { position: static; transform: none !important; width: auto; height: auto }
  section { display: block !important; position: relative; break-after: page }
  #count, #notes { display: none !important }
}
"""
SCRIPT = """const stage = document.getElementById('stage'), count = document.getElementById('count'), notes = document.getElementById('notes');
const slides = [...stage.querySelectorAll('section')];
document.querySelectorAll('img[data-video]').forEach(img => {
  const clip = document.createElement('video');
  clip.src = img.dataset.video; clip.poster = img.getAttribute('src'); clip.muted = true; clip.loop = true; clip.playsInline = true; clip.controls = true;
  clip.className = img.className; clip.style.cssText = img.style.cssText; clip.setAttribute('aria-label', img.alt);
  img.replaceWith(clip);
});
let at = 0;
function show(n) {
  at = Math.max(0, Math.min(slides.length - 1, n));
  slides.forEach((slide, k) => {
    slide.classList.toggle('on', k === at);
    slide.querySelectorAll('video').forEach(clip => { if (k === at) { clip.currentTime = 0; clip.play().catch(() => {}); } else clip.pause(); });
  });
  history.replaceState(null, '', '#' + (at + 1));
  count.textContent = (at + 1) + ' / ' + slides.length;
  const aside = slides[at].querySelector('aside');
  notes.textContent = aside ? aside.textContent : '';
}
function fit() { stage.style.transform = 'translate(-50%, -50%) scale(' + Math.min(innerWidth / 1920, innerHeight / 1080) + ')'; }
addEventListener('resize', fit);
addEventListener('keydown', e => {
  if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) { e.preventDefault(); show(at + 1); }
  else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) { e.preventDefault(); show(at - 1); }
  else if (e.key === 'Home') show(0);
  else if (e.key === 'End') show(slides.length - 1);
  else if (e.key === 'n') notes.classList.toggle('on');
  else if (e.key === 'f') (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
});
stage.addEventListener('click', e => { if (e.target.tagName !== 'VIDEO' && e.target.tagName !== 'A') show(at + (e.clientX < innerWidth / 3 ? -1 : 1)); });
fit(); show((parseInt(location.hash.slice(1)) || 1) - 1);
"""


def main() -> None:
    deck = Path(sys.argv[1])
    index = json.loads((deck / "project/deck.json").read_text())
    assets = json.loads((deck / "assets.json").read_text())
    fonts = "".join(f'<link rel="stylesheet" href="{face["href"]}">\n' for face in index.get("faces", {}).values() if face.get("href", "").startswith("https://fonts.googleapis.com/css2?"))
    sections = []
    for slide in index["order"]:
        html = (deck / "project/slides" / f"{slide}.html").read_text().strip()
        html = re.sub(r'="/?_blob/([0-9a-f]+)"', lambda m: f'="assets/{assets[m.group(1)]}"', html)
        assert "_blob/" not in html, f"{slide}: an asset without a file"
        sections.append(html)
    page = (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{index["title"]}</title>\n'
            f'{fonts}<style>\n{BASE}{(deck / "project/deck.css").read_text()}{CHROME}</style>\n</head>\n<body>\n<div id="stage">\n' + "\n".join(sections) +
            f'\n</div>\n<div id="count"></div>\n<div id="notes"></div>\n<script>\n{SCRIPT}</script>\n</body>\n</html>\n')
    (deck / "index.html").write_text(page)
    print(f"wrote {deck / 'index.html'}: {len(sections)} slides")


if __name__ == "__main__":
    main()
