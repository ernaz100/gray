"""Episodes kept by loop.py --film as videos: what the camera saw next to the map with the path (habitat env: imageio, ffmpeg).

    env-habitat/bin/python film.py runs/test [more folders]
"""
import sys, numpy as np, imageio.v2 as imageio
from pathlib import Path
from PIL import Image, ImageDraw
SIDE = 448
for folder in map(Path, sys.argv[1:]):
    for path in sorted(folder.glob('*-*.npz')):
        d = np.load(path); pictures, track = d['pictures'], d['track']
        walkable, blocked, goal, origin, cell = d['walkable'], d['blocked'], d['goal'], d['origin'], float(d['cell'])
        rows, cols = np.nonzero(walkable | blocked); r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        base = np.full(walkable.shape + (3,), 255, np.uint8); base[walkable] = (225, 240, 225); base[goal] = (150, 215, 150); base[blocked] = (70, 70, 70)
        base = base[r0:r1, c0:c1][::-1]  # y up on the page
        scale = SIDE / max(base.shape[:2])
        plan = Image.fromarray(base).resize((round(base.shape[1] * scale), round(base.shape[0] * scale)), Image.NEAREST)
        canvas = Image.new('RGB', (SIDE, SIDE), 'white'); offset = ((SIDE - plan.width) // 2, (SIDE - plan.height) // 2); canvas.paste(plan, offset)
        def page(x, y):
            col, row = (x - origin[0]) / cell - c0, (y - origin[1]) / cell - r0
            return offset[0] + col * scale, offset[1] + (base.shape[0] - row) * scale
        points = [page(p[0], -p[2]) for p in track]
        with imageio.get_writer(path.with_suffix('.mp4'), fps=15, quality=8, macro_block_size=None) as writer:
            for i, picture in enumerate(pictures):
                view = Image.fromarray(picture).resize((SIDE, SIDE), Image.BICUBIC)
                top = canvas.copy(); draw = ImageDraw.Draw(top)
                if i: draw.line(points[: i + 1], fill=(200, 40, 40), width=3)
                x, y = points[i]; draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(200, 40, 40))
                R = track[i][3:].reshape(2, 3); f = np.array([R[0][2], np.cross(R[0], R[1])[2]])  # the view direction's x and z in the world
                f = f / max(np.linalg.norm(f), 1e-6); draw.line([x, y, x + 18 * f[0], y + 18 * f[1]], fill=(40, 40, 200), width=3)
                frame = Image.new('RGB', (2 * SIDE, SIDE + 28), 'white'); frame.paste(view, (0, 28)); frame.paste(top, (SIDE, 28))
                ImageDraw.Draw(frame).text((8, 7), f"{str(d['sentence'])}   {i / 15:4.1f} s   (green: within 1 m of it; grey: blocked)", fill=(0, 0, 0))
                writer.append_data(np.asarray(frame))
        Image.fromarray(np.concatenate([np.asarray(Image.fromarray(pictures[k]).resize((224, 224))) for k in np.linspace(0, len(pictures) - 1, 6).astype(int)], 1)).save(path.with_suffix('.jpg'))
        top = canvas.copy(); draw = ImageDraw.Draw(top); draw.line(points, fill=(200, 40, 40), width=3); x, y = points[0]; draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(40, 40, 200)); top.save(path.with_suffix('.map.png'))
        print(path.with_suffix('.mp4'))
