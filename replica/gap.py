"""Stage 2 (torch env): how well head-v5 reads free space from Replica renders, against real Nymeria frames.

Everything is given the frame at now only (history 1, no text), which training covers (random history, 10 % without text).
Measure: |guess - truth| of the blocked distance in the three directions inside the view (ahead, +-22.5 degrees), metres.
"""
import sys, json, math, numpy as np, torch
from pathlib import Path
from paths import LOCAL as L, DATA as D, REPO, WORK
sys.path.insert(0, str(REPO))
from gray import frames, head
from gray.ground import Ground
from gray.moments import FUTURE, HISTORY, to_world
from gray.seen import Seen
from scipy.stats import spearmanr
device = 'cuda'; torch.manual_seed(0)
model, mean, std, config = head.load(D / 'runs/head-v5', device)
sys.path.insert(0, str(L / 'dinov3'))
from dinov3.hub.backbones import dinov3_vits16
backbone = dinov3_vits16(weights=str(D / 'weights/dinov3_vits16.pth')).to(device).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

@torch.no_grad()
def encode(images):
    """(N, 224, 224, 3) values 0..255 -> class token (N, 384), grid (N, 49, 384)."""
    cls, grid = [], []
    for part in torch.split(torch.as_tensor(np.asarray(images, dtype=np.float32)), 64):
        f = backbone.forward_features((part.to(device).permute(0, 3, 1, 2) / 255 - MEAN) / STD)
        tokens = f['x_norm_patchtokens'].float()
        cls.append(f['x_norm_clstoken'].float().cpu())
        grid.append(torch.nn.functional.avg_pool2d(tokens.reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1).cpu())
    return torch.cat(cls), torch.cat(grid)

@torch.no_grad()
def guess(pose, image, patches, history=1):
    """pose (N, H, 9) and image (N, H, 384) with now last (H = 1 or 30), patches (N, 49, 384) -> blocked distances (N, 16) m."""
    out = []
    for i in range(0, len(pose), 256):
        p, im, g = (torch.as_tensor(np.asarray(v[i:i + 256], dtype=np.float32)).to(device) for v in (pose, image, patches))
        n = len(p)
        if p.shape[1] == 1: p, im = p.expand(-1, HISTORY, -1), im.expand(-1, HISTORY, -1)
        batch = {'pose': torch.cat([p, p[:, -1:].expand(-1, FUTURE, -1)], 1), 'image': im, 'patches': g,
                 'text': torch.zeros(n, 1, 768, device=device), 'text_valid': torch.zeros(n, 1, dtype=torch.bool, device=device)}
        past, image_, seen, text, valid, patches_, future = head.inputs(batch, mean, std, history)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _c, free = model(past, image_, seen, torch.zeros_like(future), torch.zeros(n, device=device), text, valid, patches_, with_free=True)
        out.append((free.float().clamp(0, 1) * 5.0)[:, 16:].cpu())
    return torch.cat(out).numpy()

def report(name, said, truth):
    cols = [15, 0, 1]; s, t = said[:, cols], truth[:, cols]; ok = np.isfinite(t)
    err = np.abs(s - t)[ok]; flat = np.abs(np.median(t[ok]) - t[ok])
    boot = [np.abs(s - t)[np.random.default_rng(k).integers(len(s), size=len(s))][ok[np.random.default_rng(k).integers(len(s), size=len(s))]].mean() for k in range(200)]
    print(f"{name:58s} n={int(ok.sum()):5d}  error {err.mean():.2f} m (+-{np.std(boot):.2f})  always-the-median {flat.mean():.2f} m  rank correlation {spearmanr(s[ok], t[ok])[0]:.2f}  truth median {np.median(t[ok]):.2f}  guess median {np.median(s[ok]):.2f}", flush=True)
    return float(err.mean())

# --- real Nymeria frames -------------------------------------------------------------------------------------------------
m = dict(np.load(D / 'moments/moments.npz')); local = sorted(p.name for p in (D / 'grids').iterdir())
where = {q['sequence_id']: q['location'] for q in json.loads((D / 'index.json').read_text())['sequences']}
grounds = {p.stem: Ground(p) for p in (D / 'ground').glob('*.npz')}
seen_frames = Seen(D / 'videos', D / 'lens.json'); rng = np.random.default_rng(0)
real = {}
for split, held in (('held-out homes', True), ('a training home (Loc_08)', False)):
    rows = np.flatnonzero(m['subset'] & (m['held'] == held) & np.isin(m['sequence'], local)); rows = rng.permutation(rows)[:1500]
    P1, P30, I1, I30, G, T, pictures = [], [], [], [], [], [], []
    for r in rows:
        name, now = str(m['sequence'][r]), int(m['now'][r])
        t = np.load(D / 'tracks' / f'{name}.npz'); ground = grounds.get(where[name])
        g_rows = np.load(D / 'grids' / name / 'rows.npy')
        if ground is None or name not in set(ground.data['recordings'].tolist()) or now < HISTORY or not t['valid'][now - HISTORY + 1: now + 1].all() or g_rows[now] < 0: continue
        pose = t['pose'][now]; yaw = float(frames.heading(torch.from_numpy(pose[None, 3:])))
        truth = ground.distances(to_world(pose[None, :3].astype(np.float64), float(t['floor'][now])), np.array([np.arctan2(-np.cos(yaw), -np.sin(yaw))]))['blocked'][0]
        dino = np.load(D / 'pinhole' / name / 'dino.npy', mmap_mode='r')
        P30.append(t['pose'][now - HISTORY + 1: now + 1]); I30.append(np.array(dino[now - HISTORY + 1: now + 1], dtype=np.float32))
        G.append(np.array(np.load(D / 'grids' / name / 'patches.npy', mmap_mode='r')[g_rows[now]], dtype=np.float32)); T.append(truth)
        if len(pictures) < 150 and (D / 'videos' / name / 'preview_rgb.mp4').exists():
            try: pictures.append((len(T) - 1, seen_frames.view(name, now, side=896).astype(np.float32).reshape(224, 4, 224, 4, 3).mean((1, 3))))
            except Exception as e: print('no picture', name, now, type(e).__name__, e)
    P30, I30, G, T = np.stack(P30), np.stack(I30), np.stack(G), np.stack(T)
    print(f'\n{split}: {len(T)} moments, {len(pictures)} decoded pictures')
    report(f'  stored features, 2 s of history', guess(P30, I30, G, HISTORY), T)
    report(f'  stored features, the frame at now only', guess(P30[:, -1:], I30[:, -1:], G), T)
    if pictures:
        at = np.array([i for i, _ in pictures]); pics = np.stack([p for _, p in pictures]); cls, grid = encode(pics)
        cos = torch.nn.functional.cosine_similarity(cls, torch.as_tensor(I30[at, -1]), dim=-1)
        print(f'  my encoding of the decoded pictures against the stored class token: cosine {cos.mean():.3f} (min {cos.min():.3f}); picture brightness {pics.mean():.1f}')
        report(f'  decoded pictures re-encoded here, now only ({len(at)})', guess(P30[at, -1:], cls[:, None].numpy(), grid.numpy()), T[at])
        report(f'  the same {len(at)} moments from stored features', guess(P30[at, -1:], I30[at, -1:], G[at]), T[at])
        real[split] = pics
np.save(WORK / 'real_pictures.npy', np.concatenate(list(real.values())).astype(np.uint8)) if real else None
bright = float(np.mean([p.mean() for p in real.values()])) if real else 110.0

# --- Replica -------------------------------------------------------------------------------------------------------------
v = np.load(WORK / 'replica_views.npz'); images = v['image'].astype(np.float32); T = v['blocked']; pose = v['pose'][:, None]
print(f'\nReplica: {len(T)} views of 18 scenes; brightness {images.mean():.1f} (Nymeria pictures {bright:.1f})')
h = {k: x.astype(np.float32) for k, x in np.load(WORK / 'replica_views_hdr.npz').items()}
auto = lambda x: np.clip(x * bright / x.mean((1, 2, 3), keepdims=True), 0, 255)  # each picture brought to Nymeria's mean, as a camera's exposure would
variants = {'vertex colours (Habitat), brightened': np.clip(images * bright / images.mean(), 0, 255),
            'vertex colours, each picture to Nymeria\'s mean': auto(images),
            'full textures, exposure 0.025 (the SDK default)': h['0.025'], 'full textures, exposure 0.014': h['0.014'], 'full textures, exposure 0.009': h['0.009'],
            'full textures, each picture to Nymeria\'s mean': auto(h['0.014'])}
said = {}
for name, pictures in variants.items():
    cls, grid = encode(pictures); said[name] = guess(pose, cls[:, None].numpy(), grid.numpy())
    report(f'  {name}', said[name], T)
big = np.isin(v['scene'], [s for s in np.unique(v['scene']) if 'apartment' in s])
best = "full textures, each picture to Nymeria's mean"
report('  apartments only (full textures)', said[best][big], T[big]); report('  hotel, offices, rooms (full textures)', said[best][~big], T[~big])
shuffled = np.random.default_rng(1).permutation(len(T)); report('  control: guesses of other views (full textures)', said[best][shuffled], T)
np.savez(WORK / 'gap_result.npz', said=said[best], said_vertex=said['vertex colours (Habitat), brightened'], truth=T, scene=v['scene'])
np.save(WORK / 'replica_pictures_full.npy', variants[best].astype(np.uint8))
