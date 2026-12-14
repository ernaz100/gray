"""The text input of jobs/uem_text.patch, on random numbers: python tests/uem_text.py <UniEgoMotion code with the patch> (CPU, a minute)."""
import sys, tempfile, os
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from config.defaults import get_cfg_defaults
from model.uniegomotion import UniEgoMotion
from dataset.text import SentenceText, LONGEST

def cfg(text):
    c = get_cfg_defaults(); c.merge_from_file(sys.argv[1] + "/config/uem.yaml"); c.DATA.COND_TEXT = text; c.freeze(); return c

torch.manual_seed(0)
B, T = 3, 80
model = UniEgoMotion(cfg(True)).eval()
plain = UniEgoMotion(cfg(False)).eval()
assert list(model.state_dict()) == list(plain.state_dict()), "same parameters with and without text"
print("parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M; same names with and without text")
plain.load_state_dict(model.state_dict())

x, t = torch.randn(B, T, 243), torch.tensor([10, 500, 990])
valid = torch.zeros(B, LONGEST, dtype=torch.long); valid[0, :12] = 1; valid[1, :30] = 1
y = {"traj": torch.randn(B, T, 18), "img_embs": torch.randn(B, T, 1024), "valid_img_embs": torch.ones(B, T, dtype=torch.long),
     "valid_frames": torch.ones(B, T, dtype=torch.long), "text_embs": torch.randn(B, LONGEST, 768), "valid_text_embs": valid,
     "traj_mask": torch.zeros(B, T, dtype=torch.long), "img_mask": torch.zeros(B, T, dtype=torch.long)}
def run(m, **change):
    with torch.no_grad():
        return m(x, t, {**y, **change})
base = run(model)
assert base.shape == (B, T, 243)
far = lambda a, b: (a - b).abs().amax(dim=(1, 2))
other = y["text_embs"].clone(); other[:, :12] = torch.randn(B, 12, 768)
d = far(base, run(model, text_embs=other))
print("other words in the first 12 places  -> change per sample:", d.tolist()); assert d[0] > 1e-4 and d[1] > 1e-4 and d[2] < 1e-6
pad = y["text_embs"].clone(); pad[0, 12:] = 9.0; pad[1, 30:] = -9.0; pad[2] = 5.0
d = far(base, run(model, text_embs=pad))
print("other numbers where no word piece is -> change per sample:", d.tolist()); assert d.max() < 1e-5
hidden = run(model, text_mask=torch.tensor([1, 0, 0]))
d = far(base, hidden)
print("sentence of sample 0 hidden          -> change per sample:", d.tolist()); assert d[0] > 1e-4 and d[1:].max() < 1e-5
none = valid.clone(); none[0] = 0
d = far(hidden, run(model, valid_text_embs=none))
print("hidden against no sentence in the data:", d.tolist()); assert d.max() < 1e-5
allhidden = run(model, text_mask=torch.ones(B, dtype=torch.long))
yy = {k: v for k, v in y.items() if not k.startswith(("text", "valid_text"))}
with torch.no_grad():
    absent = model(x, t, yy)
print("all hidden against no text given at all:", far(allhidden, absent).tolist()); assert far(allhidden, absent).max() < 1e-5
with torch.no_grad():
    print("model without text ignores the text    :", far(plain(x, t, y), plain(x, t, yy)).tolist())
    unc = model(x, t, y, cond_scale=2.0, diffusion=object())
print("guidance pass runs:", tuple(unc.shape))
model.train(); model.cond_mask_prob["text"] = 0.5
torch.manual_seed(1)
yt = {k: v for k, v in y.items() if k not in ("traj_mask", "img_mask")}
out = model(x, t, yt); out.sum().backward()
g = model.embed_text_cond.weight.grad
print("training pass runs; gradient reaches the text layer:", bool(g is not None and g.abs().sum() > 0), "| and the text mask token:", bool(model.mask_tokens["text"].grad is not None))

# the sentence of a window
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(tmp + "/uniegomotion")
    lengths = [5, 77, 9, 4, 6]
    rows = np.concatenate([[0], np.cumsum(lengths)])
    tokens = np.concatenate([np.full((n, 768), i + 1, dtype=np.float16) for i, n in enumerate(lengths)])
    np.save(tmp + "/uniegomotion/text_val.npy", tokens)
    torch.save({"takes": {"take": {"first": 100, "begin": np.array([60, 135, 210, 230, 400]), "end": np.array([135, 200, 285, 240, 400]), "row": rows},
                         "silent": {"first": 0, "begin": np.array([], dtype=np.int64), "end": np.array([], dtype=np.int64), "row": np.array([0])}}},
               tmp + "/uniegomotion/text_val.pt")
    text = SentenceText(tmp, "val")
    # segment starts at 30-per-second frame 0 after ``first``: window start s (30 per second) is track frame (100 + s) // 2
    # sentences run over track frames 60-135, 135-200, 210-285, a short one inside the third (230-240) and one of no length (400):
    # nothing before 60, in the gap 200-210, or from 285 on; after the short one has ended the third is under way again
    for start, want in ((0, None), (18, None), (20, 0), (168, 0), (170, 1), (298, 1), (300, None), (318, None), (320, 2), (358, 2), (360, 3), (378, 3),
                        (380, 2), (468, 2), (470, None), (700, None), (9000, None)):
        embs, ok = text.get("take___0___1797", start)
        if want is None:
            assert int(ok.sum()) == 0 and float(embs.abs().sum()) == 0, (start, "wanted none")
        else:
            got = int(embs[0, 0]) - 1
            assert got == want and int(ok.sum()) == lengths[want] and float(embs[ok == 0].abs().sum()) == 0, (start, got, want)
    embs, ok = text.get("take___300___1797", 40)   # a later segment of the same take: frame (100 + 300 + 40) // 2 = 220
    assert int(embs[0, 0]) - 1 == 2
    embs, ok = text.get("silent___0___1797", 30); assert int(ok.sum()) == 0
    embs, ok = text.get("unknown___0___1797", 30); assert int(ok.sum()) == 0
    print("sentence of a window: the one under way at its first frame; none before, between or after sentences")
print("all checks passed")
