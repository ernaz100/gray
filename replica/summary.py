import json, sys, numpy as np
folder = sys.argv[1]
R = {t: json.load(open(f'{folder}/episodes-{t}.json')) for t in ('right', 'wrong', 'none')}
ever = lambda r: r['arrived_s'] is not None
print('same starts:', all(a['start_m'] == b['start_m'] == c['start_m'] and a['object'] == b['object'] for a, b, c in zip(*R.values())))
def line(rs):
    return (f"n={len(rs):3d}  some time {np.mean([ever(r) for r in rs]):4.0%}  at end {np.mean([r['there_at_end'] for r in rs]):4.0%}  covered {np.mean([r['covered'] for r in rs]):4.0%}  "
            f"refused {sum(r['refused_steps'] for r in rs) / sum(r['steps'] for r in rs):5.1%}  any refused {np.mean([r['refused_steps'] > 0 for r in rs]):4.0%}  walked {np.mean([r['walked_m'] for r in rs]):.1f} m  way {np.mean([r['start_m'] for r in rs]):.1f} m")
for t, rs in R.items(): print(f'{t:6s}', line(rs))
rng = np.random.default_rng(0); n = len(R['right']); i = rng.integers(n, size=(5000, n))
for key, f in (('some time', ever), ('at end', lambda r: r['there_at_end']), ('covered', lambda r: r['covered'])):
    a = np.array([f(r) for r in R['right']], float)
    for other in ('wrong', 'none'):
        o = np.array([f(r) for r in R[other]], float); d = (a[i] - o[i]).mean(1)
        print(f'{key}: right minus {other} {(a - o).mean():+.1%}  (95 %: {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%})')
for name, keep in (('object ahead at the start (within 40 degrees)', lambda r: r['bearing_deg'] <= 40), ('to the side (40 to 100)', lambda r: 40 < r['bearing_deg'] <= 100), ('behind (over 100)', lambda r: r['bearing_deg'] > 100),
                   ('way 2 to 3.5 m', lambda r: r['start_m'] <= 3.5), ('way 3.5 to 6 m', lambda r: r['start_m'] > 3.5)):
    k = [j for j, r in enumerate(R['right']) if keep(r)]
    print(f"{name:46s} n={len(k):3d}  " + '  '.join(f"{t} {np.mean([ever(R[t][j]) for j in k]):4.0%}" for t in R))
for key in ('object', 'scene'):
    for v in sorted({r[key] for r in R['right']}):
        k = [j for j, r in enumerate(R['right']) if r[key] == v]
        print(f"  {v:16s} n={len(k):3d}  " + '  '.join(f"{t} {np.mean([ever(R[t][j]) for j in k]):4.0%}" for t in R))
rs = R['right']; stuck = [r for r in rs if r['refused_steps'] >= 45]
print(f"episodes with 3 s or more of refused steps: {len(stuck) / len(rs):.0%}; they arrive in {np.mean([ever(r) for r in stuck]):.0%}; the others in {np.mean([ever(r) for r in rs if r['refused_steps'] < 45]):.0%}")
print('arrival time, median s:', np.median([r['arrived_s'] for r in rs if ever(r)]), '; of those that arrive, still there at the end:', f"{np.mean([r['there_at_end'] for r in rs if ever(r)]):.0%}")
