"""python objets/toiles_textures.py : cartes répétables de la famille TOILES. Une tuile = 40 mm x 40 mm."""
import numpy as np, cv2, os
T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'textures'); N = 1024
def fib(nb, long, ep, courbe, seed, val=(70, 255), sens=None, ecart=.5):
    g = np.zeros((N, N), np.uint8); r = np.random.default_rng(seed)
    for _ in range(nb):
        x, y = r.random(2) * N; a = r.random() * 6.283 if sens is None else sens + r.normal(0, ecart); L = long * r.uniform(.5, 1.5); n = 14; k = r.normal(0, courbe); P = np.zeros((n, 2))
        for i in range(n): P[i] = x, y; x += np.cos(a) * L / n; y += np.sin(a) * L / n; a += k / n + r.normal(0, .06)
        c = int(r.integers(*val))
        for dx in (-N, 0, N):
            for dy in (-N, 0, N):
                Q = P + (dx, dy)
                if Q.max(0).min() < 0 or Q.min(0).max() > N: continue
                cv2.polylines(g, [np.round(Q * 8).astype(np.int32)], False, c, max(1, int(round(ep * r.uniform(.7, 1.4)))), cv2.LINE_AA, 3)
    return g.astype(np.float32)
def flou(a, s): p = int(s * 4) + 1; return cv2.GaussianBlur(np.pad(a, p, mode='wrap'), (0, 0), s)[p:-p, p:-p]
def ec(n, a): cv2.imwrite(os.path.join(T, 'toiles-' + n), np.clip(a, 0, 255).astype(np.uint8)); print(n, os.path.getsize(os.path.join(T, 'toiles-' + n)) // 1024, 'Ko')
Y, X = np.mgrid[0:N, 0:N].astype(np.float32); r = np.random.default_rng(2)
# spunbond : fibres continues, nuages de densité, points soudés ovales en quinconce (pas 1,43 mm)
f = fib(5200, 700, 1.4, 2.2, 1, (60, 200)); f = f / f.max(); nu = flou(r.normal(size=(N, N)).astype(np.float32), 22); nu /= nu.std(); m = 22; p = N / m; pts = np.zeros((N, N), np.float32)
for j in range(2 * m):
    for i in range(m):
        cx, cy = (i + (.5 if j % 2 else 0) + .5) * p, (j + .5) * p / 2; dx = (X - cx + N / 2) % N - N / 2; dy = (Y - cy + N / 2) % N - N / 2; pts = np.maximum(pts, np.clip(1.6 - np.hypot(dx / (p * .19), dy / (p * .13)), 0, 1))
fh = f - flou(f, 26); fh = fh / fh.std(); ec('spunbond-fibres.png', 128 + 34 * fh); ec('spunbond-points.png', 255 * pts); #ec('spunbond.png', (130 + 75 * f + 3 * nu) * (1 - .85 * pts)); ec('spunbond-densite.png', 165 + 45 * f + 5 * nu - 105 * pts)
# feutre aiguilleté : fibres courtes en tous sens, paquets, petits trous d'aiguille
f = fib(16000, 150, 2, 2.5, 4, (50, 255)); q = flou(r.normal(size=(N, N)).astype(np.float32), 9); q /= q.std(); tr = np.zeros((N, N), np.float32)
for _ in range(1500): x, y = r.integers(0, N, 2); cv2.circle(tr, (int(x), int(y)), int(r.integers(3, 6)), float(r.uniform(.3, .8)), -1, cv2.LINE_AA)
ec('feutre.png', f * .55 + flou(f, 6) * .5 + 10 * q + 10 - 60 * flou(tr, 1.5))
