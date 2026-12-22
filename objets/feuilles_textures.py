"""python objets/feuilles_textures.py : cartes des non-tissés (répétables) -> textures/feuilles-*.png. Une tuile = 120 mm (2048 px, 17 px/mm).
-h = hauteur (relief et densité de fibres), -a = matière (1) ou trou (0). Les trous sont en quinconce, les fibres sont repoussées autour comme par les jets d'eau."""
import numpy as np, cv2, os, sys
T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'textures'); N = 2048; MM = N / 120.
Y, X = np.mgrid[0:N, 0:N].astype(np.float32)
def fibres(nb, long, ep, sens=None, ecart=.5, courbe=.5, seed=1, val=(90, 255), fond=0):
    g = np.full((N, N), fond, np.uint8); r = np.random.default_rng(seed)
    for _ in range(nb):
        x, y = r.random(2) * N; a = r.random() * 6.283 if sens is None else sens + r.normal(0, ecart); L = long * r.uniform(.5, 1.6); n = 10; k = r.normal(0, courbe); P = []
        for i in range(n): P.append((x, y)); x += np.cos(a) * L / n; y += np.sin(a) * L / n; a += k / n + r.normal(0, .08)
        P = np.array(P); c = int(r.integers(*val)); e = max(1, int(round(ep * r.uniform(.6, 1.5)))); x0, y0 = P.min(0); x1, y1 = P.max(0)
        for dx in (-N, 0, N):
            for dy in (-N, 0, N):
                if x1 + dx < 0 or y1 + dy < 0 or x0 + dx > N or y0 + dy > N: continue
                cv2.polylines(g, [np.round((P + (dx, dy)) * 8).astype(np.int32)], False, c, e, cv2.LINE_AA, 3)
    return g.astype(np.float32) / 255
def flou(a, s): p = int(s * 4) + 1; return cv2.GaussianBlur(np.pad(a, p, mode='wrap'), (0, 0), s)[p:-p, p:-p]
def norme(a, lo=1, hi=99): q = np.percentile(a, [lo, hi]); return np.clip((a - q[0]) / (q[1] - q[0]), 0, 1)
def ecrire(n, a):
    if len(sys.argv) > 1 and not any(n.startswith(k) for k in sys.argv[1:]): return
    p = os.path.join(T, 'feuilles-' + n + '.png'); cv2.imwrite(p, (np.round(np.clip(a, 0, 1) * 42) * 255 / 42).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9]); print(n, os.path.getsize(p) // 1024, 'Ko')
def voile(seed, nb=26000, ecart=.45, sens=0, long=240): a = fibres(nb, long, 1.6, sens, ecart, .7, seed, (70, 255), 40); return norme(a * .7 + flou(a, 3) * 1.1 + flou(a, 20) * 1.2)
def reseau(nx, ny, rx, ry, jeu, seed):
    """nx colonnes, ny rangées (pair) par tuile, trous en quinconce de demi-axes rx, ry (mm). Rend r (distance normée) et le vecteur vers le centre du trou le plus proche."""
    px, py = N / nx, N / ny; g = np.random.default_rng(seed); J = g.normal(0, jeu, (ny, nx, 2)); S = g.normal(1, .09, (ny, nx)); best = np.full((N, N), 1e9, np.float32); CX = np.zeros((N, N), np.float32); CY = CX.copy()
    for j in range(-2, ny + 2):
        for i in range(-2, nx + 2):
            q = J[j % ny, i % nx]; s = S[j % ny, i % nx]; cx = (i + (.5 if j % 2 else 0) + q[0] + .25) * px; cy = (j + .5 + q[1]) * py
            x0, x1, y0, y1 = int(max(0, cx - px)), int(min(N, cx + px + 1)), int(max(0, cy - 1.6 * py)), int(min(N, cy + 1.6 * py + 1))
            if x1 <= x0 or y1 <= y0: continue
            d = np.hypot((X[y0:y1, x0:x1] - cx) / (rx * MM * s), (Y[y0:y1, x0:x1] - cy) / (ry * MM * s)); b = best[y0:y1, x0:x1]; m = d < b; b[m] = d[m]; CX[y0:y1, x0:x1][m] = cx; CY[y0:y1, x0:x1][m] = cy
    return best, CX, CY
def ajoure(nom, nx, ny, rx, ry, seed, jeu=.035, ecart=.55, pont=.5, creux=.55):
    if len(sys.argv) > 1 and nom not in sys.argv[1:]: return
    F = voile(seed, ecart=ecart); r, CX, CY = reseau(nx, ny, rx, ry, jeu, seed + 1); k = np.sqrt(np.maximum(r * r - .8, 0) + .02) / np.maximum(r, .05); k = 1 - (1 - k) * np.exp(-np.maximum(r - 1, 0) * 1.1)
    sx, sy = (CX + (X - CX) * k) % N, (CY + (Y - CY) * k) % N; G = cv2.remap(np.pad(F, ((0, 1), (0, 1)), mode='wrap'), sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR)
    bruit = flou(np.random.default_rng(seed + 5).normal(0, 1, (N, N)).astype(np.float32), 3); bruit /= bruit.std(); bord = r + bruit * .1; mat = np.clip((bord - .8) / .34, 0, 1); mat = mat * mat * (3 - 2 * mat)
    trav = fibres(9000, 90, 1.3, None, courbe=1.2, seed=seed + 9, val=(120, 255)); bosse = 1 - np.exp(-np.maximum(r - .75, 0) * 1.7)
    ecrire(nom + '-h', norme((creux * bosse + (1 - creux) * G) * (.25 + .75 * mat), .2, 99.8)); ecrire(nom + '-a', np.clip(mat + trav * pont * (1 - mat), 0, 1))
if __name__ == '__main__':
    ajoure('ajour', 30, 48, 1.02, .66, 11)                      # Haccpro 80 : pas de 4 x 2,5 mm, trous de 2 x 1,3 mm
    ajoure('fin', 40, 60, .72, .5, 31, pont=.6)                 # Haccpro 50 et Surfastnet : trous de 1,4 x 1 mm
    ajoure('carre', 60, 80, .42, .4, 51, jeu=.05, pont=.8)      # Stecartex : tout petits jours serrés
    v = voile(71, 30000, .8, 0, 300); ecrire('plein', norme(flou(v, 1) + 1.2 * norme(flou(v, 6)) + .8 * norme(flou(v, 24))))        # Polynet : voile plein et lisse
    g = np.random.default_rng(8)   # crêpe : rides courtes et serrées, en travers, qui s'interrompent (bruit passe-bande étiré)
    def anis(a, sx, sy): q = int(max(sx, sy) * 4) + 1; return cv2.GaussianBlur(np.pad(a, q, mode='wrap'), (0, 0), sigmaX=sx, sigmaY=sy)[q:-q, q:-q]
    w = g.normal(0, 1, (N, N)).astype(np.float32); c = sum(k * (lambda b: b / b.std())(anis(w if n == 0 else np.roll(w, 777, 0), a, b0) - anis(w if n == 0 else np.roll(w, 777, 0), a, b0 * 1.7)) for n, (k, a, b0) in enumerate(((1, 34, 4.2), (.55, 17, 2.6)))); ecrire('crepe', norme(c + .25 * v, 2, 98))
    f = voile(91, 24000, None and 0 or 1.5, 0, 90); ecrire('feutre', norme(f + .8 * norme(flou(g.normal(0, 1, (N, N)).astype(np.float32), 9))))   # aiguilleté : fibres courtes en tous sens
    # Bluetextra : points soudés clairs serrés, et petites griffes foncées imprimées dans tous les sens
    r, _, _ = reseau(66, 76, .55, .5, .13, 101); pts = np.clip((1.25 - r) / .5, 0, 1); ecrire('meltblown-h', norme(.75 * (1 - pts) + .3 * v)); ecrire('meltblown-p', pts)
    m = np.zeros((N, N), np.uint8); L = 38; pas = N / L
    for j in range(L):
        for i in range(L):
            if g.random() < .12: continue
            cx, cy = (i + .5 + g.normal(0, .27)) * pas, (j + .5 + g.normal(0, .27)) * pas; a0 = g.random() * 6.283
            for b in range(int(g.integers(2, 5))):
                a = a0 + b * g.uniform(1.0, 2.3); l = g.uniform(.9, 2.3) * MM
                for dx in (-N, 0, N):
                    for dy in (-N, 0, N):
                        p = np.array([(cx + dx, cy + dy), (cx + dx + np.cos(a) * l * .55 + g.normal(0, 1), cy + dy + np.sin(a) * l * .55), (cx + dx + np.cos(a + .2) * l, cy + dy + np.sin(a + .2) * l)])
                        if p.max() < -40 or p.min() > N + 40: continue
                        cv2.polylines(m, [np.round(p * 8).astype(np.int32)], False, 255, int(g.integers(6, 10)), cv2.LINE_AA, 3)
    m = flou(m.astype(np.float32) / 255, 1.2); ecrire('meltblown-m', np.clip(m * (1 - .75 * pts) * (.65 + .5 * v), 0, 1))
    # NT micro : tricot à fil lisse, côtes de 0,55 mm et mailles en V
    q = N / 216; col = X / q; u = (col % 1) - .5; vv = ((Y / (q * .82)) + np.abs(u) * 1.5) % 1; h = np.sqrt(np.clip(1 - (2 * u) ** 2, 0, 1)) * (.55 + .45 * np.sin(vv * np.pi)); ecrire('tricot', norme(h + .08 * v))
