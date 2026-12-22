"""Choisit les images de simulation, affine la grille, ajoute les cassures : blender -b -P objets/seaux_choix.py -- <dossier des simulations> -> textures/seaux-lingettes.npz"""
import sys, os; _i = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_i, os.path.dirname(_i)]
import numpy as np, math, studio as S
from seaux_outils import froisser
src = sys.argv[sys.argv.index('--') + 1]
def affiner(P, k=2):
    def ax(A):   # Catmull-Rom sur l'axe 0
        n = len(A); B = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]]); t = np.linspace(0, n - 1, (n - 1) * k + 1); i = np.minimum(t.astype(int), n - 2); f = (t - i)[:, None, None]; a, b, c, d = B[i], B[i + 1], B[i + 2], B[i + 3]; return b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))
    return ax(ax(P).transpose(1, 0, 2)).transpose(1, 0, 2)
def lisser(P, n=2):
    for _ in range(n):
        for a in (0, 1): Q = np.moveaxis(P, a, 0).copy(); Q[1:-1] = Q[1:-1] * .5 + (Q[:-2] + Q[2:]) * .25; P = np.moveaxis(Q, 0, a)
    return P
#      nom, fichier, image, échelle, (inclinaison°, décalage), froissage
_e = sys.argv[sys.argv.index('--') + 2:]; ESSAI = (_e[0], int(_e[1]), float(_e[2])) if _e else ('p3a-3', 12, 1.0)
C = [('1', 'p1-7', 13, .92, 0, (0, 0, 0), .55), ('2', 'p2-6', 14, .95, 0, (0, 0, 0), .8), ('3', *ESSAI, 0, (0, 0, 0), .9), ('4a', 'p4-3', 7, .84, 11, (34, 6, 62), .9), ('4b', 'p1-7', 16, .86, 0, (0, 0, 0), .55)]
out = {}
for nom, f, im, ech, inc, dec, fr in C:
    d = np.load(f'{src}/{f}.npz'); P = affiner(lisser(d['p'][im].astype(float), 1), 2) * ech; nv, nu = P.shape[:2]; W, L = float(d['W']) * ech, float(d['L']) * ech; U = np.stack(np.meshgrid(np.linspace(0, W / 60, nu), np.linspace(0, L / 60, nv)), -1)
    if nom == '3':   # image au repos : éventail plus ouvert, coins qui retombent, haut penché vers l'avant
        H = P[..., 2].max(); q = np.clip(P[..., 2] / H, 0, 1); x0 = P[..., 0].copy(); P[..., 0] = x0 * (1 + .42 * q ** .8) + 7 * q ** 2; e = np.abs(x0) / np.abs(x0).max(); P[..., 2] -= 26 * e ** 2 * q ** 2 + 5 * q ** 3; P[..., 1] = P[..., 1] * (1 + .15 * q) - 24 * q ** 2.6
    P = froisser(P, U, fr, graine=ord(nom[0]) + len(nom), etire=(1, .55)); r = np.random.default_rng(3); P[-1] += (P[-1] - P[-2]) * r.uniform(-.25, .3, (nu, 1)); P[0] += (P[0] - P[1]) * r.uniform(-.25, .3, (nu, 1))
    if inc: a = math.radians(inc); x, z = P[..., 0].copy(), P[..., 2].copy(); P[..., 0] = x * math.cos(a) + z * math.sin(a); P[..., 2] = z * math.cos(a) - x * math.sin(a)
    if nom == '4a': P[..., 2] -= P[..., 2].min(); P[..., 0] -= P[..., 0].mean()
    out['v_' + nom] = (P + dec).astype(np.float32); out['u_' + nom] = U.astype(np.float32); print('FORME', nom, P.shape, P.min((0, 1)).round(), P.max((0, 1)).round())
np.savez_compressed(os.path.join(S.TEX, 'seaux-lingettes.npz'), **out)
