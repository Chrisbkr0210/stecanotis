"""Seau distributeur 10 L (Seauclean). Options : --lingette 1 (une lingette sort) --etiquette et-seauclean.png"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import studio as S, math
from mathutils import Vector, noise
def seau(H=262, Rh=142, Rb=121, etiq='et-seauclean.png', x=0, y=0):
    """Mesures d'un seau PP rond de 10 L : diamètre haut 284, bas 242, hauteur 262."""
    blanc = S.pehd('seau', '#f3f4f1', .33); couv = S.pehd('couvercle', '#f5f6f4', .3); R = lambda z: Rb + (Rh - Rb) * z / H; e = 1.7
    p = [(0, 7), (Rb - 14, 7), (Rb - 9, 0), (Rb - 2, 0), (Rb + .3, 5), (R(200), 200), (R(200) + 5.5, 201), (R(206) + 5.6, 207), (R(207) + .5, 209), (R(222), 222), (R(222) + 9.5, 223), (R(231) + 9.8, 232), (R(232) + 1, 234), (R(250), 250), (R(250) + 5, 251), (R(H) + 5.2, H - 2), (R(H) + 3, H), (R(H) - e, H), (R(250) - e, 250), (Rb - e, 9), (0, 9)]
    corps = S.tour('corps', S.arrondir(p, [0, 4, 3, 3, 3, .8, 1.2, 1.2, .8, .8, 1.6, 1.6, .8, .8, 1.4, 1.6, .8, .5, 1, 4, 0], 5), blanc, 256)
    # couvercle : jupe crantée, gorge, plateau à nervures, puits de l'opercule
    r = R(H) + 8.5; z = H - 14; q = [(r - 1.2, z), (r + 1.6, z), (r + 1.2, z + 11), (r - 1, z + 19), (r - 6, z + 21), (r - 11, z + 20), (r - 14, z + 11), (r - 22, z + 10.4), (96, z + 12), (92, z + 14.5), (88, z + 14.5), (84, z + 12), (48, z + 13), (45, z + 17.5), (41, z + 17.5), (39, z + 14), (0, z + 14)]
    def crans(a, rr, zz): return rr + (.55 * max(0, math.cos(a * 60)) ** 3 if zz < z + 10 and rr > r else 0)
    S.tour('couvercle', S.arrondir(q, 1.6, 5), couv, 960, onde=crans)
    # languette d'inviolabilité
    for k in range(24): a = 2 * math.pi * (k + .5) / 24; o = S.boite('pont', 6, 2.2, 3, .6, couv, ((r + .4) * math.cos(a), (r + .4) * math.sin(a), z - 2.2)); o.rotation_euler.z = a + math.pi / 2
    S.tour('bague', S.arrondir([(r - 1, z - 9), (r + 1.8, z - 9), (r + 1.8, z - 4), (r - 1, z - 4), (r - 1, z - 9)], .5, 3), couv, 256)
    # opercule : bouchon à clapet, charnière, fente en étoile
    zt = z + 14; S.tour('puits', S.arrondir([(37, zt), (37, zt + 9), (34.5, zt + 9.6), (32, zt + 7), (15, zt + 5.5), (13, zt + 1), (0, zt + .5)], 1.4, 5), couv, 192)
    # anse : jonc de plastique, boucles dans deux oreilles
    al = math.radians(4); X = R(226) + 12
    for s in (-1, 1):
        o = S.tour('oreille', S.arrondir([(0, 0), (13, 0), (13, 4), (9, 8), (4.6, 8), (4.6, 3), (0, 3)], 1.1, 4), blanc, 64); o.rotation_euler = (0, s * math.pi / 2, 0); o.location = (S.mm(s * (X - 9)), 0, S.mm(226))
    pts = []
    for k in range(25): t = math.pi * k / 24; w = math.sin(t); pts.append(((X + 5) * -math.cos(t), -math.sin(t) * 158 * math.cos(math.radians(38)) - 2 * w, 226 - math.sin(t) * 158 * math.sin(math.radians(38))))
    S.tube('anse', pts, 2.6, blanc, res=16)
    m = pts[8:17]; S.tube('poignee', m, 6.2, S.pehd('poignee', '#eceeea', .45), res=16)
    S.etiquette_cylindre('etiquette', R(36), R(186), 36, 186, 142, etiq, coin=6)
    return z + 14
def lingette(z0, haut=165, coul='#f6f7f5', n=150):
    """Lingette pincée dans l'opercule : plis radiaux qui s'ouvrent vers le haut, bord coupé droit, bruit de tissu."""
    V, F, U = [], [], []; larg = 200
    for j in range(n + 1):
        v = j / n
        for i in range(n + 1):
            u = i / n - .5; w = v ** 1.35; a = u * 6.283 * 1.25; pli = 9 + 26 * v; r = 5 + 2.5 * math.sin(a * 3)
            xp, yp = r * math.cos(a), r * math.sin(a); xo = u * larg * (.42 + .5 * v); yo = pli * math.sin(u * 15 + 1.2 + v * 1.4) * (.75 + .5 * noise.noise(Vector((u * 3, v * 2, 1)))) + 18 * v * v
            b = noise.noise(Vector((u * 7, v * 6, 3))) * 7 * v + noise.noise(Vector((u * 24, v * 20, 5))) * 1.6 * v; k = min(1, w * 1.5); k = k * k * (3 - 2 * k)
            zc = z0 - 6 + haut * (v ** .92) - 40 * k * (abs(u) * 2) ** 2.2 * v + 12 * math.sin(u * 9 + 2) * v * v; V.append((xp + (xo - xp) * k + 14 * v * v, yp + (yo - yp) * k + b, zc)); U.append((u + .5, v))
    N = n + 1
    for j in range(n):
        for i in range(n): a = j * N + i; F.append((a, a + 1, a + N + 1, a + N))
    o = S.objet('lingette', V, F, S.non_tisse('nt-blanc', coul, 'non-tisse-ajoure.png', 'non-tisse-trous.png', rep=3.4, force=.6, dist=.3), angle=180); l = o.data.uv_layers.new(name='uv')
    for k, lp in enumerate(o.data.loops): l.data[k].uv = U[lp.vertex_index]
    S.cuire(o, 1); return o
if __name__ == '__main__':
    S.debut(); z = seau(etiq=S.arg('etiquette', 'et-seauclean.png'))
    if S.arg('lingette', 1): lingette(z)
    S.lumieres(420); S.sol(); S.photo(cible=(0, 0, 195), distance=2300, azimut=-14, hauteur=13, focale=140, f=16)
