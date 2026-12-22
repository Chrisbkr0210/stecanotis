"""Ponceuse à main ronde (150 mm, aspiration) et ponceuse à renvoi d'angle, d'après la vraie photo p130. Aucune marque, aucun texte.
ponceuse_ronde(x, y, rot) et ponceuse_angle(x, y, rot) ; la poignée part vers +X avant rotation."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio as S, math, bpy
from mathutils import Vector, noise
from disques import avant, poser, cadre, TAU
def mats():
    M = bpy.data.materials.get
    if M('p-noir'): return {k: M('p-' + k) for k in ('noir', 'gomme', 'jaune', 'rouge', 'bleu', 'creme', 'chrome', 'alu', 'laiton', 'acier', 'vis')}
    m = S.matiere
    return {'noir': m('p-noir', '#1b1c1e', rug=.46, grain=.55, grain_taille=.45, vari=.08), 'gomme': m('p-gomme', '#161617', rug=.62, grain=.3, vari=.08), 'jaune': m('p-jaune', '#d6b930', rug=.55, grain=.3, grain_taille=.6, vari=.06),
            'rouge': m('p-rouge', '#8c2e2a', rug=.5, grain=.25, vari=.06), 'bleu': m('p-bleu', '#34495a', rug=.45, vari=.05), 'creme': m('p-creme', '#d9d6c8', rug=.42, grain=.2, vari=.08, sss=.1, echelle_sss=2),
            'chrome': m('p-chrome', '#c4c6c8', rug=.1, metal=1, vari=.04), 'alu': m('p-alu', '#b9bbbd', rug=.3, metal=1, vari=.07), 'laiton': m('p-laiton', '#b48d4c', rug=.25, metal=1), 'acier': m('p-acier', '#8d9094', rug=.24, metal=1), 'vis': m('p-vis', '#3b3d40', rug=.3, metal=1)}
def couche(o, axe='X', pos=(0, 0, 0), incl=0):
    """Tour couché : l'axe Z du profil devient +X (ou -Y)."""
    o.rotation_euler = (0, math.pi / 2 - math.radians(incl), 0) if axe == 'X' else (math.pi / 2, 0, 0); o.location = [S.mm(c) for c in pos]; return o
def six_pans(r, h, mat, seg=6, b=.6):
    p = [(r / math.cos(math.pi / 6) * math.cos(TAU * k / 6), r / math.cos(math.pi / 6) * math.sin(TAU * k / 6)) for k in range(6)]; o = S.extrusion('six-pans', p, h, mat, biseau=b); return o
def grille(nom, f, nu, nv, mat, ep=0, sub=1, biseau=0):
    V = [f(i / nu, j / nv) for i in range(nu + 1) for j in range(nv + 1)]; F = [(i * (nv + 1) + j, (i + 1) * (nv + 1) + j, (i + 1) * (nv + 1) + j + 1, i * (nv + 1) + j + 1) for i in range(nu) for j in range(nv)]
    o = S.objet(nom, V, F, mat, angle=180)
    if ep: m = o.modifiers.new('ep', 'SOLIDIFY'); m.thickness = S.mm(ep); m.offset = 0
    if biseau: m = o.modifiers.new('bi', 'BEVEL'); m.width = S.mm(biseau); m.segments = 3; m.limit_method = 'ANGLE'; m.angle_limit = math.radians(50); m.harden_normals = False
    return o
def anneau(nom, r0, z0, r1, z1, a0, a1, mat):
    return grille(nom, lambda u, v: ((r0 + (r1 - r0) * v) * math.cos(a0 + (a1 - a0) * u), (r0 + (r1 - r0) * v) * math.sin(a0 + (a1 - a0) * u), z0 + (z1 - z0) * v), 160, 3, mat)
def levier(x0, x1, l0, l1, zf, mat, ep=2, bord=4.5, nez=1, sens=1):
    """Levier embouti : nez arrondi, dessus légèrement bombé, bords rabattus vers le corps (sens=1 : vers le bas)."""
    def f(u, v):
        x = x0 + (x1 - x0) * (1 - (1 - u) ** 1.6 if nez else u); d = x - x0; l = l0 + (l1 - l0) * u; rn = l0
        if d < rn: l = max(.6, math.sqrt(max(0, rn * rn - (rn - d) ** 2)))
        w = 2 * v - 1; e = min(1, max(0, (abs(w) - .78) / .22)); return (x, w * l, zf(x) + sens * (1.3 * (1 - w * w) - bord * e * e) - sens * (bord * .8 * max(0, 1 - d / 5) ** 2))
    return grille('levier', f, 60, 28, mat, ep, biseau=.5)
def plateau_poncage(R, h, M, bagues=True):
    """Plateau : crochets noirs dessous, mousse de polyuréthane jaune, anneau imprimé sans texte."""
    S.tour('crochets', S.arrondir([(0, 0), (R - 1, 0), (R - .6, 1), (R - .8, 2.2), (0, 2.2)], .5, 3), M['gomme'], 192)
    S.tour('jaune', S.arrondir([(0, 2), (R - .6, 2), (R, 3.2), (R - .2, h * .5), (R - 3, h * .66), (R * .6, h), (0, h)], [0, .6, .8, 1.6, 2, 3, 0], 6), M['jaune'], 224)
    if bagues:
        g = lambda r: h * .66 + (R - 3 - r) / (R - 3 - R * .6) * h * .34 + .12; a, b = R - 10.5, R * .62
        anneau('ring-r', a, g(a), b, g(b), math.radians(-160), math.radians(-38), M['rouge']); anneau('ring-b', a, g(a), b, g(b), math.radians(-37), math.radians(60), M['bleu']); anneau('ring-r2', a, g(a), b, g(b), math.radians(61), math.radians(199), M['rouge'])
def ponceuse_ronde(x=0, y=0, rot=0, z=0):
    av = avant(); M = mats(); plateau_poncage(75, 14, M)
    S.tour('jupe', S.arrondir([(30, 13), (49, 13), (50.5, 14.5), (50.3, 18), (42.5, 29), (41, 35), (38.5, 36.5), (30, 36.5)], [0, 1, 1, 2, 5, 1.6, 1, 0], 6), M['gomme'], 192)
    S.tour('bague', S.arrondir([(30, 35), (41.5, 35.4), (43.5, 36.6), (43.5, 42), (42, 43.6), (40.3, 44), (40.3, 49), (39, 50.2), (30, 50.2)], [0, .8, .9, .9, .7, .5, .8, .7, 0], 5), M['creme'], 192)
    def ov(a, r, h): c = max(0, math.cos(a)); return r * (1 + (.13 * c ** 5 if h > 73 and r > 8 else 0))
    S.tour('moteur', S.arrondir([(30, 49), (37, 49.5), (37.6, 51), (37.6, 71), (36.8, 71.6), (36.8, 72.6), (40, 73.4), (43.2, 77), (43.6, 92), (42.6, 104), (39, 112), (30, 116.6), (14, 118.6), (0, 119)], [0, .8, .8, .5, .3, .3, 1.4, 3, 6, 5, 5, 7, 6, 0], 7), M['noir'], 224, onde=ov, angle=50)
    for k in range(5): a = math.radians(-150 + 30 * k); o = S.tour('vis', S.arrondir([(0, 1), (1.1, 1), (1.4, 1.6), (2.4, 1.6), (2.6, 0)], .3, 3), M['vis'], 32); o.rotation_euler = (0, math.pi / 2, a); o.location = [S.mm(c) for c in (37.1 * math.cos(a), 37.1 * math.sin(a), 61)]
    # bloc de valve, axe du levier, vis de laiton, poussoir
    b = S.boite('bloc', 38, 27, 27, 4, M['creme'], (62, 0, 93)); S.boite('bloc-bas', 30, 20, 14, 3, M['creme'], (60, 0, 78)); S.boite('chape', 12, 23, 13, 3, M['creme'], (74, 0, 109))
    couche(S.tour('axe', S.arrondir([(0, -15), (2.6, -15), (2.6, 15), (0, 15)], .6, 3), M['acier'], 40), 'Y', (74, 0, 112))
    o = six_pans(4.6, 5, M['laiton']); couche(o, 'Y', (58, -14.5, 92)); couche(S.tour('tige', S.arrondir([(0, 0), (6.2, 0), (6.2, 1.2), (3.2, 1.2), (3.2, 7), (0, 7)], .4, 3), M['laiton'], 40), 'Y', (58, -13, 92))
    S.tour('poussoir', S.arrondir([(0, 104), (3, 104), (3, 118), (0, 119)], .8, 4), M['acier'], 40).location.x = S.mm(56)
    zl = lambda q: 125.5 + 1.5 * math.sin((q + 26) / 100 * math.pi) - 7.5 * max(0, (q - 22) / 60) ** 1.7
    levier(-26, 82, 14.5, 12.5, zl, S.matiere('levier', '#c0c2c4', rug=.2, metal=1, vari=.07), 1.9, 5)
    # sortie d'aspiration : tube coudé, bague tournante, embout nervuré
    c = [(0, 0), (12.5, 0), (13.2, 1), (13.2, 30), (15.6, 31), (15.6, 42), (14.4, 43.2), (14.4, 47)]
    for k in range(4): h = 47 + 7 * k; c += [(16, h + .4), (16, h + 4.4), (14.6, h + 5), (14.6, h + 7)]
    c += [(16.8, 75.4), (16.8, 80), (15.6, 81), (12.6, 81), (12.2, 70), (0, 70)]
    couche(S.tour('aspiration', S.arrondir(c, .7, 4), M['noir'], 128, angle=40), 'X', (76, 0, 95), 6)
    # arrivée d'air, plus bas, avec raccord rapide
    S.tube('bras', [(66, 0, 80), (78, -3, 74), (92, -7, 72)], 8, M['noir'], res=16); o = six_pans(8.6, 9, M['noir'], b=.8); couche(o, 'X', (96, -7.6, 72)); o.location = [S.mm(v) for v in (96, -7.6, 72)]
    couche(S.tour('raccord', S.arrondir([(0, 0), (6.4, 0), (6.4, 5), (4.4, 6), (4.4, 10), (5.8, 11), (5.8, 14), (4.2, 15.5), (4.2, 21), (3, 22), (2.4, 20), (0, 20)], .5, 4), M['acier'], 64), 'X', (100, -7.6, 72))
    return poser(av, x, y, z, rot)
def ponceuse_angle(x=0, y=0, rot=0, z=0, bascule=15):
    av = avant(); M = mats(); plateau_poncage(25, 11, M, False)
    S.tour('ressort', [(9, 9)] + [(12.2 + 1.5 * math.sin(k * math.pi / 4), 10 + k * .42) for k in range(33)] + [(9, 24)], M['gomme'], 128)
    crans = lambda a, r, h: r + (.38 * abs(math.sin(a * 38)) if 29 < h < 48 and r > 16 else 0)
    S.tour('molette', S.arrondir([(9, 22.5), (15.6, 22.5), (17, 24), (17, 27.5), (16.5, 28), (17, 29.4), (17, 30), (17, 47), (17, 47.6), (16.5, 49), (17, 49.6), (17, 53), (15.2, 55), (9, 55)], [0, .8, .8, .3, .3, .3, 0, 0, .3, .3, .3, .9, .8, 0], 4), M['alu'], 640, onde=crans)
    S.tour('tete', S.arrondir([(9, 54), (13.8, 54), (14.4, 55), (14.4, 87), (12.6, 90), (8, 91), (0, 91)], [0, .5, .6, 1.5, 1.4, 1.2, 0], 6), M['chrome'], 160)
    ax = 71; X = lambda o, q=0: couche(o, 'X', (q, 0, ax))
    X(S.tour('col', S.arrondir([(0, 4), (11.2, 4), (11.2, 17), (12.8, 21), (12.8, 28), (0, 28)], [0, .5, 2, 2, .6, 0], 6), M['chrome'], 128)); o = six_pans(14, 9, M['chrome'], b=1); X(o, 32); X(S.tour('joint', S.arrondir([(0, 36), (15.4, 36), (16.4, 37), (16.4, 39.6), (15.4, 40.6), (0, 40.6)], .8, 4), M['rouge'], 128))
    corps = S.arrondir([(0, 40), (16, 40), (17.6, 42), (18.4, 60), (17.2, 63), (17.2, 65), (19, 68), (19.8, 90), (19, 118), (18, 142), (18.6, 160), (19.4, 164), (19.4, 178), (17.4, 182), (0, 182)], [0, 1.4, 4, 1.5, .8, .8, 2, 14, 14, 8, 3, 1.2, 1.6, 1.6, 0], 7)
    X(S.tour('corps', corps, M['noir'], 192, angle=45))
    def r_de(h):
        for (a, b), (c, d) in zip(corps, corps[1:]):
            if b <= h <= d and d > b: return a + (c - a) * (h - b) / (d - b)
        return 18
    for cote in (-1, 1):   # inserts de prise en main, quadrillés
        def f(u, v):
            h = 76 + 80 * u; k = min(1, 6 * u, 6 * (1 - u)); w = (2 * v - 1) * 52 * (1 - (1 - k) ** 2 * .75); a = math.radians(90 * cote + 14 * cote + w)
            b = min(1, 8 * (1 - abs(2 * v - 1)), 14 * u + .0, 14 * (1 - u)); q = max(0, 1 - 4 * abs(((h + w * .35) / 5.2) % 1 - .5) * .9) ; q2 = max(0, 1 - 4 * abs(((h - w * .35) / 5.2) % 1 - .5) * .9); r = r_de(h) + (1.5 - .75 * max(q, q2)) * b - .25 * (1 - b)
            return (h, r * math.sin(a), ax + r * math.cos(a))
        grille('insert', f, 260, 130, M['rouge'])
    for h in (47, 51.5, 56): X(S.tour('nervure', S.arrondir([(0, h), (18.4, h), (18.9, h + .6), (18.9, h + 1.8), (18.4, h + 2.4), (0, h + 2.4)], .4, 3), M['gomme'], 128))
    for k in range(4): a = math.radians(45 + 90 * k); couche(S.tour('vis', S.arrondir([(0, 1), (1.2, 1), (1.5, 1.8), (2.6, 1.8), (2.8, 0)], .3, 3), M['acier'], 32), 'X', (181.6, 13 * math.sin(a), ax + 13 * math.cos(a)))
    X(S.tour('entree', S.arrondir([(0, 180), (8.6, 180), (8.6, 186), (6.2, 187), (6.2, 190), (7.4, 191), (7.4, 194), (5.4, 195.5), (5.4, 201), (0, 201)], .6, 4), M['acier'], 96))
    zl = lambda q: ax - 24.5 - 6.5 * min(1, max(0, (118 - q) / 55)) ** .8 + 0 * q
    levier(66, 146, 7.5, 6.5, zl, M['chrome'], 1.6, 3, sens=-1); S.boite('chape', 9, 10, 12, 2, M['noir'], (143, 0, ax - 22)); couche(S.tour('goupille', S.arrondir([(0, -6), (1.6, -6), (1.6, 6), (0, 6)], .4, 3), M['acier'], 32), 'Y', (143, 0, ax - 24)); S.tour('poussoir', [(0, ax - 28), (2.2, ax - 28), (2.2, ax - 15), (0, ax - 15)], M['laiton'], 32).location.x = S.mm(112)
    return poser(av, x, y, z + 25 * math.sin(math.radians(bascule)), rot, by=bascule)
if __name__ == '__main__':
    S.debut(); ponceuse_ronde(-62, 42, -8); ponceuse_angle(26, -62, -14); S.lumieres(330); S.sol(); cadre(); S.photo(cible=(60, -4, 44), distance=1790, azimut=S.arg('azimut', -22), hauteur=38, focale=140, f=40)
