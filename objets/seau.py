"""Seaux distributeurs Seauclean, d'après la vraie photo (sources/images/p78, p79) : paroi lisse, bague d'inviolabilité, anse plate qui tombe devant, opercule rouge à fente en étoile.
--modele 5 | 10 | 20 | aquabasic | aquaplus ; --lingette 1 à 4 : la lingette seule, le seau de 10 L sert de cache (même caméra) ; --ensemble 1 : seau et lingette dans la même image (contrôle).
Pour l'image de gamme : seau('10', x, y, rot) puis lingette(3, x, y, rot) ; les deux renvoient un objet « racine » déplaçable."""
import sys, os; _i = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_i, os.path.dirname(_i)]
import studio as S, math, bpy, numpy as np
from mathutils import Vector, Matrix, noise
from seaux_outils import Groupe, photo2, non_tisse, feuille, froisser
#          rayon haut, rayon bas, hauteur totale, étiquette, échelle de l'étiquette
TAILLES = {'5': (105, 89, 192, 'seaux-et-sec.png', .71), '10': (128, 109, 258, 'seaux-et-sec.png', 1.0), '20': (162, 138, 335, 'seaux-et-sec.png', 1.3)}
TAILLES['aquabasic'] = TAILLES['10'][:3] + ('seaux-et-aquabasic.png', 1.0); TAILLES['aquaplus'] = TAILLES['10'][:3] + ('seaux-et-aquaplus.png', 1.0)
ROT = -14   # le seau est tourné vers l'appareil (azimut -22) ; l'étiquette, elle, lui fait exactement face

def balai(nom, chemin, coupe, mat, plan):
    """Fait glisser une coupe (largeur le long de plan, épaisseur vers l'extérieur) sur un chemin plan. coupe(i) -> liste de (l, e)."""
    V, F = [], []; N = len(chemin); m = len(coupe(0)); P = [Vector(p) for p in chemin]; w = Vector(plan).normalized()
    for i, p in enumerate(P):
        t = (P[min(i + 1, N - 1)] - P[max(i - 1, 0)]).normalized(); n = t.cross(w).normalized()
        for l, e in coupe(i): V.append(p + w * l + n * e)
    for i in range(N - 1):
        for j in range(m): a, b = i * m + j, i * m + (j + 1) % m; F.append((a, b, b + m, a + m))
    F += [tuple(range(m)), tuple(range((N - 1) * m, N * m))]; return S.objet(nom, V, F, mat, angle=40)
def opercule(z, ouvert=100, vers=52):
    """Petit clapet rouge posé au centre du couvercle : bague, membrane à six pétales (fente en étoile), capot relevé derrière."""
    rouge = S.matiere('opercule', '#c3271c', rug=.34, sss=.12, rayon=(1, .25, .15), echelle_sss=2, grain=.12, vari=.06); n = rouge.node_tree; lp = n.nodes.new('ShaderNodeLightPath'); mx = n.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.inputs[6].default_value = S.hexa('#c3271c'); mx.inputs[7].default_value = S.hexa('#b98a82'); n.links.new(lp.outputs['Is Diffuse Ray'], mx.inputs[0]); n.links.new(mx.outputs[2], n.nodes['Principled BSDF'].inputs['Base Color'])      # le rouge ne déteint qu'un peu sur la lingette
    noir = S.matiere('fond-trou', '#20110f', rug=.9)
    S.tour('op-bague', S.arrondir([(23, z - 1), (23, z + 3.6), (25, z + 5.4), (33, z + 4.6), (37, z + 2.2), (38.5, z - 1)], [0, .8, 1.2, 1.6, 1.4, 0], 5), rouge, 160); S.tour('op-fond', [(0, z - .2), (24, z - .2)], noir, 48)
    for k in range(6):       # pétales : bords libres, un peu soulevés vers le centre, jamais tout à fait pareils
        a0 = math.pi / 3 * k + .2; V, F = [], []; n, m = 10, 12; leve = 6.2 + 1.3 * noise.noise(Vector((k * 1.7, 3, 1)))
        for f in (0, 1):
            for i in range(n + 1):
                r = 3.4 + (23.6 - 3.4) * i / n; q = 1 - i / n; jeu = .55 + .25 * q
                for j in range(m + 1): da = (math.pi / 6 - jeu / r) * (2 * j / m - 1); V.append((r * math.cos(a0 + da), r * math.sin(a0 + da), z + 2.4 + leve * q ** 1.5 - 1.1 * abs(2 * j / m - 1) ** 2 * q - (1.1 if f else 0)))
        K = (n + 1) * (m + 1); g = lambda f, i, j: f * K + i * (m + 1) + j
        for f in (0, 1):
            for i in range(n):
                for j in range(m): F.append((g(f, i, j), g(f, i + 1, j), g(f, i + 1, j + 1), g(f, i, j + 1)))
        B = [(0, j) for j in range(m + 1)] + [(i, m) for i in range(1, n + 1)] + [(n, j) for j in range(m - 1, -1, -1)] + [(i, 0) for i in range(n - 1, 0, -1)]
        for a, b in zip(B, B[1:] + B[:1]): F.append((g(0, *a), g(0, *b), g(1, *b), g(1, *a)))
        S.objet('petale', V, F, rouge, angle=40)
    with Groupe('capot') as c:   # capot rond, creux dessous, languette de pouce, charnière à l'origine
        S.tour('capot-disque', S.arrondir([(0, 2.2), (20, 2.2), (22.5, 0), (24, 0), (24.6, 3.6), (22, 5.4), (0, 5.8)], [0, 1, .5, .5, 1, 2, 0], 5), rouge, 128); S.boite('languette', 15, 9, 1.8, .8, rouge, (0, -27, 1.2)); S.boite('charniere', 17, 6, 1.6, .7, rouge, (0, 27, .6))
        for o in bpy.data.objects:
            if o not in c.avant and o.name.startswith(('capot-disque', 'languette', 'charniere')): o.location.y -= S.mm(30)
    c.racine.rotation_mode = 'XYZ'; a = math.radians(vers); c.racine.location = (S.mm(-36.5 * math.sin(a)), S.mm(36.5 * math.cos(a)), S.mm(z + 4)); c.racine.rotation_euler = (math.radians(-ouvert), 0, a)
def plastique(nom, coul, rug): return S.matiere(nom, coul, rug=rug, sss=0, grain=0, vari=.04)      # PP blanc satiné ; sans diffusion interne : à cette échelle elle ne se voit pas et laissait des taches au débruitage
def seau(modele='10', x=0, y=0, rot=ROT, etiq=None, clapet=100):
    Rh, Rb, H, et, ke = TAILLES[modele]; zb = H - 31; e = 1.6
    with Groupe('seau-' + modele, x, y, rot) as g:
        blanc = plastique('seau', '#e7e8e3', .27); couv = plastique('couvercle', '#e8e9e4', .25); anse_m = plastique('anse', '#e9e9e4', .31); R = lambda z: Rb + (Rh - Rb) * z / zb
        def vie(a, r, z): return r + .22 * noise.noise(Vector((math.cos(a) * 1.6, math.sin(a) * 1.6, z / 90))) * (1 if r > 40 else 0)      # une paroi moulée n'est jamais un cylindre parfait
        zs = [zb * k / 14 for k in range(1, 14)]
        p = [(0, 6), (Rb - 13, 6), (Rb - 9, 0), (Rb - .35, 0), (Rb + .02, .8)] + [(R(z), z) for z in zs] + [(R(zb), zb + 4)]; S.tour('corps', S.arrondir(p, [0, 4, 2.5, .3, .4] + [0] * 14, 6), blanc, 256, onde=vie)
        # bague du seau, avec sa languette d'ouverture (trapèze en creux) face avant
        b0, b1 = zb, H - 13.2; prof = S.arrondir([(Rh - 1, b0 + 1.2), (Rh + 5.2, b0 + .4), (Rh + 6.4, b0 + 1.6), (Rh + 6.1, b1 - 1), (Rh + 5, b1), (Rh - 1, b1)], [0, .9, .9, .9, .8, 0], 5); d = []
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]): n = max(1, int(abs(z1 - z0) / .5)); d += [(r0 + (r1 - r0) * k / n, z0 + (z1 - z0) * k / n) for k in range(n)]
        d.append(prof[-1]); L = 31
        def languette(a, r, z):
            u = ((a + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) * Rh; r = vie(a, r, z)
            if r < Rh + 4 or abs(u) > L + 12: return r
            bord = L + (z - b0 - 3) * .55; q = min(bord - abs(u), z - (b0 + 4.2)); t = max(0, 1 - abs(q) / .8); r -= .7 * t * t * (3 - 2 * t)      # le trait du trapèze
            if q > 2 and abs(z - (b0 + 7.5)) < 1 and abs(u) < L - 9: r += .35 * max(0, math.sin(u * 2.6)) * (1 - abs(z - (b0 + 7.5)))               # petites stries pour le doigt
            return r
        S.tour('bague', d, blanc, 1536, onde=languette, angle=50)
        S.tour('gorge', [(Rh + 4.2, b1 - 2), (Rh + 4.2, H - 10.5)], blanc, 256, onde=vie)      # fond de la gorge entre bague et couvercle
        # couvercle : bourrelet, gorge, bord haut arrondi, creux, plateau à deux marches douces
        h = H; rp = Rh * .56
        S.tour('couvercle', S.arrondir([(Rh - 1, h - 12.2), (Rh + 5.8, h - 12.2), (Rh + 6.9, h - 11.2), (Rh + 6.6, h - 7.6), (Rh + 5, h - 6.6), (Rh + 4.9, h - 5.6), (Rh + 5.6, h - 4.6), (Rh + 4.6, h - .8), (Rh + 1.5, h), (Rh - 3, h - .4), (Rh - 5.5, h - 6), (Rh - 9, h - 8), (Rh - 20, h - 8.2), (rp + 2, h - 8), (rp, h - 7), (45, h - 6.8), (43.5, h - 7.6), (0, h - 7.6)], [0, .8, .8, .8, .5, .5, .8, 1.8, 1.6, 2, 3, 2.5, 2, 1, 1, .6, .6, 0], 5), couv, 256, onde=vie)
        opercule(h - 7.6, ouvert=clapet)
        # anse : bande plate qui pend devant et s'appuie sur la paroi, au-dessus de l'étiquette
        zp = b0 + 10; X = Rh + 15; bb = X * 1.05; phi = math.radians(55)
        for _ in range(30): zl = zp - bb * math.cos(phi); phi = math.asin(min(.99, (R(zl) + 4.6) / bb))
        dv = Vector((0, -math.sin(phi), -math.cos(phi))); pl = Vector((0, -math.cos(phi), math.sin(phi))); C = Vector((0, 0, zp)); N = 220; ch = [C + Vector((-X * math.cos(math.pi * k / N), 0, 0)) + dv * bb * math.sin(math.pi * k / N) + Vector((0, 0, 2.2 * math.sin(2 * math.pi * k / N))) for k in range(N + 1)]
        def coupe(i):
            t = i / N; k = min(1, t / .06, (1 - t) / .06); poignee = max(0, min(1, (.5 - abs(t - .5) - .34) / .012)); w = 4.2 + .9 * k + 1.0 * poignee; fente = 1 - .10 * max(0, 1 - abs(.5 - abs(t - .5) - .345) / .0035); w *= fente; ep = 1.7 * fente
            q = [(-w, -ep), (-w + 1.2, -ep - .7), (w - 1.2, -ep - .7), (w, -ep), (w, ep), (w - 1.3, ep + .15), (w - 2, ep - .5), (-w + 2, ep - .5), (-w + 1.3, ep + .15), (-w, ep)]; return S.arrondir(q, .5, 3, True)
        balai('anse', ch, coupe, anse_m, pl)
        for s in (-1, 1):
            o = S.tour('bouton', S.arrondir([(0, -2.6), (7.6, -2.6), (8.2, 1.6), (6.8, 2.7), (3.2, 2.9), (2.6, 2.1), (0, 2.1)], [0, .8, .9, .7, .4, .4, 0], 4), anse_m, 64); o.rotation_euler = (0, s * math.pi / 2, 0); o.location = (S.mm(s * X), 0, S.mm(zp))
            S.boite('patte', 7.5, 2.2, 17, .7, blanc, (s * (Rh + 8.5), -5.5, zp - 1.5)); S.boite('patte', 7.5, 2.2, 17, .7, blanc, (s * (Rh + 8.5), 5.5, zp - 1.5)); S.boite('platine', 2.4, 13, 17, .8, blanc, (s * (Rh + 10.6), 0, zp - 1.5))
        z0 = 20 * ke ** 1.1; z1 = z0 + 104 * ke; o = S.etiquette_cylindre('etiquette', R(z0), R(z1), z0, z1, math.degrees(168 * ke / ((R(z0) + R(z1)) / 2)), etiq or et, centre_deg=-98, coin=5, dep=.32, plis=.12, seg=160)
    r = g.racine; r['clapet'] = H - 7.6; print('seau', modele, 'étiquette', round(z0), round(z1), 'anse basse', round(zl)); return g
def lingette(n=3, x=0, y=0, rot=ROT, z=None, coul='#fbfbf8'):
    """Lingette simulée (objets/seaux_tissu.py ; formes dans textures/seaux-lingettes.npz). n : 1 le bout, 2 à moitié, 3 sortie, 4 détachée avec le bout suivant."""
    D = np.load(os.path.join(S.TEX, 'seaux-lingettes.npz')); z = TAILLES['10'][2] - 7.6 if z is None else z
    with Groupe('lingette-%d' % n, x, y, rot, z) as g:
        m = non_tisse('nt-lingette', coul, laisse=.22, relief=1.0, nuage=.10)
        for c in sorted(k[2:] for k in D.files if k.startswith('v_%d' % n)): feuille('lingette-' + c, D['v_' + c].astype(float), D['u_' + c].astype(float), m, graine=n, sub=2)
    return g
def lumiere_seau():
    """Le studio commun, réglé pour du plastique blanc sur fond clair : une longue boîte étroite fait le reflet vertical, un panneau noir à droite creuse l'ombre propre."""
    S.lumieres(420); L = bpy.data.objects; L['cle'].data.energy *= S.arg('cle', .98); L['contour'].data.energy *= S.arg('contour', .25); L['bande'].data.energy *= S.arg('bande', .12); L['fond'].data.energy *= S.arg('fond', 1.15)
    S._boite('reflet', (-760, -560, 330), (0, 0, 170), 95, 900, S.arg('reflet', 3.6))
    o = S.boite('drapeau', 4, 900, 900, 1, S.matiere('noir', '#050505', rug=1, vari=0), (640, -260, 330)); o.rotation_euler.z = math.radians(-18); o.visible_camera = False; o.visible_shadow = False
def cadre(attrape=(), sol_ombre=True): bpy.context.scene.cycles.adaptive_threshold = .006; lumiere_seau(); photo2(attrape=attrape, sol_ombre=sol_ombre, flou=sol_ombre, ombre=.8, cible=(0, 0, 268), distance=1560, azimut=-22, hauteur=14, focale=85, f=20)
if __name__ == '__main__':
    S.debut(monde=S.arg('monde', .165)); n = S.arg('lingette', 0); mod = S.arg('modele', '10'); g = seau(mod); att = ()
    if n:
        lingette(n)
        if not S.arg('ensemble', 0):
            for o in g.objets: o.is_holdout = True
            att = g.objets      # le seau ne se voit pas, mais il reçoit l'ombre de la lingette (et rien d'autre)
    cadre(att, not att)
