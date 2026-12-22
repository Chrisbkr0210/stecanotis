"""Rouleaux, feuilles, boîtes et distributeurs. --modele recharges | boites | distributeurs | netotex
Pour l'image de gamme : rouleau(D, H, x, y, rot), pile(...), serviette(...), boite_carton(...) ; chacun renvoie un Groupe (g.racine se déplace)."""
import sys, os; _i = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_i, os.path.dirname(_i)]
import studio as S, math, bpy, numpy as np
from mathutils import Vector, noise
from seaux_outils import Groupe, photo2, non_tisse, feuille, froisser, fils
br = lambda *a: noise.noise(Vector(a))
def grille(nom, V, U, mat, lisse=40):
    """Maillage régulier (lignes, colonnes, 3) en mm, sans fils au bord."""
    return feuille(nom, V, U, mat, bord=False, sub=0)
def carton(nom='carton', coul='#bd9e78', cannelures=1.0):
    """Kraft : fibres fines, taches, cannelures à peine lisibles (pas de 7 mm)."""
    m = S.matiere(nom, coul, rug=.82, vari=.05); n = m.node_tree; N = lambda t: n.nodes.new('ShaderNode' + t); L = n.links.new; b = n.nodes['Principled BSDF']; g = N('TexCoord').outputs['Object']
    a = N('TexNoise'); a.inputs['Scale'].default_value = 60; a.inputs['Detail'].default_value = 6; L(g, a.inputs['Vector']); mp = N('Mapping'); mp.inputs['Scale'].default_value = (900, 900, 160); L(g, mp.inputs[0]); f = N('TexNoise'); f.inputs['Scale'].default_value = 1; f.inputs['Detail'].default_value = 3; L(mp.outputs[0], f.inputs['Vector'])
    r = N('ValToRGB'); c = S.hexa(coul); r.color_ramp.elements[0].position = .3; r.color_ramp.elements[0].color = (*[v * .86 for v in c[:3]], 1); r.color_ramp.elements[1].position = .72; r.color_ramp.elements[1].color = (*[min(1, v * 1.10) for v in c[:3]], 1); x = N('Mix'); x.data_type = 'FLOAT'; x.inputs[0].default_value = .78; L(a.outputs['Fac'], x.inputs[2]); L(f.outputs['Fac'], x.inputs[3]); L(x.outputs[0], r.inputs[0]); L(r.outputs[0], b.inputs['Base Color'])
    s = N('SeparateXYZ'); L(g, s.inputs[0]); k = N('Math'); k.operation = 'ADD'; L(s.outputs[0], k.inputs[0]); L(s.outputs[1], k.inputs[1]); w = N('Math'); w.operation = 'MULTIPLY'; w.inputs[1].default_value = 2 * math.pi / .0075; L(k.outputs[0], w.inputs[0]); z = N('Math'); z.operation = 'SINE'; L(w.outputs[0], z.inputs[0])
    u = N('Bump'); u.inputs['Strength'].default_value = .22 * cannelures; u.inputs['Distance'].default_value = S.mm(.12); L(z.outputs[0], u.inputs['Height']); u2 = N('Bump'); u2.inputs['Strength'].default_value = .25; u2.inputs['Distance'].default_value = S.mm(.08); L(f.outputs['Fac'], u2.inputs['Height']); L(u.outputs[0], u2.inputs['Normal']); L(u2.outputs[0], b.inputs['Normal']); return m

# ---------- rouleau de lingettes ----------
def rouleau(D=190, H=280, x=0, y=0, rot=0, trou=44, graine=1, mandrin=True, bout=True, couche=1.05, mat=None, coul='#f0f1ed', deroule=0, relache=1.0):
    """Rouleau debout : flanc en spirale de couches décalées, tour un peu bosselé, dernière feuille qui s'arrête sur une ligne et rebique d'un coin. deroule : longueur de feuille tirée au sol (mm)."""
    m = mat or non_tisse('nt-rouleau', coul, laisse=.08, relief=1.0, nuage=.09); R = D / 2; r0 = trou / 2 + (2.6 if mandrin else 0); rg = np.random.default_rng(graine); ha = rg.normal(0, .62, 400) * relache + 1.1 * relache * np.array([br(k * .13, graine, 2) for k in range(400)])
    with Groupe('rouleau', x, y, rot) as g:
        def ray(a, z): return R + .9 * br(math.cos(a) * 1.3, math.sin(a) * 1.3, z / 70 + graine) + .45 * br(math.cos(a) * 5, math.sin(a) * 5, z / 9 + graine * 3) + .30 * br(1, graine, z / 5.5) + .16 * br(math.cos(a) * 2, 3, z / 2.6) - .9 * math.exp(-z / 5) - .7 * math.exp(-(H - z) / 4)
        nA, nZ = 420, int(H / 2.2); V = np.zeros((nZ + 1, nA + 1, 3)); U = np.zeros((nZ + 1, nA + 1, 2)); A = np.linspace(0, 2 * math.pi, nA + 1)
        for j in range(nZ + 1):
            z = H * j / nZ
            for i, a in enumerate(A): q = ray(a % (2 * math.pi), z); V[j, i] = (q * math.cos(a), q * math.sin(a), z); U[j, i] = (z / 60, a * R / 60)
        grille('tour', V, U, m)
        # flanc : chaque couche a sa hauteur ; la spirale avance d'une couche par tour
        rr = np.arange(r0, R + .01, .35); nB = 540; B = np.linspace(0, 2 * math.pi, nB + 1); V = np.zeros((len(rr), nB + 1, 3)); U = np.zeros((len(rr), nB + 1, 2))
        for i, a in enumerate(B):
            for j, q in enumerate(rr):
                ph = (q - r0) / couche - a / (2 * math.pi) + 2; k = int(ph); f = ph - k; creux = .9 * max(0, 1 - min(f, 1 - f) / .16); e = min(1, (R - q) / 1.5); o = 1.4 * relache * br(math.cos(a) * q / 55, math.sin(a) * q / 55, graine * 5) + .25 * br(math.cos(a) * 9, math.sin(a) * 9, k * .7); ix = k + a / (2 * math.pi); i0 = int(ix); hk = ha[i0] * (1 - ix + i0) + ha[i0 + 1] * (ix - i0); z = H + (hk - creux + o) * min(1, (q - r0) / 3 + .4) - (1 - e) * .8
                s = min(q, ray(a % (2 * math.pi), H) - .1); V[j, i] = (s * math.cos(a), s * math.sin(a), z); U[j, i] = (q / 60 * 3, a * q / 60)
        grille('flanc', V, U, m)
        if mandrin: S.tour('mandrin', S.arrondir([(trou / 2, 2), (trou / 2, H - 3.5), (trou / 2 + 2.4, H - 3.5), (trou / 2 + 2.4, 2)], [0, .5, .5, 0], 3), carton('mandrin', '#a98563', 0), 96, onde=lambda a, r, z: r + .7 * math.cos(2 * a + graine))
        S.tour('fond-rouleau', [(0, 3), (trou / 2 + 3, 3)], S.matiere('nuit', '#1c1a17', rug=1), 48)
        # dernière feuille, puis (si demandé) la feuille tirée au sol
        a1 = -math.pi / 2 - math.radians(34); n, mz = 60, 60; V = np.zeros((mz + 1, n + 1, 3)); U = np.zeros((mz + 1, n + 1, 2))
        if bout:
            for j in range(mz + 1):
                z = H * j / mz
                for i in range(n + 1):
                    s = 95 * i / n; w = max(0, s - 60) / 35; c = max(0, z / H - .72) / .28; q = .35 + 1.5 * w ** 2 * (1 + .6 * br(z / 40, 3, graine)) + 15 * (w ** 2.2) * c ** 1.8; a = a1 - 95 / R + s / R; rq = ray(a % (2 * math.pi), z) + q; V[j, i] = (rq * math.cos(a) + 5 * w * c * math.cos(a + 1.57), rq * math.sin(a) + 5 * w * c * math.sin(a + 1.57), z + ha[3] * .4 + .5); U[j, i] = (z / 60, s / 60)
            V[:, -1] += (V[:, -1] - V[:, -2]) * np.random.default_rng(graine).uniform(-.25, .3, (mz + 1, 1)); feuille('derniere', V, U, m, sub=1, graine=graine, cotes='d', nb_mm=1.2, long=(.6, 2.2)); feuille('derniere-h', V[-2:], U[-2:], m, sub=0, bord=False)
        # duvet sur l'arête du haut : la silhouette n'est pas coupée au couteau
        P = [(Vector(((R - .6) * math.cos(a), (R - .6) * math.sin(a), H - .5)), Vector((math.cos(a) * .6, math.sin(a) * .6, .7)), Vector((-math.sin(a), math.cos(a), 0))) for a in np.arange(0, 2 * math.pi, 1 / R)]; fils('duvet', P, m, nb_mm=.55, long=(.4, 1.7), graine=graine)
        P = [(Vector((R * math.cos(a) * .998, R * math.sin(a) * .998, z)), Vector((math.cos(a), math.sin(a), .1)), Vector((0, 0, 1))) for z in np.arange(3, H, 3.) for a in np.random.default_rng(int(z) + graine).uniform(0, 6.283, 90)]; fils('duvet2', P, m, nb_mm=.5, long=(.3, 1.2), graine=graine + 5)
    return g
def meche(etat, x=0, y=0, z=0, rot=0, ech=1.0, coul='#f1f2ee'):
    """Une lingette simulée (voir seaux_tissu.py) posée ailleurs que sur le seau : au centre d'un rouleau, dans la fente d'une boîte."""
    D = np.load(os.path.join(S.TEX, 'seaux-lingettes.npz'))
    with Groupe('meche', x, y, rot, z) as g: feuille('meche-' + etat, D['v_' + etat].astype(float) * ech, D['u_' + etat].astype(float) * ech, non_tisse('nt-meche', coul), sub=2)
    return g

# ---------- feuilles, pile, serviette ----------
def a_plat(L, l, z, graine, vague=1.0, coin=0, n=46, dx=0, dy=0, da=0):
    """Une feuille posée : ondulation commune à la pile, un peu de sien, coin retourné en rouleau (rayon coin)."""
    V = np.zeros((n + 1, n + 1, 3)); U = np.zeros((n + 1, n + 1, 2)); c, s = math.cos(math.radians(da)), math.sin(math.radians(da)); r = coin
    for j in range(n + 1):
        for i in range(n + 1):
            x, y = (i / n - .5) * L, (j / n - .5) * l; h = z + vague * (1.6 * br(x / 150, y / 130, 5) + .8 * br(x / 55, y / 60, graine * 1.7) + .25 * br(x / 17, y / 19, graine)) ; b = max(abs(x) / L, abs(y) / l) * 2; h += vague * 1.1 * max(0, b - .8) * 5 * br(x / 38, y / 38, graine * 3.1); X, Y = x, y
            if r:
                d = (x / L + y / l) * (L + l) / 2 / 1.414 - (L + l) / 2 / 1.414 + coin_l
                if d > 0:
                    t = d / r; k = min(t, 2.6); av = r * math.sin(k) + (d - r * 2.6) * math.cos(2.6) * (t > 2.6); ht = r * (1 - math.cos(k)) + (d - r * 2.6) * math.sin(2.6) * (t > 2.6); X = x + (av - d) * .707; Y = y + (av - d) * .707; h += ht
            V[j, i] = (X * c - Y * s + dx, X * s + Y * c + dy, h); U[j, i] = ((x + L) / 60 + graine * .37, (y + l) / 60)
    return V, U
coin_l = 95
def pile(n=34, L=350, l=350, x=0, y=0, rot=0, ep=.75, graine=1, coul='#f0f1ed', eventail=0, coin=True):
    """Pile de feuilles : jamais bien alignées, un peu bombées, la dernière avec un coin retourné. eventail : les dernières feuilles tournent (degrés au total)."""
    m = non_tisse('nt-pile', coul, laisse=.12, relief=1.0, nuage=.10); rg = np.random.default_rng(graine)
    with Groupe('pile', x, y, rot) as g:
        for k in range(n):
            haut = k >= n - 5; q = max(0, k - (n - 6)) / 5 if eventail else 0; V, U = a_plat(L + rg.normal(0, .5), l + rg.normal(0, .5), 1.5 + k * ep + (6 * q if eventail else 0) * 0, graine * 100 + k, vague=.35 + .75 * k / n, coin=(19 if coin and k == n - 1 else 0), n=54 if haut else 30, dx=rg.normal(0, 1.1), dy=rg.normal(0, 1.1), da=rg.normal(0, .35) + eventail * q)
            feuille('f%d' % k, V, U, m, ep=.42, sub=1, graine=k + graine * 50, nb_mm=.8 if haut else .35, long=(.6, 2.4))
    return g
def serviette(L=330, prof=300, x=0, y=0, rot=0, plis=4, graine=3, ep=2.6, coul='#f0f1ed'):
    """Serviette de 70 x 120 pliée en accordéon puis posée : les plis arrondis se voient devant, les couches bâillent un peu."""
    m = non_tisse('nt-serviette', coul, laisse=.12, relief=1.0, nuage=.10); P = []; z = 1.4
    with Groupe('serviette', x, y, rot) as g:
        pas = 4.0; r = ep / 2 + .5
        for k in range(plis * 2):
            av = 1 if k % 2 == 0 else -1; d = prof / 2 - abs(math.sin(k * 2.3)) * 3.5
            for t in np.linspace(-d, d, int(prof / pas)): P.append((av * t, z, k))
            if k < plis * 2 - 1:
                r2 = (ep + .9 + .8 * abs(math.sin(k * 1.9))) / 2
                for a in np.linspace(0, math.pi, 9)[1:-1]: P.append((av * (d + r2 * 1.3 * math.sin(a)), z + r2 * (1 - math.cos(a)), k + a / math.pi))
                z += 2 * r2
        n = 80; V = np.zeros((len(P), n + 1, 3)); U = np.zeros((len(P), n + 1, 2)); s = 0
        for j, (yy, zz, k) in enumerate(P):
            if j: s += math.hypot(yy - P[j - 1][0], zz - P[j - 1][1])
            f = zz / z
            for i in range(n + 1):
                u = i / n - .5; xx = u * (L + 2.5 * math.sin(k * 1.3)); h = f * (4.5 * br(xx / 120, yy / 110, 2) + 1.6 * br(xx / 42, yy / 40, k * .35)) + .5 * br(xx / 15, yy / 16, k * .6); V[j, i] = (xx, -yy + 1.4 * f * br(xx / 45, k * .5, 9) * 2, zz + h * .9 + .4 + f * 1.5 * (abs(u) * 2) ** 8 * br(k * 1.1, u * 3, 4) * 2); U[j, i] = (xx / 60 + 9, s / 60)
        feuille('serviette', V, U, m, ep=ep * .55, sub=1, graine=graine, nb_mm=.8, long=(.7, 2.6))
    return g

# ---------- boîte distributrice ----------
def boite_carton(L=430, H=210, P=330, x=0, y=0, rot=0, fente=(170, 52), etiq='seaux-et-boite.png', etat=None, ech=1.0, graine=1):
    """Carton ondulé fermé : quatre côtés un peu bombés, rabats du dessus qui se joignent, bande adhésive, fente ovale prédécoupée, lingette qui sort."""
    k = carton('carton-%d' % graine); e = 3.2
    with Groupe('boite', x, y, rot) as g:
        S.boite('noyau', L - 2 * e - 1, P - 2 * e - 1, H - 26, 2, S.matiere('noir-boite', '#2a211a', rug=1), (0, 0, (H - 26) / 2 + 2))
        n = 44
        def bombe(nom, larg, haut, pose):
            V = np.zeros((n + 1, n + 1, 3)); U = np.zeros((n + 1, n + 1, 2)); rr = 2.6
            for j in range(n + 1):
                for i in range(n + 1):
                    u, v = -larg / 2 + larg * i / n, haut * j / n; d = min(larg / 2 - abs(u), v, haut - v); b = 1.7 * math.cos(math.pi * u / larg) * math.sin(math.pi * v / haut) + .5 * br(u / 70, v / 60, graine * 4 + larg) - (rr - math.sqrt(max(0, rr * rr - max(0, rr - min(larg / 2 - abs(u), rr)) ** 2))); V[j, i] = pose(u, v, b); U[j, i] = (u / 60, v / 60)
            grille(nom, V, U, k)
        bombe('avant', L, H, lambda u, v, b: (u, -P / 2 - b, v)); bombe('arriere', L, H, lambda u, v, b: (-u, P / 2 + b, v)); bombe('droite', P, H, lambda u, v, b: (L / 2 + b, u, v)); bombe('gauche', P, H, lambda u, v, b: (-L / 2 - b, -u, v))
        # dessus : deux grands rabats, joint au milieu, fente ovale percée dans les deux
        a, bb = fente[0] / 2, fente[1] / 2; ov = [(a * math.copysign(abs(math.cos(t)) ** .55, math.cos(t)), bb * math.copysign(abs(math.sin(t)) ** .9, math.sin(t))) for t in np.linspace(0, 2 * math.pi, 73)[:-1]]
        for s in (-1, 1):
            j = .7; demi = [p for p in ov if p[1] * s > j]; demi.sort(key=lambda p: p[0]); ct = [(-L / 2 + 1, s * j), (-a, s * j)] + [(p[0], p[1]) for p in demi] + [(a, s * j), (L / 2 - 1, s * j), (L / 2 - 1, s * (P / 2 + .2)), (-L / 2 + 1, s * (P / 2 + .2))]; o = S.extrusion('rabat', ct, e, k, .7, H - .6); o.rotation_euler.x = math.radians(s * .5)
        S.boite('rabat-dessous-g', L * .30, P - 8, e, .6, k, (-L * .345, 0, H - 2.4)); S.boite('rabat-dessous-d', L * .30, P - 8, e, .6, k, (L * .345, 0, H - 2.4))
        ruban = S.matiere('ruban', '#c9a878', rug=.22, vari=.06); ruban.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value = .55
        for s in (-1, 1):   # bande adhésive, repliée sur le petit côté
            Q = [(s * (a + 16), H + e - .35)] + [(s * v, H + e - .35 + .12 * br(v / 9, s, 1)) for v in np.linspace(a + 18, L / 2 + .5, 24)] + [(s * (L / 2 + 2.6), H + e - 1.4), (s * (L / 2 + 2.9), H - 3)] + [(s * (L / 2 + 2.9 + .8), H - v) for v in np.linspace(8, 58, 14)]; V = np.array([[(q[0], w, q[1]) for w in np.linspace(-25, 25, 12)] for q in Q]); U = np.zeros(V.shape[:2] + (2,)); grille('ruban', V, U, ruban)
        if etiq:   # étiquette posée sur l'avant, un rien de travers
            l, h = min(L * .62, 250), min(L * .62, 250) * 104 / 168; V = np.zeros((25, 41, 3)); U = np.zeros((25, 41, 2)); t = math.radians(.6)
            for j in range(25):
                for i in range(41): u, v = (i / 40 - .5) * l, (j / 24 - .5) * h; X, Z = u * math.cos(t) - v * math.sin(t), u * math.sin(t) + v * math.cos(t) + H * .5; V[j, i] = (X, -P / 2 - (1.7 * math.cos(math.pi * X / L) * math.sin(math.pi * Z / H) + .5 * br(X / 70, Z / 60, graine * 4 + L)) - .45, Z); U[j, i] = (i / 40, j / 24)
            grille('etiquette', V, U, S.etiquette_mat(etiq, .4))
        if etat: D = np.load(os.path.join(S.TEX, 'seaux-lingettes.npz')); V = D['v_' + etat].astype(float) * ech; V[..., 0] *= 1.12; V[..., 2] += H - 6; feuille('sort', V, D['u_' + etat].astype(float) * ech, non_tisse('nt-boite', '#f1f2ee'), sub=2)
    return g

# ---------- distributeurs muraux (PVC blanc translucide) ----------
def pvc(nom='pvc', coul='#eef0ed', voir=.40, rug=.32):
    """PVC blanc translucide : une part laisse voir le rouleau, une part laiteuse diffuse la lumière, le tout sous un vernis satiné."""
    m = S.matiere(nom, coul, rug=rug, vari=0, sss=0); n = m.node_tree; N = lambda x: n.nodes.new('ShaderNode' + x); L = n.links.new; b = n.nodes['Principled BSDF']; tl = N('BsdfTranslucent'); tl.inputs[0].default_value = S.hexa(coul); a = N('MixShader'); a.inputs[0].default_value = .2; L(b.outputs[0], a.inputs[1]); L(tl.outputs[0], a.inputs[2]); tr = N('BsdfTransparent'); tr.inputs[0].default_value = (.95, .97, .96, 1)
    lw = N('LayerWeight'); lw.inputs[0].default_value = .35; k = N('MapRange'); k.inputs[3].default_value = voir; k.inputs[4].default_value = .08; L(lw.outputs['Facing'], k.inputs[0]); c = N('MixShader'); L(k.outputs[0], c.inputs[0]); L(a.outputs[0], c.inputs[1]); L(tr.outputs[0], c.inputs[2]); g = N('BsdfGlossy'); g.inputs[1].default_value = .14; f = N('Fresnel'); f.inputs[0].default_value = 1.42; d = N('MixShader'); L(f.outputs[0], d.inputs[0]); L(c.outputs[0], d.inputs[1]); L(g.outputs[0], d.inputs[2]); L(d.outputs[0], n.nodes['Material Output'].inputs[0]); return m
def coque(nom, l, p, h, r, mat, pos, fleche=0, ep=2.2, superpuissance=4.5, pied=False):
    """Capot creux ouvert derrière (vers +Y) : section en rectangle très arrondi, avant bombé, haut et bas arrondis."""
    nv, nu = 60, 96; V = np.zeros((nv + 1, nu + 1, 3)); U = np.zeros((nv + 1, nu + 1, 2))
    for j in range(nv + 1):
        v = j / nv; z = h * v; d = h - z if pied else min(z, h - z); k = 1 - (1 - min(1, d / r)) ** 2.4 * .16 * min(1, r / 20)
        for i in range(nu + 1):
            t = math.pi * i / nu; c, s = math.cos(t), math.sin(t); q = 2 / superpuissance; X = -l / 2 * math.copysign(abs(c) ** q, c); Y = -p * abs(s) ** q * (1 + fleche * math.sin(math.pi * v)); V[j, i] = (X * (1 - (1 - k) * .5) + pos[0], Y * k + pos[1], z + pos[2]); U[j, i] = (i / 60, j / 60)
    o = grille(nom, V, U, mat); m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = S.mm(ep); m.offset = 0
    for bout in (0, nv):   # fond et dessus
        B = V[bout]; m2 = 8; W = np.zeros((m2 + 1, nu + 1, 3)); c = np.array([pos[0], pos[1] - p * .45, B[0, 2] + (0 if bout == 0 else .0)])
        for q in range(m2 + 1): f = q / m2; W[q] = B * (1 - f) + np.array([B[:, 0] * 0 + pos[0], np.minimum(B[:, 1], pos[1]) * 0 + pos[1], B[:, 2]]).T * f; W[q, :, 2] += (1 if bout else -1) * 4 * math.sin(f * math.pi / 2)
        o = grille(nom + '-bout', W, np.zeros(W.shape[:2] + (2,)), mat); m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = S.mm(ep); m.offset = 0
    return o
def serrure(x, y, z, r=7): g = S.tour('serrure', S.arrondir([(0, 0), (r, 0), (r, 1.6), (r - 1.5, 2.4), (0, 2.4)], .6, 4), S.matiere('metal', '#b9bdbb', rug=.3, metal=1), 48); g.rotation_euler.x = math.pi / 2; g.location = [S.mm(v) for v in (x, y, z)]; f = S.boite('trou', 1.4, .8, 6, .3, S.matiere('fente', '#1a1a1a', rug=.8), (x, y - 2.5, z)); return g
def pan(nom, larg, haut, x, y, z, mat, graine=1, avance=16, dent=True, cotes='bgd'):
    """Bout de feuille qui pend sous un distributeur."""
    n, k = 40, 30; V = np.zeros((n + 1, k + 1, 3)); U = np.zeros((n + 1, k + 1, 2))
    for j in range(n + 1):
        v = j / n; s = haut * (1 - v)
        for i in range(k + 1): u = i / k - .5; V[j, i] = (x + u * larg + 2 * br(v * 2, u, graine), y - avance * math.sin(s / haut * 1.7) + 5 * (s / haut) * math.sin(u * 5 + graine) + 2.4 * br(u * 5, v * 3, graine) * s / haut, z - s * .985 - (1.1 * abs(((i * 7) % 5) - 2) / 2 if dent and j == 0 else 0)); U[j, i] = (u * larg / 60, s / 60)
    return feuille(nom, V, U, mat, sub=2, graine=graine, cotes=cotes, nb_mm=.7, long=(.4, 1.6))
def distributeurs():
    """Trois modèles du catalogue accrochés au mur (y = 0) : rouleau 250 x 230 x 365, gros rouleau Ø 330 x 400, formats 275 x 140 x 374."""
    blanc = S.matiere('abs', '#e3e5e1', rug=.35, sss=.1, echelle_sss=3, grain=.15); gris = S.matiere('abs-gris', '#8d9391', rug=.4, grain=.2); c = pvc(); p1 = non_tisse('nt-dist', '#eceeea', laisse=.1, relief=.35, nuage=.04); bleu = non_tisse('papier-bleu', '#7fa9c9', laisse=.12, relief=.35, nuage=.06)
    for q, e, f in ((p1, '#f4f5f1', .55), (bleu, '#8fb8d8', .5)):      # la lumière du jour qui remplit le capot : sans elle, l'intérieur calculé est noir et le PVC paraît gris
        b = q.node_tree.nodes['Principled BSDF']; b.inputs['Emission Color'].default_value = S.hexa(e); b.inputs['Emission Strength'].default_value = f
    def dehors(q, e, f): q = q.copy(); b = q.node_tree.nodes['Principled BSDF']; b.inputs['Emission Color'].default_value = S.hexa(e); b.inputs['Emission Strength'].default_value = f; return q      # le papier qui dépasse garde ses ombres
    p2 = dehors(p1, '#f4f5f1', .10); bleu2 = dehors(bleu, '#8fb8d8', .14)
    fond = S.matiere('fond-clair', '#e3e5e1', rug=.6, vari=0); b = fond.node_tree.nodes['Principled BSDF']; b.inputs['Emission Color'].default_value = S.hexa('#e8ebe8'); b.inputs['Emission Strength'].default_value = .30
    with Groupe('d1', -430, 0) as g1:
        z = 0; S.boite('dos', 240, 12, 352, 6, fond, (0, -7, 182)); coque('capot', 250, 214, 330, 46, c, (0, -14, 32), .0, pied=True, superpuissance=6); coque('bas', 250, 214, 30, 7, blanc, (0, -14, 0), superpuissance=6); S.boite('levre', 204, 3, 5, 1.2, gris, (0, -223, -3)); serrure(0, -228, 300)
        r = rouleau(180, 212, bout=False, trou=60, graine=4, mat=p1, relache=.5); r.racine.rotation_euler = (0, math.pi / 2, 0); r.racine.location = (S.mm(-106), S.mm(-112), S.mm(182)); S.tube('axe', [(-120, -118, 182), (0, -118, 182), (120, -118, 182)], 9, gris); pan('pan1', 208, 86, 0, -196, 4, p2, 2)
    with Groupe('d2', 0, 0) as g2:
        S.boite('dos', 200, 14, 372, 6, fond, (0, -8, 200)); q = [(150, 2), (160, 2), (165, 8), (165, 362), (158, 386), (120, 399), (0, 402)]; o = S.tour('capot-rond', S.arrondir(q, [0, 3, 6, 30, 26, 40, 0], 10), c, 192); o.location.y = S.mm(-180); m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = S.mm(2.4); m.offset = -1
        o = S.tour('socle', S.arrondir([(0, 14), (16, 14), (26, -10), (34, -10), (60, 4), (150, 6), (166.5, 4), (167, 40), (163, 41), (163, 14), (0, 16)], [0, 3, 3, 4, 8, 3, 4, 1.5, 1.5, 2, 0], 6), blanc, 192); o.location.y = S.mm(-180); serrure(0, -347, 24)
        rouleau(306, 262, 0, -180, 20, bout=False, trou=70, graine=6, mat=p1, relache=.6).racine.location.z = S.mm(48); t = meche('2', 0, -180, -4, 0, .8); t.racine.rotation_euler = (math.pi, 0, .4)
        for o in t.racine.children_recursive:
            for s in o.material_slots: s.material = dehors(s.material, '#f4f5f1', .24)
    with Groupe('d3', 425, 0) as g3:
        S.boite('dos', 264, 10, 362, 6, fond, (0, -6, 187)); coque('capot', 275, 126, 340, 34, c, (0, -12, 32), .0, superpuissance=6, pied=True); coque('bas', 275, 126, 30, 7, blanc, (0, -12, 0), superpuissance=6); serrure(0, -138, 318); rg = np.random.default_rng(8)
        for k in range(74): z = 40 + k * 3.2; S.boite('format', 214 + rg.normal(0, .8), 106 + rg.normal(0, .8), 2.9, 1.2, bleu, (rg.normal(0, .8), -76 + rg.normal(0, .8), z + .8 * br(k * .3, 1, 1)), 2)
        pan('pan3', 210, 62, 0, -84, 4, bleu2, 5, avance=8, dent=False)
    return [g1, g2, g3]
def photo_mur(**k):
    """Comme photo2, mais la surface qui prend l'ombre est un mur derrière l'objet."""
    vrai = S.sol
    def mur(ombre=True, z=0, taille=6000): o = vrai(ombre, 0, taille); o.rotation_euler.x = math.pi / 2; o.location = (0, S.mm(1), 0); return o
    S.sol = mur; photo2(**k); S.sol = vrai

def lumiere(taille, contour=.3, cle=1.0, fond=.8, noir=None):
    """Lumière du studio, resserrée : des feuilles blanches ont besoin d'ombre pour se lire."""
    S.lumieres(taille); L = bpy.data.objects; L['cle'].data.energy *= cle; L['contour'].data.energy *= contour; L['bande'].data.energy *= .15; L['fond'].data.energy *= fond
    if noir: o = S.boite('drapeau', 6, 1600, 1400, 1, S.matiere('noir', '#050505', rug=1, vari=0), noir); o.rotation_euler.z = math.radians(-18); o.visible_camera = False; o.visible_shadow = False
if __name__ == '__main__':
    q = S.arg('modele', 'recharges'); S.debut(monde=S.arg('monde', .24)); K = S.arg('cle', 1.65)
    if q == 'recharges':     # les trois formats du catalogue (20 x 30, 28 x 30, 28 x 38) ; un bleu clair, comme la lingette et le rouleau de p79
        rouleau(232, 280, 20, 75, 25, graine=1); rouleau(192, 280, -205, 0, 5, graine=2, trou=42, coul='#a9cbe8'); rouleau(164, 200, 200, -75, 12, graine=3, trou=40); lumiere(430, cle=K * 1.05, fond=1.3, noir=(760, -200, 330)); photo2(ombre=.8, cible=(-8, 0, 126), distance=1850, azimut=-22, hauteur=16, focale=85, f=20)
    elif q == 'boites':
        boite_carton(430, 210, 330, -70, 60, -12, etat='2', ech=1.0, graine=1); boite_carton(190, 270, 170, 285, -95, 9, fente=(96, 40), etat='1', ech=1.05, graine=2, etiq=None); lumiere(520, cle=K, fond=1.3, noir=(900, -200, 400)); photo2(ombre=.8, cible=(24, 0, 145), distance=2250, azimut=-22, hauteur=16, focale=85, f=20)
    elif q == 'distributeurs':
        distributeurs(); lumiere(700, cle=1.35, contour=.3); S._boite('face', (-700, -2700, 900), (0, 0, 180), 2400, 1700, 34); photo_mur(ombre=.5, cible=(0, -90, 165), distance=3150, azimut=-18, hauteur=8, focale=85, f=22)
    elif q == 'netotex':     # trois sujets alignés face à l'appareil, un par tiers d'image
        d = lambda v: (v * math.cos(math.radians(22)), -v * math.sin(math.radians(22))); x, y = d(-425); pile(62, x=x, y=y, rot=-112, graine=1); x, y = d(4); serviette(x=x, y=y, rot=-12); g = serviette(x=x + 3, y=y - 2, rot=-14.5, graine=7); g.racine.location.z = S.mm(33); x, y = d(425); rouleau(230, 260, x, y, -14, graine=5)
        lumiere(620, cle=K * 1.12, fond=1.3, noir=(1150, -400, 400)); photo2(ombre=.8, cible=(0, 0, 60), distance=3200, azimut=-22, hauteur=38, focale=85, f=22)
