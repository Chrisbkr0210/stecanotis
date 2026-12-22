"""Famille FEUILLES : non-tissés et microfibres. --modele lavette-verte | haccpro-50 | microfibres | nt-micro | aiguilletees | polynet-blanc | polynet-bleu | bluetextra | stecartex | surfastnet
Chaque objet : fonction(x, y, rot) -> liste d'objets Blender. --bord x0,x1,y0,y1 : ne calcule qu'un détail, à la densité finale. --sec 1 : construit sans calculer.
Une feuille = une grille de points pliée par le calcul (vrais plis arrondis), posée sur ce qui est déjà sur la table (classe Table), avec épaisseur, trous, bord effiloché."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import studio as S, math, bpy, numpy as np
PI = math.pi; TUILE = 120.

# ---------- outils ----------
def bruit(x, y, longueur, graine, n=14):
    """Bruit doux entre -1 et 1 environ, de longueur d'onde donnée (mm)."""
    r = np.random.default_rng(graine); z = np.zeros_like(x, dtype=float)
    for _ in range(n): a = r.random() * 2 * PI; f = 2 * PI / (longueur * r.uniform(.65, 1.8)); z += np.sin((x * math.cos(a) + y * math.sin(a)) * f + r.random() * 2 * PI)
    return z / math.sqrt(n) / 1.1
def doux(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
class Table:
    """Carte des hauteurs : chaque feuille posée épouse ce qu'il y a dessous. x, y, rot : place de tout le groupe dans la scène."""
    def __init__(s, x=0, y=0, rot=0, demi=460, pas=2.): s.x, s.y, s.rot, s.demi, s.pas = x, y, math.radians(rot), demi, pas; s.n = int(2 * demi / pas) + 1; s.H = np.zeros((s.n, s.n)); s.objets = []
    def _ij(s, x, y): return np.clip((np.asarray(x) + s.demi) / s.pas, 0, s.n - 1.001), np.clip((np.asarray(y) + s.demi) / s.pas, 0, s.n - 1.001)
    def enveloppe(s, sig):
        k = max(1, int(round(sig * 1.3 / s.pas))); M = s.H.copy()
        for ax in (0, 1):
            B = M.copy()
            for d in range(1, k + 1): B = np.maximum(B, np.maximum(np.roll(M, d, ax), np.roll(M, -d, ax)))
            M = B
        g = np.exp(-.5 * (np.arange(-3 * k, 3 * k + 1) / (.8 * k)) ** 2); g /= g.sum()
        for ax in (0, 1): M = np.apply_along_axis(lambda l: np.convolve(np.pad(l, 3 * k, mode='edge'), g, 'valid'), ax, M)
        return np.maximum(M, s.H)
    def lire(s, E, x, y): i, j = s._ij(x, y); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; return E[a, b] * (1 - u) * (1 - v) + E[a + 1, b] * u * (1 - v) + E[a, b + 1] * (1 - u) * v + E[a + 1, b + 1] * u * v
    def noter(s, P, e):
        i, j = s._ij(P[..., 0].ravel(), P[..., 1].ravel()); z = P[..., 2].ravel() + e
        for di in (0, 1):
            for dj in (0, 1): np.maximum.at(s.H, (i.astype(int) + di, j.astype(int) + dj), z)
    def monde(s, P): c, q = math.cos(s.rot), math.sin(s.rot); R = np.empty_like(P); R[..., 0] = s.x + P[..., 0] * c - P[..., 1] * q; R[..., 1] = s.y + P[..., 0] * q + P[..., 1] * c; R[..., 2] = P[..., 2]; return R
def grille(nom, P, UV, mat, ep=0):
    """P (n, m, 3) en mm, UV (n, m, 2) en mm -> maillage lisse, avec épaisseur."""
    n, m = P.shape[:2]; me = bpy.data.meshes.new(nom); me.vertices.add(n * m); me.vertices.foreach_set('co', (P / 1000).astype(np.float32).ravel()); a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)[None]).ravel(); F = np.stack([a, a + m, a + m + 1, a + 1], 1); q = len(F)
    me.loops.add(q * 4); me.polygons.add(q); me.loops.foreach_set('vertex_index', F.ravel().astype(np.int32)); me.polygons.foreach_set('loop_start', np.arange(0, q * 4, 4, dtype=np.int32)); me.update(calc_edges=True); me.validate()
    l = me.uv_layers.new(name='uv'); l.data.foreach_set('uv', (UV.reshape(-1, 2)[F.ravel()] / TUILE).astype(np.float32).ravel()); me.shade_smooth(); me.materials.append(mat); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o)
    if ep: d = o.modifiers.new('ep', 'SOLIDIFY'); d.thickness = S.mm(ep); d.offset = 0; d.use_even_offset = False
    return o
def brins(nom, P, ray, mat):
    """P (N, K, 3) mm : N brins de K points ; ray (N, K) ou (N, 1) mm. Vraies fibres (courbes de Cycles)."""
    N, K = P.shape[:2]; c = bpy.data.hair_curves.new(nom); c.add_curves([K] * N); c.attributes['position'].data.foreach_set('vector', (P / 1000).astype(np.float32).ravel()); a = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.broadcast_to(ray / 1000, (N, K)).astype(np.float32).ravel())
    c.materials.append(mat); o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); return o
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def franges(nom, P, mat, graine, par_mm=1.1, long=(.5, 2.4), ray=(.035, .08), cotes='abcd', epz=0):
    """Bord de coupe vivant : fibres et petites mèches qui dépassent. P en repère monde."""
    r = np.random.default_rng(graine); Q = []
    L = {'a': (P[0], P[0] - P[2]), 'b': (P[-1], P[-1] - P[-3]), 'c': (P[:, 0], P[:, 0] - P[:, 2]), 'd': (P[:, -1], P[:, -1] - P[:, -3])}
    for k in cotes:
        p, d = L[k]; d = unit(d); t = unit(np.gradient(p, axis=0)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = int(s[-1] * par_mm); q = r.random(n) * s[-1]; meche = r.random(n) < .25; q[meche] = np.round(q[meche] / 7) * 7 + r.normal(0, .35, meche.sum()); f = lambda A: np.stack([np.interp(q, s, A[:, i]) for i in range(3)], 1)
        b, D, T = f(p) + np.array([0, 0, 1.]) * r.uniform(-.5, .5, (n, 1)) * epz, unit(f(d)), unit(f(t)); D = unit(D + T * r.normal(0, .75, (n, 1)) + np.array([0, 0, 1.]) * r.normal(.05, .3, (n, 1))); lg = r.uniform(*long, (n, 1)) * r.uniform(.4, 1, (n, 1)); cb = T * r.normal(0, .6, (n, 1)) + np.array([0, 0, 1.]) * r.normal(0, .25, (n, 1))
        Q.append(np.stack([b - D * .8 + D * (lg + .8) * u + cb * lg * u * u for u in (0, .3, .6, .85, 1)], 1))
    Q = np.concatenate(Q); Q[..., 2] = np.maximum(Q[..., 2], .08); return brins(nom, Q, r.uniform(*ray, (len(Q), 1)) * np.array([[1, 1, .9, .7, .4]]), mat)
def duvet(nom, P, mat, graine, par_cm2=20, long=(3, 9), ray=(.02, .045), haut=.5, ep=.3):
    """Fibres couchées en surface, qui se relèvent un peu."""
    r = np.random.default_rng(graine); n0, m0 = P.shape[:2]; aire = np.linalg.norm(np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1]), axis=-1).sum() / 100; n = int(aire * par_cm2); i, j = r.random(n) * (n0 - 1.01), r.random(n) * (m0 - 1.01); a, b = i.astype(int), j.astype(int); u, v = (i - a)[:, None], (j - b)[:, None]
    B = P[a, b] * (1 - u) * (1 - v) + P[a + 1, b] * u * (1 - v) + P[a, b + 1] * (1 - u) * v + P[a + 1, b + 1] * u * v; X, Y = P[a + 1, b] - P[a, b], P[a, b + 1] - P[a, b]; Nn = unit(np.cross(X, Y)); X = unit(X); Y = unit(np.cross(Nn, X)); g = r.random((n, 1)) * 2 * PI; D = X * np.cos(g) + Y * np.sin(g); C = Y * np.cos(g) - X * np.sin(g); L = r.uniform(*long, (n, 1)); cb = r.normal(0, .35, (n, 1)); hh = haut * r.random((n, 1)) ** 2
    Q = np.stack([B + D * L * (t - .5) + C * L * cb * (t - .5) ** 2 * 2 + Nn * (ep / 2 - .06 + hh * math.sin(PI * min(1, t * 1.15))) for t in (0, .2, .4, .6, .8, 1)], 1); return brins(nom, Q, r.uniform(*ray, (n, 1)), mat)

# ---------- matières ----------
def _c(h): return np.array((S.hexa(h) if isinstance(h, str) else h)[:3])
def matiere_feuille(nom, coul, carte='ajour-h', trous=None, laisse=.3, relief=.6, dist=.3, contraste=.3, nuage=.07, soie=.25, raies=None, points=None, tourne=0, ech=1., rug=.92):
    """Non-tissé : la carte donne le relief et la densité de fibres (plus clair = plus dense), un bruit large casse la répétition, la lumière traverse (laisse).
    raies = (couleur, pas mm, part) ; points = (carte masque, couleur) imprimés."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = m.node_tree; N = n.nodes; K = n.links.new; b = N['Principled BSDF']; out = N['Material Output']
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value[2] = math.radians(tourne); mp.inputs['Scale'].default_value = (ech, ech, 1); g = np.random.default_rng(abs(hash(nom)) % 9999 if False else sum(map(ord, nom))); mp.inputs['Location'].default_value = (*g.random(2), 0); K(tc.outputs['UV'], mp.inputs[0])
    def img(c): t = N.new('ShaderNodeTexImage'); t.image = S.image('feuilles-' + c + '.png'); t.image.colorspace_settings.name = 'Non-Color'; K(mp.outputs[0], t.inputs[0]); return t.outputs[0]
    def mix(f, a, c, mode='MIX'):
        x = N.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = mode
        for s, v in ((x.inputs[0], f), (x.inputs[6], a), (x.inputs[7], c)):
            if isinstance(v, bpy.types.NodeSocket): K(v, s)
            else: s.default_value = v
        return x.outputs[2]
    def plage(e, a, c, d, f): q = N.new('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHSTEP'; K(e, q.inputs[0]); [setattr(q.inputs[i + 1], 'default_value', v) for i, v in enumerate((a, c, d, f))]; return q.outputs[0]
    h = img(carte); cl = _c(coul); base = tuple(cl) + (1,); teinte = base
    if raies:
        cr, pas, part = raies; sx = N.new('ShaderNodeSeparateXYZ'); K(mp.outputs[0], sx.inputs[0]); t = N.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 9; K(mp.outputs[0], t.inputs['Vector']); f = N.new('ShaderNodeMath'); f.operation = 'MULTIPLY_ADD'; K(sx.outputs[1], f.inputs[0]); f.inputs[1].default_value = 2 * PI * TUILE / pas; w = N.new('ShaderNodeMath'); w.operation = 'MULTIPLY'; K(t.outputs[0], w.inputs[0]); w.inputs[1].default_value = 3.2; K(w.outputs[0], f.inputs[2]); q = N.new('ShaderNodeMath'); q.operation = 'SINE'; K(f.outputs[0], q.inputs[0]); s0 = math.cos(PI * part); teinte = mix(plage(q.outputs[0], s0 - .35, s0 + .35, 0, 1), base, tuple(_c(cr)) + (1,))
    if points: teinte = mix(img(points[0]), base, tuple(_c(points[1])) + (1,))
    fonce = mix(1., teinte, tuple(np.clip((cl / cl.max()) ** min(.55, contraste * 2), 0, 1) * (1 - contraste)) + (1,), 'MULTIPLY'); coule = mix(plage(h, .05, .8, 0, 1), fonce, teinte)
    t = N.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 38; t.inputs['Detail'].default_value = 4; K(tc.outputs['Object'], t.inputs['Vector']); v = N.new('ShaderNodeCombineColor'); p = plage(t.outputs[0], .3, .7, 1 - nuage, 1.0); [K(p, v.inputs[i]) for i in range(3)]; coule = mix(1., coule, v.outputs[0], 'MULTIPLY')
    K(coule, b.inputs['Base Color']); b.inputs['Roughness'].default_value = rug; b.inputs['Specular IOR Level'].default_value = .22; b.inputs['Sheen Weight'].default_value = soie; b.inputs['Sheen Roughness'].default_value = .45
    u = N.new('ShaderNodeBump'); u.inputs['Strength'].default_value = relief; u.inputs['Distance'].default_value = S.mm(dist); K(h, u.inputs['Height']); K(u.outputs[0], b.inputs['Normal'])
    tr = N.new('ShaderNodeBsdfTranslucent'); K(coule, tr.inputs[0]); K(u.outputs[0], tr.inputs['Normal']); x = N.new('ShaderNodeMixShader'); x.inputs[0].default_value = laisse; K(b.outputs[0], x.inputs[1]); K(tr.outputs[0], x.inputs[2]); fin = x
    if trous: y = N.new('ShaderNodeMixShader'); K(img(trous), y.inputs[0]); K(N.new('ShaderNodeBsdfTransparent').outputs[0], y.inputs[1]); K(x.outputs[0], y.inputs[2]); fin = y
    K(fin.outputs[0], out.inputs[0]); return m
def matiere_brin(nom, coul, rug=.75, laisse=.3, ecart=.16, soie=.3):
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = m.node_tree; N = n.nodes; K = n.links.new; b = N['Principled BSDF']; hi = N.new('ShaderNodeHairInfo'); q = N.new('ShaderNodeMapRange'); q.inputs[3].default_value = 1 - ecart; q.inputs[4].default_value = 1 + ecart * .35; K(hi.outputs['Random'], q.inputs[0]); v = N.new('ShaderNodeVectorMath'); v.operation = 'SCALE'; v.inputs[0].default_value = tuple(_c(coul)); K(q.outputs[0], v.inputs['Scale']); K(v.outputs[0], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rug; b.inputs['Specular IOR Level'].default_value = .3; b.inputs['Sheen Weight'].default_value = soie; tr = N.new('ShaderNodeBsdfTranslucent'); K(v.outputs[0], tr.inputs[0]); x = N.new('ShaderNodeMixShader'); x.inputs[0].default_value = laisse; K(b.outputs[0], x.inputs[1]); K(tr.outputs[0], x.inputs[2]); K(x.outputs[0], N['Material Output'].inputs[0]); return m

# ---------- pliage et pose ----------
def plier(U, V, t, pli):
    """U, V : distances (mm) aux lignes de pli de la feuille dépliée. Rend x, y (depuis les plis) et z (0 = dessous). t : espace entre deux couches."""
    if pli == 0: return U, V, np.zeros_like(U)
    a = np.zeros_like(U); x = U; Rm = t / 2
    if pli == 4: r = t / 2; q = r * PI / 2; f = np.clip(U / r, -PI / 2, PI / 2); x = np.where(np.abs(U) < q, -r * np.cos(f), np.abs(U) - q); a = r * np.sin(f); Rm = t
    q = Rm * PI / 2; f = np.clip(V / Rm, -PI / 2, PI / 2); ro = Rm + a; y = np.where(np.abs(V) < q, -ro * np.cos(f), np.abs(V) - q); z = ro * np.sin(f); return x, y, z + Rm + (t / 2 if pli == 4 else 0)
def coin_releve(P, W, D, recul, R, angle, poids):
    """Le coin libre (W, D) du dessus se relève et s'enroule autour d'un axe en diagonale."""
    d = unit(np.array([1.22, .8, 0.])); s = P[..., 0] * d[0] + P[..., 1] * d[1] - (W * d[0] + D * d[1] - recul); th = np.clip(s / R, 0, angle); reste = np.maximum(s - R * angle, 0); av = R * np.sin(th) + reste * math.cos(angle); h = R * (1 - np.cos(th)) + reste * math.sin(angle); k = (s > 0) * poids; P = P.copy(); P[..., 0] += d[0] * (av - s) * k; P[..., 1] += d[1] * (av - s) * k; P[..., 2] += h * k; return P
def poser(T, nom, W, D, mat, x=0, y=0, rot=0, graine=0, pli=4, t=.55, ep=.4, souple=12, onde=.6, pas=3., fr=None, gonfle=.5, creux=0, coin=None, pivot=None, decal=1.2, fin=False, vif=.45):
    """Pose une feuille (pliée en 4, en 2 ou à plat) de W x D mm (une fois pliée) sur la table. Rend la grille de points (monde) et les distances U, V."""
    r = np.random.default_rng(graine + 1000); k = 2 if pli == 4 else 1; e = r.normal(0, decal, 4)
    def axe(L, double, d0, d1):
        if not double: return np.linspace(0, L, int(L / pas) + 1)
        c = L + 4 * t; bord = np.linspace(-3.2 * t, 3.2 * t, 15); g = np.linspace(3.2 * t, c + d1, int(L / pas) + 1)[1:]; h = np.linspace(3.2 * t, c + d0, int(L / pas) + 1)[1:]; return np.r_[-h[::-1], bord, g]
    U, V = np.meshgrid(axe(W, pli == 4, e[0], e[1]), axe(D, pli in (2, 4), e[2], e[3]), indexing='ij'); X, Y, Z = plier(U, V, t, pli)
    if pli: Z = Z * (1 + gonfle * np.exp(-(np.maximum(Y, 0) / 9) ** 1.2) + (gonfle * .8 * np.exp(-(np.maximum(X, 0) / 9) ** 1.2) if pli == 4 else 0)) + .25 * bruit(X, Y, 60, graine + 5) * (Z > t * .6) * t
    bx, by = X.copy(), Y.copy(); X = X + vif * bruit(U * .2, V, 45, graine + 2) * (doux(X / W) if pli else 1); Y = Y + vif * bruit(U, V * .2, 45, graine + 3) * (doux(Y / D) if pli else 1); P = np.stack([X, Y, Z], -1)
    if coin: P = coin_releve(P, W, D, *coin, ((U > 0) & (V > 0)).astype(float) if pli == 4 else (V > 0).astype(float) if pli == 2 else np.ones_like(U))
    px, py = pivot or (W / 2, D / 2); a = math.radians(rot); c, q = math.cos(a), math.sin(a); X, Y = P[..., 0] - px, P[..., 1] - py; P[..., 0], P[..., 1] = X * c - Y * q + x, X * q + Y * c + y; bx, by = (bx - px) * c - (by - py) * q + x, (bx - px) * q + (by - py) * c + y
    E = T.enveloppe(souple); z0 = T.lire(E, bx, by); o = onde * bruit(bx, by, 110, graine + 7) + .22 * onde * bruit(bx, by, 26, graine + 8); P[..., 2] += z0 + o - o.min() * (.35 if pli else 1) + ep / 2 + .05
    if pli == 0 and creux is not None and not np.isscalar(creux): P[..., 2] += creux(U, V, W, D)
    P[..., 2] = np.maximum(P[..., 2], ep / 2 + .02); T.noter(P if not coin else np.where(P[..., 2:] > 14, 0, P), ep / 2); M = T.monde(P); 
    if fin: return M, U, V
    ob = grille(nom, M, np.stack([U + W, V + D], -1), mat, ep); T.objets.append(ob)
    if fr: T.objets.append(franges(nom + '-fr', M, fr, graine, cotes='bd' if pli == 4 else 'cd' if pli == 2 else 'abcd'))
    return M, U, V
def plis_en_quatre(graine, A=3.9, w=24):
    """Relief d'une feuille dépliée après un pliage en quatre : une croix de plis, dont un bras change de sens."""
    r = np.random.default_rng(graine + 50); fx, fy = r.normal(0, 2.2, 2); A = A * r.uniform(.8, 1.2); co = r.uniform(.5, 5.5, 4); bi = r.normal(0, .012, 2); sens = -1 if graine % 2 else 1; autre = graine % 3 == 0
    def f(U, V, W, D):
        x = U - W / 2 - fx + bi[0] * (V - D / 2); y = V - D / 2 - fy + bi[1] * (U - W / 2); ax, ay = np.sqrt(x * x + .5), np.sqrt(y * y + .5); vallee = lambda d: (d / w) * np.exp(1 - d / w); mont = lambda d: np.exp(-d / w); s = doux(sens * (x if autre else y) / 16 + .5); ax, ay = (ay, ax) if autre else (ax, ay)
        z = A * (.85 + .15 * bruit(U, V, 70, graine)) * vallee(ay) + A * (s * vallee(ax) + (1 - s) * mont(ax) * 1.05)
        for (a, b), c in zip(((0, 0), (0, 1), (1, 0), (1, 1)), co): z = z + c * np.maximum(0, 1 - np.hypot(U - a * W, V - b * D) / 95) ** 2
        return z
    return f

# ---------- les objets ----------
LAV = {'verte': '#8bc1bb', 'rose': '#dbabb4', 'jaune': '#e2cd80', 'bleue': '#9cb6d0', 'blanche': '#e4e3df'}
def lavette(coul='verte', x=0, y=0, rot=0, W=300, D=420):
    """Haccpro 80 : une feuille ajourée dépliée, plis de sortie de paquet. Lingette de 30 x 42 cm (rapport mesuré sur home1.png)."""
    T = Table(x, y, rot); g = 20 + 7 * list(LAV).index(coul); h = LAV[coul]; m = matiere_feuille('lav-' + coul, h, 'ajour-h', 'ajour-a', laisse=.28, relief=.75, dist=.45, contraste=.27); b = matiere_brin('lavb-' + coul, tuple(_c(h) * .9) + (1,))
    P, U, V = poser(T, 'lavette', W, D, m, graine=g, pli=0, ep=.5, onde=.9, pas=2, vif=.28, creux=plis_en_quatre(g)); T.objets.append(franges('lav-fr', P, b, g, par_mm=.55, long=(.4, 1.7), ray=(.03, .06))); T.objets.append(duvet('duvet', P, b, g, 12, ep=.5)); return T.objets
MICRO = {'verte': '#bcdcbf', 'blanche': '#e6e6e2', 'jaune': '#e6cd72', 'bleue': '#98b6da', 'rouge': '#b85262'}
def lecteur(P, U, V):
    n0, m0 = P.shape[:2]; Ua, Va = U[:, 0], V[0]
    def lire(A, u, v): i = np.interp(u, Ua, np.arange(n0)); j = np.interp(v, Va, np.arange(m0)); a, b = np.minimum(i.astype(int), n0 - 2), np.minimum(j.astype(int), m0 - 2); f, g = (i - a)[:, None], (j - b)[:, None]; return A[a, b] * (1 - f) * (1 - g) + A[a + 1, b] * f * (1 - g) + A[a, b + 1] * (1 - f) * g + A[a + 1, b + 1] * f * g
    return lire, unit(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))), Ua, Va
def surjet(T, nom, P, U, V, fil, graine, larg=4.1, pas=1.0, haut=1., ray=(.24, .32)):
    """Fil qui enveloppe le bord, plus la chaînette à l'intérieur. P : grille rendue par poser()."""
    lire, Nn, Ua, Va = lecteur(P, U, V); r = np.random.default_rng(graine); g = larg / 4.1
    # surjet : fil qui enveloppe le bord, un point tous les 1,5 mm, et la chaînette à l'intérieur
    Q = []; Z = []
    for (A, fixe, sens) in (('u', Ua[-1], -1), ('u', Ua[0], 1), ('v', Va[-1], -1), ('v', Va[0], 1)):
        s = np.arange((Va if A == 'u' else Ua)[0] + .5, (Va if A == 'u' else Ua)[-1] - .5, pas); s = s + r.normal(0, .06, len(s)); f = lambda dd, ds: (np.full(len(s), fixe + sens * dd), s + ds) if A == 'u' else (s + ds, np.full(len(s), fixe + sens * dd)); pt = []
        for dd, ds, hn, dep in ((4.1 * g, -.5, .75, 0), (2.4 * g, -.2, 1.15, 0), (.6 * g, .1, 1.05, 0), (.02, .3, 0, .85), (.6 * g, .5, -1.05, 0), (2.4 * g, .8, -1.1, 0), (4.1 * g, 1.1, -.7, 0)):
            a, b = f(dd, ds); a = np.clip(a, Ua[0], Ua[-1]); b = np.clip(b, Va[0], Va[-1]); p = lire(P, a, b); de = (lire(P, *[np.clip(q, W[0], W[-1]) for q, W in zip(f(0, ds), (Ua, Va))]) - lire(P, *[np.clip(q, W[0], W[-1]) for q, W in zip(f(2, ds), (Ua, Va))])); pt.append(p + unit(lire(Nn, a, b)) * hn * haut + unit(de) * dep * haut)
        Q.append(np.stack(pt, 1))
        for cote in (1, -1):
            a, b = f(4.2 * g, 0); a = np.clip(a, Ua[0], Ua[-1]); b = np.clip(b, Va[0], Va[-1]); p = lire(P, a, b) + unit(lire(Nn, a, b)) * .95 * haut * cote; k = np.arange(0, len(p) - 4, 3); Z.append(np.stack([p[k], p[k + 1] + [0, 0, .22 * haut], p[k + 2] + [0, 0, .22 * haut], p[k + 3], p[np.minimum(k + 4, len(p) - 1)] - [0, 0, .15]], 1))
    q = np.concatenate(Q); T.objets.append(brins('surjet-' + nom, q, r.uniform(*ray, (len(q), 1)), fil)); z = np.concatenate(Z); T.objets.append(brins('chainette-' + nom, z, np.full((len(z), 1), ray[1] * 1.08), fil))
def carre_microfibre(T, coul, x, y, rot, graine, C=200, t=2.7, dens=1.18):
    """Carré 40 x 40 plié en quatre : chaque bouclette est un vrai brin, surjet cousu au bord. Côté plis en (0, 0), bords ouverts en (C, C)."""
    h = MICRO[coul]; c = _c(h); fond = S.matiere('mf-' + coul, tuple(c * .72) + (1,), rug=.95, vari=0); bo = matiere_brin('mfb-' + coul, h, rug=.6, laisse=.22, ecart=.2, soie=.5); fil = matiere_brin('mff-' + coul, h, rug=.5, laisse=.12, ecart=.1)
    P, U, V = poser(T, 'mf', C, C, fond, x, y, rot, graine, 4, t=t, ep=.9, souple=11, onde=1.2, pas=2.2, gonfle=.32, decal=1.8); r = np.random.default_rng(graine); lire, Nn, Ua, Va = lecteur(P, U, V); Tv = unit(np.gradient(P, axis=1)); Tu = unit(np.cross(Tv, Nn))
    u, v = np.meshgrid(np.arange(Ua[0] + 3.6, Ua[-1] - 3.6, dens), np.arange(Va[0] + 3.6, Va[-1] - 3.6, dens * .86), indexing='ij'); u, v = u.ravel(), v.ravel(); u = u + r.normal(0, .13, len(u)); v = v + r.normal(0, .16, len(v)); d = lambda A, w: np.minimum(np.abs(w), np.where(w > 0, A[-1] - w, w - A[0])); bord = np.minimum(d(Ua, u), d(Va, v)) < 11; dessus = (u > 0) & (v > 0)
    Q, R = [], []
    for cote in (1, -1):
        k = (dessus | bord) if cote > 0 else bord; uu, vv = u[k], v[k]; B, Nm, X, Y = lire(P, uu, vv), unit(lire(Nn, uu, vv)) * cote, unit(lire(Tu, uu, vv)), unit(lire(Tv, uu, vv)); n = len(uu); a = 1.35 + .9 * bruit(uu, vv, 46, graine + 11) + .35 * bruit(uu, vv, 13, graine + 12); l1 = np.cos(a)[:, None], np.sin(a)[:, None]
        for s in range(4):   # quatre filaments par bouclette
            g = a + r.normal(0, .38, n); D = X * np.cos(g)[:, None] + Y * np.sin(g)[:, None]; H = (1.25 * (1 + .22 * bruit(uu, vv, 30, graine + 13)) * r.uniform(.72, 1.2, n))[:, None]; w = r.uniform(.75, 1.35, (n, 1)); j = X * r.normal(0, .2, (n, 1)) + Y * r.normal(0, .2, (n, 1)); O = B + Nm * .35 + j - D * w * .35
            Q.append(np.stack([O, O + Nm * H * .72 - D * w * .1, O + Nm * H + D * w * .38, O + Nm * H * .74 + D * w * .88, O + Nm * H * .12 + D * w * .74], 1)); R.append(r.uniform(.12, .19, (n, 1)))
    T.objets.append(brins('boucles-' + coul, np.concatenate(Q), np.concatenate(R), bo))
    surjet(T, coul, P, U, V, fil, graine); return P
def microfibres(x=0, y=0, rot=0):
    """Les cinq carrés de la photo du catalogue (p94), plus le blanc."""
    T = Table(x, y, rot); carre_microfibre(T, 'verte', -62, 118, 184, 1); carre_microfibre(T, 'blanche', 128, 132, 93, 2); carre_microfibre(T, 'jaune', -158, -18, 176, 3); carre_microfibre(T, 'bleue', 178, -22, -8, 4); carre_microfibre(T, 'rouge', 6, -104, 94, 5); return T.objets

def eventail(T, nom, W, D, mats, fr, angles, x, y, graine, par=1, pivot=None, glisse=1.5, **k):
    """Paquets pliés en éventail autour d'un point : le premier est dessous. mats, fr : une matière ou une par paquet."""
    r = np.random.default_rng(graine); P = None
    for i, a in enumerate(angles):
        for j in range(par): P, U, V = poser(T, nom, W, D, mats[i] if isinstance(mats, list) else mats, x + r.normal(0, glisse), y + r.normal(0, glisse), a + r.normal(0, .5), graine + 40 * i + j, pivot=pivot or (W * .5, D * .2), fr=(fr[i] if isinstance(fr, list) else fr), **k)
    return P
def pile(T, nom, W, D, mat, fr, nb, x, y, rot, graine, **k):
    """Pile régulière mais jamais au dixième."""
    r = np.random.default_rng(graine)
    for j in range(nb): P = poser(T, nom, W, D, mat, x + r.normal(0, 1.1), y + r.normal(0, 1.1), rot + r.normal(0, .55), graine + j, fr=fr if j % 3 == 0 or j == nb - 1 else None, pas=6 if j < nb - 1 else 3, souple=16, onde=.35, **k)[0]
    return P
def rouleau(T, mat, x=0, y=0, R=62, r0=21, H=230, tours=46, graine=0, rot=200):
    """Rouleau debout : la feuille est une vraie spirale, le bout pend un peu."""
    r = np.random.default_rng(graine); n = tours * 110; th = np.linspace(0, tours * 2 * PI, n); ra = r0 + (R - r0) * th / th[-1]; fin = np.clip((th - th[-1] + 1.1) / 1.1, 0, 1); ra = ra + fin ** 2 * 5; z = np.linspace(0, H, 26); jeu = np.interp(th / 2 / PI, np.arange(tours + 1), r.normal(0, .55, tours + 1)); a = th + math.radians(rot)
    A, Z = np.meshgrid(a, z, indexing='ij'); Ra = ra[:, None] + .35 * bruit(A[:, :] % (2 * PI) * 40, Z, 60, graine + 3) * (th[:, None] / th[-1]); P = np.stack([x + Ra * np.cos(A), y + Ra * np.sin(A), Z + jeu[:, None] + .8 + .6], -1); L = np.cumsum(np.r_[0, np.diff(th)] * ra); UV = np.stack(np.broadcast_arrays(L[:, None], Z), -1)
    T.objets.append(grille('rouleau', T.monde(P), UV, mat, (R - r0) / tours * .55)); c = S.tour('mandrin', S.arrondir([(r0 - 2.2, .3), (r0 - .3, .3), (r0 - .3, H + 1), (r0 - 2.2, H + 1), (r0 - 2.2, .3)], .4, 3), S.matiere('carton', '#b79a76', rug=.85, grain=.3), 96); c.location = [S.mm(v) for v in T.monde(np.array([x, y, 0.]))]; T.objets.append(c)
def haccpro50(x=0, y=0, rot=0):
    """Haccpro 50 : cinq paquets, rayé rouge, bleu, jaune, vert, et blanc devant."""
    T = Table(x, y, rot); B = '#e6e6e2'; K = [('rouge', '#cb8d92'), ('bleu', '#86aad2'), ('jaune', '#dcc77e'), ('vert', '#82bfb0'), ('blanc', None)]
    M = [matiere_feuille('h50-' + n, B, 'fin-h', 'fin-a', laisse=.34, relief=.65, dist=.3, contraste=.26, raies=c and (c, 6.7, .5)) for n, c in K]; F = [matiere_brin('h50b-' + n, B) for n, c in K]
    eventail(T, 'h50', 200, 260, M, F, [52, 34, 17, 1, -15], 0, -62, 300, par=3, pivot=(100, 62), t=.5, ep=.36, souple=10, onde=.4); return T.objets
def aiguilletees(x=0, y=0, rot=0):
    """Lavettes aiguilletées : feutre épais et pelucheux, deux feuilles par couleur."""
    T = Table(x, y, rot)
    for i, (c, a, px, py) in enumerate((('#d9adb5', 62, 0, -30), ('#e0cb7e', 43, 0, -30), ('#9cc6ad', 24, 0, -30), ('#9bb5d2', 5, 0, -30), ('#e3e2dd', -14, 0, -30))):
        m = matiere_feuille('aig%d' % i, c, 'feutre', None, laisse=.12, relief=.8, dist=.5, contraste=.2, nuage=.09, soie=.45, rug=.97); b = matiere_brin('aigb%d' % i, c, soie=.4); r = np.random.default_rng(70 + i)
        for j in range(2): P, U, V = poser(T, 'aig', 280, 210, m, px + r.normal(0, 1.6), py + r.normal(0, 1.6), a + r.normal(0, .6), 500 + 10 * i + j, pli=0, ep=2.3, creux=None, souple=9, onde=.8, pas=3, pivot=(120, 45)); T.objets.append(franges('aigf', P, b, 600 + 10 * i + j, par_mm=7, long=(.5, 2.6), ray=(.03, .06), epz=2.2))
        T.objets.append(duvet('aigd', P, b, 700 + i, 75, (3, 10), (.028, .055), .9, 2.3))
    return T.objets
def polynet_blanc(x=0, y=0, rot=0):
    """Photo p24 : une pile derrière, un éventail devant ; plus un rouleau."""
    T = Table(x, y, rot); m = matiere_feuille('pnb', '#e6e5e1', 'plein', None, laisse=.3, relief=.22, dist=.12, contraste=.03, nuage=.03); b = matiere_brin('pnbb', '#e6e5e1'); pile(T, 'pile', 235, 150, m, b, 22, 95, 118, -6, 800, t=.55, ep=.36); eventail(T, 'ev', 235, 165, m, b, list(np.linspace(-34, 14, 9)), 20, -128, 860, pivot=(150, 70), t=.5, ep=.36, souple=10, par=1); rouleau(T, m, -125, 45, H=200, R=56, graine=3); return T.objets
def polynet_bleu(x=0, y=0, rot=0):
    """Photos p25 et p28 : éventail turquoise lisse, une feuille crêpée devant, un paquet blanc derrière."""
    T = Table(x, y, rot); c = '#b2d7e2'; m = matiere_feuille('ptb', c, 'plein', None, laisse=.32, relief=.22, dist=.12, contraste=.03, nuage=.03); b = matiere_brin('ptbb', c); w = matiere_feuille('ptw', '#e6e5e1', 'plein', None, laisse=.3, relief=.22, dist=.12, contraste=.03, nuage=.03); wb = matiere_brin('ptwb', '#e6e5e1'); q = matiere_feuille('ptc', '#aed3de', 'crepe', None, ech=.52, laisse=.24, relief=.9, dist=.5, contraste=.2, nuage=.04)
    pile(T, 'blanc', 230, 170, w, wb, 3, -150, 78, 16, 900, t=.55, ep=.36); eventail(T, 'ev', 240, 180, m, b, list(np.linspace(38, -8, 8)), 62, 30, 930, pivot=(100, 60), t=.5, ep=.36, souple=10); poser(T, 'crepe', 170, 215, q, -22, -98, -24, 990, pli=4, t=.8, ep=.5, souple=12, onde=1., fr=b); return T.objets
def bluetextra(x=0, y=0, rot=0):
    """Photo p26 : deux feuilles pliées, griffes foncées et points clairs."""
    T = Table(x, y, rot); m = matiere_feuille('blu', '#b6d0dc', 'meltblown-h', None, laisse=.2, relief=.55, dist=.25, contraste=.2, nuage=.04, points=('meltblown-m', '#3d7587'), ech=.75); b = matiere_brin('blub', '#b6d0dc')
    poser(T, 'blu', 215, 270, m, -38, 8, 27, 1100, t=.8, ep=.55, onde=1., fr=b); poser(T, 'blu', 215, 270, m, 28, -6, -5, 1110, t=.8, ep=.55, onde=1., fr=b); return T.objets
def stecartex(x=0, y=0, rot=0):
    """Photo p27 : éventail couleur chamois, petits jours serrés."""
    T = Table(x, y, rot); c = '#dab49f'; m = matiere_feuille('ste', c, 'carre-h', 'carre-a', laisse=.25, relief=.65, dist=.3, contraste=.3, nuage=.12); b = matiere_brin('steb', c); eventail(T, 'ste', 205, 270, m, b, list(np.linspace(42, 0, 9)), 0, -45, 1200, pivot=(110, 90), t=.5, ep=.42, souple=9, onde=.4); return T.objets
def surfastnet(x=0, y=0, rot=0):
    """Photo p75 : deux feuilles blanches ajourées, pliées, posées en croix."""
    T = Table(x, y, rot); c = '#e5e6e1'; m = matiere_feuille('sur', c, 'fin-h', 'fin-a', laisse=.32, relief=.75, dist=.35, contraste=.3, nuage=.05); b = matiere_brin('surb', c); poser(T, 'sur', 205, 270, m, -8, 14, 48, 1300, t=.75, ep=.42, onde=2.1, fr=b, decal=3); poser(T, 'sur', 205, 270, m, 12, -10, -7, 1310, t=.75, ep=.42, onde=2.1, fr=b, decal=3.5); return T.objets
def nt_micro(x=0, y=0, rot=0):
    """Lavette NT micro + : tricot fin à fil lisse, pliée en quatre, le coin du dessus relevé."""
    T = Table(x, y, rot); c = '#9fbccd'; m = matiere_feuille('ntm', c, 'tricot', None, ech=.6, laisse=.15, relief=.9, dist=.4, contraste=.42, nuage=.06, soie=.6, rug=.7); fil = matiere_brin('ntmf', c, rug=.45, laisse=.1, ecart=.08); P, U, V = poser(T, 'ntm', 200, 200, m, 0, 0, 196, 1400, t=1.2, ep=.7, onde=1.1, pas=2, decal=2, coin=(92, 17, 2.75)); surjet(T, 'ntm', P, U, V, fil, 1401, larg=2.6, pas=.62, haut=.62, ray=(.13, .18)); return T.objets
SCENES = {'haccpro-50': (haccpro50, 560, (0, 10, 6)), 'microfibres': (microfibres, 700, (4, 0, 8)), 'nt-micro': (nt_micro, 380, (0, 0, 8)), 'aiguilletees': (aiguilletees, 560, (10, 15, 6)), 'polynet-blanc': (polynet_blanc, 660, (-2, -4, 46)), 'polynet-bleu': (polynet_bleu, 680, (-22, 4, 6)), 'bluetextra': (bluetextra, 520, (0, 0, 4)), 'stecartex': (stecartex, 520, (0, 15, 5)), 'surfastnet': (surfastnet, 520, (0, 0, 4))}
def prise(champ, cible=(0, 0, 5), azimut=-22, hauteur=38, f=16):
    """champ : grand côté de l'image, en mm, au niveau de la cible."""
    if S.arg('sec', 0): n = [o for o in bpy.data.objects if o.type in ('MESH', 'CURVES')]; print('SEC', len(n), 'objets', sum(len(o.data.vertices) for o in n if o.type == 'MESH'), 'sommets', sum(len(o.data.curves) for o in n if o.type == 'CURVES'), 'brins'); return
    r = bpy.context.scene.render; b = S.arg('bord', '')
    if b: r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = map(float, b.split(','))
    S.photo(cible=cible, distance=champ * 85 / 36, azimut=azimut, hauteur=hauteur, focale=85, f=f)
def lumiere_plat(t, force=.3):
    """Pour les vues à la verticale : une boîte basse à gauche révèle les plis, un voile au-dessus débouche."""
    k = (t / 400) ** 2 * force; S._boite('cle', (-t * 2.5, t * 1.1, t * 1.55), (0, 0, 0), t * 2.2, t * 2.1, 122 * k, coul=(1, .985, .965)); S._boite('voile', (t * .3, 0, t * 3.5), (0, 0, 0), t * 3, t * 3, 39 * k, coul=(.98, .99, 1))
def debut(): S.debut(); c = bpy.context.scene.cycles_curves; c.shape = 'RIBBONS'; bpy.context.scene.cycles.transparent_max_bounces = 48; bpy.context.scene.cycles.adaptive_threshold = .008
if __name__ == '__main__':
    M = S.arg('modele', 'lavette-verte'); debut()
    if M.startswith('lavette-'): lavette(M[8:]); lumiere_plat(420); S.sol(); prise(512, (0, 0, 2), 0, 89.99)
    else: f, champ, cible = SCENES[M]; f(); S.lumieres(champ * .8, force=S.arg('force', .6)); S.sol(); prise(champ, cible)
