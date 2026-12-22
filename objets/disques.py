"""Famille DISQUES. --modele disque|mousse|plateau|abrasifs|supports|peaux|rouleaux|boite|marguerites
Options : --couleur vert ... ; --sec 1 (construit la scène sans calculer) ; --zone x0,x1,y0,y1 (détail, de 0 à 1) ; --ombre 0
Tout est en mm. Les brins sont de vraies courbes (hair_curves), calculées avec numpy."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio as S, math, bpy, bmesh, numpy as np
from mathutils import Vector, Matrix, noise
TAU = 2 * math.pi

# ---------- pose, cadre ----------
def avant(): return set(bpy.data.objects)
def poser(av, x=0, y=0, z=0, rot=0, bx=0, by=0):
    """Déplace tout ce qui a été créé depuis av=avant(). rot autour de Z, bx/by : bascule en degrés (appliquée d'abord)."""
    bpy.context.view_layer.update(); r = math.radians; M = Matrix.Translation([S.mm(c) for c in (x, y, z)]) @ Matrix.Rotation(r(rot), 4, 'Z') @ Matrix.Rotation(r(bx), 4, 'X') @ Matrix.Rotation(r(by), 4, 'Y')
    n = [o for o in bpy.data.objects if o not in av]
    for o in n: o.matrix_world = M @ o.matrix_world
    return n
def cadre():
    s = bpy.context.scene; z = S.arg('zone')
    if z: r = s.render; r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = [float(v) for v in z.split(',')]
    if S.arg('sec', 0):
        bpy.context.view_layer.update(); n = p = 0
        for o in bpy.data.objects:
            if o.type == 'CURVES': n += len(o.data.curves); p += len(o.data.points)
        print('SEC objets', len(bpy.data.objects), 'brins', n, 'points', p, 'sommets', sum(len(m.vertices) for m in bpy.data.meshes))
        for o in bpy.data.objects:
            if o.type in ('MESH', 'CURVES', 'CURVE'): b = [o.matrix_world @ Vector(c) for c in o.bound_box]; print('  ', o.name, [round(min(v[k] for v in b) * 1000) for k in range(3)], [round(max(v[k] for v in b) * 1000) for k in range(3)])
        sys.exit(0)

# ---------- brins ----------
def lisse01(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def remous(P, lam, amp, rng, k=14):
    """Pousse les points le long du gradient d'un champ aléatoire : les brins se regroupent, des vides s'ouvrent."""
    D = np.zeros_like(P)
    for _ in range(k):
        v = rng.normal(size=3); v[2] *= .5; v /= np.linalg.norm(v); f = TAU / (lam * rng.uniform(.7, 1.5)); D += v * np.sin((P @ v) * f + rng.uniform(0, TAU))[..., None]
    return P + D * amp / math.sqrt(k / 2)
def nappe(X0, long=55, pas=1.3, boucle=(3.2, 8), zt=0, ep=14, dz=2.4, rng=None, haut=.4, tasse=.8):
    """Brins bouclés dans une nappe : X0 = points de départ (n, 2). zt = dessus, ep = profondeur remplie. Renvoie (n, m, 3)."""
    n = len(X0); m = int(long / pas); s = np.arange(m) * pas
    R = np.exp(rng.uniform(math.log(boucle[0]), math.log(boucle[1]), n)); k0 = rng.choice([-1, 1], n) / R; L = rng.uniform(14, 40, n) * boucle[0] / 3.2; ph = rng.uniform(0, TAU, n)
    kap = k0[:, None] * (.35 + 1.0 * np.sin(TAU * s / L[:, None] + ph[:, None])); th = rng.uniform(0, TAU, n)[:, None] + np.cumsum(kap, 1) * pas
    P = np.empty((n, m, 3)); P[..., 0] = np.cumsum(np.cos(th), 1) * pas; P[..., 1] = np.cumsum(np.sin(th), 1) * pas; P[..., :2] += X0[:, None] - P[:, m // 2:m // 2 + 1, :2]
    z0 = np.where(rng.random(n) < haut, rng.uniform(-ep * .2, 1, n), rng.uniform(-ep, 0, n)); Lz = rng.uniform(9, 26, n) * boucle[0] / 3.2; pz = rng.uniform(0, TAU, n)
    P[..., 2] = z0[:, None] + dz * np.sin(TAU * s / Lz[:, None] + pz[:, None]) * rng.uniform(.4, 1.2, n)[:, None]
    P[..., 2] = np.minimum(P[..., 2], -rng.uniform(0, tasse, n)[:, None])   # dessus aplati au calandrage
    P[..., 2] = zt + np.maximum(P[..., 2], -ep)
    return P
def morceaux(P, ok):
    """Coupe chaque brin là où ok est faux : renvoie la liste à plat des points et la longueur de chaque bout (au moins 4 points)."""
    n, m = ok.shape; e = np.zeros((n, m + 2), bool); e[:, 1:-1] = ok; d = np.diff(e.astype(np.int8), axis=1); a, i0 = np.nonzero(d == 1); b, i1 = np.nonzero(d == -1); L = i1 - i0; g = L >= 4; a, i0, L = a[g], i0[g], L[g]
    idx = np.repeat(a * m + i0, L) + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)); return P.reshape(-1, 3)[idx], L
def courbes(nom, Q, L, ray, mat, rng, grumeau=.25):
    """Q (N,3) en mm, L longueurs, ray rayon en mm (nombre ou tableau par brin). grumeau : la résine épaissit le brin par endroits."""
    c = bpy.data.hair_curves.new(nom); c.add_curves([int(x) for x in L]); c.attributes['position'].data.foreach_set('vector', (Q / 1000).astype(np.float32).ravel())
    N = len(Q); r = np.repeat(np.broadcast_to(ray, len(L)) * np.exp(rng.normal(0, .13, len(L))), L); g = rng.normal(0, 1, N); g = np.convolve(g, [.3, .5, .3], 'same'); r *= 1 + grumeau * np.clip(g, -1, 2.6)
    f = np.cumsum(L) - 1; r[f] *= .6
    a = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', (r / 1000).astype(np.float32)); o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); c.materials.append(mat)
    s = bpy.context.scene; s.cycles_curves.shape = 'THICK'; s.cycles_curves.subdivisions = 2; return o
def mat_brin(nom, coul, vari=.3, rug=.5, laisse=0, spec=.35, sature=1, clairs=0):
    """Brin de nylon enduit : chaque brin a sa valeur propre."""
    m = S.matiere(nom, coul, rug=rug, vari=0); n = m.node_tree; b = n.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = spec; couleur = S.hexa(coul) if isinstance(coul, str) else coul; h = n.nodes.new('ShaderNodeHairInfo'); q = n.nodes.new('ShaderNodeMapRange'); q.inputs[3].default_value = 1 - vari; q.inputs[4].default_value = 1 + vari; n.links.new(h.outputs['Random'], q.inputs[0])
    v = n.nodes.new('ShaderNodeHueSaturation'); v.inputs['Color'].default_value = couleur; v.inputs['Saturation'].default_value = sature; n.links.new(q.outputs[0], v.inputs['Value']); n.links.new(v.outputs[0], b.inputs['Base Color'])
    if clairs:   # quelques brins bien plus clairs, qui accrochent la lumière
        k = n.nodes.new('ShaderNodeMath'); k.operation = 'GREATER_THAN'; k.inputs[1].default_value = 1 - clairs; n.links.new(h.outputs['Random'], k.inputs[0]); j = n.nodes.new('ShaderNodeMath'); j.operation = 'MULTIPLY_ADD'; j.inputs[1].default_value = .5; n.links.new(k.outputs[0], j.inputs[0]); n.links.new(q.outputs[0], j.inputs[2]); n.links.new(j.outputs[0], v.inputs['Value'])
    if laisse:
        t = n.nodes.new('ShaderNodeBsdfTranslucent'); n.links.new(v.outputs[0], t.inputs[0]); x = n.nodes.new('ShaderNodeMixShader'); x.inputs[0].default_value = laisse; n.links.new(b.outputs[0], x.inputs[1]); n.links.new(t.outputs[0], x.inputs[2]); n.links.new(x.outputs[0], n.nodes['Material Output'].inputs[0])
    return m

# ---------- disque de sol ----------
#           couleur visée à l'image (médiane), lumière qui traverse, grosseur, correction de couleur (mesurée sur les essais)
SOL = {'noir-hipro': ('#23272d', 0, 1.14), 'noir': ('#262526', 0, 1.0), 'marron': ('#544f4b', 0, 1.0), 'bleu': ('#2c5c82', .05, 1.0), 'vert': ('#4c7f58', .05, 1.0),
       'rouge': ('#a93a3c', .05, 1.0), 'tan': ('#bd9f79', .1, .95), 'blanc': ('#dcdad2', .15, .95), 'aqua': ('#7db3ae', .12, .95), 'mauve': ('#a598b3', .12, .95)}
GAIN = 1.0
R_SOL, EP_SOL, TROU = 215, 25, 40     # diamètre 430 (17 pouces), pastille centrale prédécoupée et encore en place : proportion mesurée sur p34
def nuages(X, lam, rng, k=16):
    """Champ doux entre 0 et 1 environ : la densité d'un non-tissé n'est jamais égale."""
    v = 0
    for _ in range(k): a = rng.uniform(0, TAU); v = v + np.sin((X[..., 0] * math.cos(a) + X[..., 1] * math.sin(a)) * TAU / (lam * rng.uniform(.6, 1.6)) + rng.uniform(0, TAU))
    return .5 + v / math.sqrt(k / 2) * .25
def eclaircir(c, g):
    """Couleur du brin à partir de la couleur visée : les brins s'ombrent entre eux, l'image est plus foncée que la matière."""
    # loi mesurée sur les essais vert et marron : image = matière^1,29 x 0,94 (les renvois de lumière entre brins saturent la couleur)
    q = [min(.86, g * math.exp((math.log(max(v, .004)) + .062) / 1.29)) for v in S.hexa(c)[:3]]; return tuple(q) + (1,)
def disque_sol(couleur='vert', x=0, y=0, z=0, rot=0, n=None, plein=False):
    """Disque de sol. plein=False : seulement le dessus (caméra à la verticale) ; plein=True : toute l'épaisseur (vu de côté)."""
    av = avant(); rng = np.random.default_rng(1630); vise, tr, gros = SOL[couleur]; ep = EP_SOL - 1 if plein else 13; n = int((n or S.arg('brins', 125000)) * (1.6 if plein else 1)); co = eclaircir(vise, S.arg('gain', GAIN)); fond = tuple(c * (.16 if couleur != 'blanc' else .55) for c in co[:3]) + (1,)
    # deux familles de brins : un matelas fin et serré, puis des brins plus gros et plus rares dessus ; des nuages de 3 à 8 cm et des creux entre les paquets
    g2 = np.random.default_rng(77); graines = [int(v) for v in g2.integers(0, 1 << 30, 4)]; cham = lambda X, lam, k: np.clip(nuages(X, lam, np.random.default_rng(graines[k])), 0, 1)
    def famille(n, long, boucle, dz, tasse, haut, prof, ray, vari, creuse, r0=0):
        a = rng.uniform(0, TAU, n); r = np.sqrt(rng.uniform(r0 * r0, (R_SOL + 5) ** 2, n)); X = np.stack([r * np.cos(a), r * np.sin(a)], 1); X = X[rng.random(n) < .3 + .95 * cham(X, 52, 0)]
        P = nappe(X, long=long, pas=.85, boucle=boucle, zt=EP_SOL, ep=prof, dz=dz, rng=rng, haut=haut, tasse=tasse); F = remous(P, 6, .38, np.random.default_rng(5), 30); F = remous(F, 11, .75, np.random.default_rng(6), 30); F = remous(F, 27, 1.3, np.random.default_rng(7), 20)
        F[..., 2] = np.minimum(F[..., 2], P[..., 2] + .5) - creuse * (1 - cham(P, 9.5, 1)) ** 2 - 1.0 * (1 - cham(P, 52, 0)); P = F
        q = np.hypot(P[..., 0], P[..., 1]); t = np.arctan2(P[..., 1], P[..., 0]); bord = R_SOL + .7 * np.sin(3 * t + 1) + .5 * np.sin(7 * t) + .4 * np.sin(17 * t + 2); u = lisse01((q - bord + 9) / 11); N = len(P)
        P[..., 2] = np.where(P[..., 2] > EP_SOL / 2, P[..., 2] - 3.4 * u ** 2, P[..., 2] + 2.5 * u ** 2); ok = q < bord - .8 + np.minimum(rng.exponential(.8, N), 4)[:, None]
        fente = .1 - rng.exponential(.12, N)[:, None]; pont = False; P[..., 2] -= .8 * lisse01((TROU + .5 - q) / 1.6)   # pastille prédécoupée, encore en place : à peine plus basse; ok &= (np.abs(q - TROU - .5 * np.sin(4 * t) - .3 * np.sin(11 * t)) > fente) | pont
        if plein: P[..., 2] = np.maximum(P[..., 2], .3 + rng.uniform(0, .8, N)[:, None])   # posé : rien ne traverse le sol
        Q, L = morceaux(P, ok); courbes('brins-' + couleur, Q, L, ray * gros, mat_brin('brin-' + couleur, co, vari=vari, rug=.3, spec=.9, laisse=tr, clairs=.09 if ray > .3 else .03), rng, .38); return Q
    famille(int(n * .62), 34, (1.4, 5), 1.7, 1.8, .2, ep, .2, .4, 5.0); Q = famille(int(n * .095), 42, (2.2, 7.5), 1.5, .8, .75, 6, .33, .3, 4.2)
    famille(int(n * .16), 22, (1.4, 5), 1.7, .5, 0, EP_SOL - 3, .2, .35, 1.5, R_SOL - 17)   # le chant : des brins sur toute l'épaisseur
    # grains d'abrasif pris dans le liant : petits éclats posés sur les brins du dessus
    k = rng.choice(len(Q), 26000 if couleur not in ('aqua', 'mauve', 'blanc') else 7000, replace=False); G = Q[k] + rng.normal(0, .16, (len(k), 3)) + [0, 0, .2]; d = rng.normal(0, 1, (len(k), 3)); d /= np.linalg.norm(d, axis=1)[:, None]; e = rng.uniform(.1, .26, len(k)); P = G[:, None] + d[:, None] * (e[:, None] * np.linspace(-1, 1, 4))[..., None]
    gr = eclaircir(vise, S.arg('gain', GAIN) * 1.7); courbes('grains-' + couleur, P.reshape(-1, 3), np.full(len(k), 4), e * .8, mat_brin('grain-' + couleur, gr, vari=.5, rug=.2, spec=.9), rng, 0)
    S.tour('galette', [(0, 3), (R_SOL - 12, 3), (R_SOL - 9, 5), (R_SOL - 9, EP_SOL - 14), (R_SOL - 12, EP_SOL - 12.5), (0, EP_SOL - 12.5)], S.matiere('galette-' + couleur, fond, rug=1, vari=0), 256, onde=lambda a, r, z: r + 1.5 * math.sin(9 * a) + math.sin(23 * a) if r > 100 else r)
    return poser(av, x, y, z, rot)
def ciel(rase=2.6, bas=.05, zenith=.55, elev=.5, larg=.2):
    """Lumière exactement de révolution (aucun reflet ne tourne avec le disque) : une couronne claire tout autour, basse, qui rase les brins, et un zénith faible."""
    n = bpy.context.scene.world.node_tree; b = n.nodes['Background']; g = n.nodes.new('ShaderNodeTexCoord'); s = n.nodes.new('ShaderNodeSeparateXYZ'); n.links.new(g.outputs['Generated'], s.inputs[0])
    def op(o, a, v): m = n.nodes.new('ShaderNodeMath'); m.operation = o; [n.links.new(q, m.inputs[k]) if hasattr(q, 'node') else setattr(m.inputs[k], 'default_value', q) for k, q in ((0, a), (1, v))]; return m.outputs[0]
    e = op('DIVIDE', op('SUBTRACT', s.outputs[2], elev), larg); c = op('POWER', math.e, op('MULTIPLY', op('MULTIPLY', e, e), -1.0)); z = op('POWER', op('MAXIMUM', s.outputs[2], 0.0), 3.0)
    n.links.new(op('ADD', op('ADD', op('MULTIPLY', c, rase), op('MULTIPLY', z, zenith)), bas), b.inputs[1])
def verticale(largeur, z=0, dist=5000):
    """Caméra C : à la verticale, largeur = mm visibles, centre exact du cadre."""
    s = bpy.context.scene; c = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', c); s.collection.objects.link(o); s.camera = o; o.location = (0, 0, S.mm(z + dist)); c.sensor_width = 36; c.lens = 36 * dist / largeur; c.clip_end = 100
    s.render.filepath = os.path.abspath(S.arg('sortie', 'essai.png')); bpy.ops.render.render(write_still=True); print('IMAGE', s.render.filepath)

# ---------- mousses ----------
MOUSSE = {'noire': '#2c2c2f', 'orange': '#c6733f', 'bleue': '#6d8fb1', 'blanche': '#cdcabf'}
def revolution(nom, prof, mat, seg=128, dens=4):
    """Solide de révolution soudé au centre, maillage régulier, prêt pour le vrai relief."""
    q = [prof[0]]
    for a, b in zip(prof, prof[1:]):
        k = max(1, int(math.dist(a, b) / dens)); q += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(1, k + 1)]
    V, F = [], []; P = len(q)
    def plat(bout):   # fonds en grille carrée arrondie : pas de point de fuite au centre
        N = seg // 4; rc = bout[-1][0]; k = len(V); zr = lambda r: float(np.interp(r, [c[0] for c in bout], [c[1] for c in bout]))
        for i in range(N + 1):
            for j in range(N + 1):
                a, b = 2 * i / N - 1, 2 * j / N - 1; r, f = (a, math.pi / 4 * b / a) if abs(a) > abs(b) else ((b, math.pi / 2 - math.pi / 4 * a / b) if b else (0, 0)); V.append((rc * r * math.cos(f), rc * r * math.sin(f), zr(abs(r) * rc)))
        F.extend((k + i * (N + 1) + j, k + (i + 1) * (N + 1) + j, k + (i + 1) * (N + 1) + j + 1, k + i * (N + 1) + j + 1) for i in range(N) for j in range(N))
    if q[0][0] == 0: k = next(i for i in range(1, P) if q[i + 1][0] <= q[i][0] or q[i + 1][0] > .8 * max(c[0] for c in q)); plat(q[:k + 1]); q = q[k:]
    if q[-1][0] == 0: w = q[::-1]; k = next(i for i in range(1, len(w)) if w[i + 1][0] <= w[i][0] or w[i + 1][0] > .8 * max(c[0] for c in q)); plat(w[:k + 1]); q = q[:len(q) - k]
    P = len(q); o0 = len(V)
    for i in range(seg): V += [(r * math.cos(TAU * i / seg), r * math.sin(TAU * i / seg), z) for r, z in q]
    for i in range(seg):
        for j in range(P - 1): a, b = o0 + i * P + j, o0 + ((i + 1) % seg) * P + j; F.append((a, b, b + 1, a + 1))
    me = bpy.data.meshes.new(nom); me.from_pydata([[c / 1000 for c in v] for v in V], [], F); b = bmesh.new(); b.from_mesh(me); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-6); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(me); b.free()
    for p in me.polygons: p.use_smooth = True
    me.materials.append(mat); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o); return o
def fin(o, taux=1.3):
    """Subdivision fine à la taille du pixel : le relief devient de la vraie géométrie."""
    s = bpy.context.scene; s.cycles.feature_set = 'EXPERIMENTAL'; s.cycles.dicing_rate = taux; s.cycles.max_subdivisions = 12; m = o.modifiers.new('fin', 'SUBSURF'); m.subdivision_type = 'SIMPLE'; m.levels = 0; m.render_levels = 1; o.cycles.use_adaptive_subdivision = True; return o
def mat_mousse(nom, coul, cellule=1.05, creux=.45, dessus=26):
    """Mousse coupée : cellules rondes ouvertes de deux tailles (0,5 à 1,5 mm), cloisons fines, vrai relief."""
    m = S.matiere(nom, coul, rug=.62, vari=0); n = m.node_tree; b = n.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .07 if coul == MOUSSE['noire'] else .14; N = n.nodes.new; K = n.links.new
    def op(o, a, v, w=None):
        x = N('ShaderNodeMath'); x.operation = o
        for k, q in enumerate((a, v, w)):
            if q is not None: K(q, x.inputs[k]) if hasattr(q, 'node') else setattr(x.inputs[k], 'default_value', q)
        return x.outputs[0]
    g = N('ShaderNodeTexCoord'); w = N('ShaderNodeTexNoise'); w.inputs['Scale'].default_value = 260; w.inputs['Detail'].default_value = 1; K(g.outputs['Object'], w.inputs['Vector']); d = N('ShaderNodeVectorMath'); d.operation = 'MULTIPLY_ADD'; d.inputs[1].default_value = (.0012,) * 3; K(w.outputs['Color'], d.inputs[0]); K(g.outputs['Object'], d.inputs[2])
    def cel(t, a, z):
        f = N('ShaderNodeTexVoronoi'); f.inputs['Scale'].default_value = 1000 / t; f.inputs['Randomness'].default_value = .85; K(d.outputs[0], f.inputs['Vector']); s = N('ShaderNodeSeparateColor'); K(f.outputs['Color'], s.inputs[0])
        q = N('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHSTEP'; q.inputs[1].default_value = z; q.inputs[2].default_value = a; K(op('MULTIPLY_ADD', s.outputs[1], .16, f.outputs['Distance']), q.inputs[0]); return op('MULTIPLY', q.outputs[0], op('MULTIPLY_ADD', s.outputs[0], .55, .45))
    v = op('MAXIMUM', cel(cellule, .3, .66), op('MULTIPLY', cel(cellule * .55, .3, .64), .55))
    x = N('ShaderNodeMix'); x.data_type = 'RGBA'; x.inputs[6].default_value = S.hexa(coul); x.inputs[7].default_value = tuple(c * .7 for c in S.hexa(coul)[:3]) + (1,); K(v, x.inputs[0]); K(x.outputs[2], b.inputs['Base Color'])
    h = N('ShaderNodeDisplacement'); h.inputs['Midlevel'].default_value = 0; h.inputs['Scale'].default_value = -S.mm(creux); z = N('ShaderNodeSeparateXYZ'); K(g.outputs['Object'], z.inputs[0]); a = N('ShaderNodeMapRange'); a.interpolation_type = 'SMOOTHSTEP'; a.inputs[1].default_value = S.mm(dessus - 5); a.inputs[2].default_value = S.mm(dessus + 1.4); a.inputs[3].default_value = 1; a.inputs[4].default_value = .45; K(z.outputs[2], a.inputs[0])   # le dessus, coupé et tassé, est moins creusé que le chant
    K(op('MULTIPLY', v, a.outputs[0]), h.inputs['Height']); K(h.outputs[0], n.nodes['Material Output'].inputs['Displacement']); m.displacement_method = 'BOTH'; return m
SUR_PLATEAU = 14.2   # mm : dessus des crochets du plateau velcro
def velcro_boucles(R, z=0, ep=2.2, coul='#d9d8d2', seulement_bord=True, graine=3, dessus=False):
    """Face velours d'un velcro : une fine nappe de boucles. dessus=True : la face visible est en haut."""
    rng = np.random.default_rng(graine); r0 = R - 7 if seulement_bord else 0; n = int((R * R - r0 * r0) * math.pi * 1.3); a = rng.uniform(0, TAU, n); r = np.sqrt(rng.uniform(r0 * r0, R * R, n))
    P = nappe(np.stack([r * np.cos(a), r * np.sin(a)], 1), long=9, pas=.45, boucle=(.7, 1.7), zt=ep, ep=ep, dz=.8, rng=rng, haut=.5 if dessus else .1, tasse=.3); q = np.hypot(P[..., 0], P[..., 1]); Q, L = morceaux(P, q < R + rng.exponential(.25, n)[:, None]); Q[:, 2] += z
    S.tour('velcro-fond', [(0, z + .1), (R - .8, z + .1), (R - .6, z + ep - .6), (0, z + ep - .6)], S.matiere('velcro-fond', coul, rug=.95, vari=0), 160); return courbes('velcro-boucles', Q, L, .075, mat_brin('velcro-' + coul, coul, vari=.15, laisse=.15), rng, 0)
def velcro_crochets(R, z=0, coul='#33353a', pas=1.5, trous=(), graine=5):
    """Face crochets : rangs serrés de petits crochets à tête courbe."""
    rng = np.random.default_rng(graine); g = np.arange(-R, R, pas); X, Y = np.meshgrid(g, g); X = X + (np.arange(len(g))[:, None] % 2) * pas / 2; X, Y = X.ravel() + rng.normal(0, .09, X.size), Y.ravel() + rng.normal(0, .06, X.size); k = np.hypot(X, Y) < R - .6
    for (tx, ty, tr) in trous: k &= np.hypot(X - tx, Y - ty) > tr + .5
    X, Y = X[k], Y[k]; n = len(X); s = np.where(np.arange(n) % 2, 1, -1); prof = np.array([(0, 0), (0, .55), (.05, .95), (.3, 1.25), (.6, 1.2), (.72, .95)]); P = np.empty((n, 6, 3)); d = rng.normal(0, .25, n)
    P[..., 0] = X[:, None] + prof[:, 0] * (s * np.cos(d))[:, None]; P[..., 1] = Y[:, None] + prof[:, 0] * np.sin(d)[:, None]; P[..., 2] = z + prof[:, 1] * rng.uniform(.9, 1.08, n)[:, None]
    return courbes('crochets', P.reshape(-1, 3), np.full(n, 6), .13, mat_brin('crochet-' + coul, coul, vari=.12, rug=.35, spec=.5), rng, 0)
def mousse(couleur='noire', x=0, y=0, z=0, rot=0, H=28, D=150):
    """Mousse de lustrage : chant légèrement bombé, arête haute adoucie, velcro dessous (en retrait de 2 mm)."""
    av = avant(); R = D / 2; b = 2.4; m = mat_mousse('mousse-' + couleur, MOUSSE[couleur]); p = S.arrondir([(0, H), (R - 1.6, H), (R + 1, H * .56), (R - .8, b), (0, b)], [0, 4.2, 9, 1.4, 0], 8)
    fin(revolution('mousse', p, m)); velcro_boucles(R - 4, 0, 2.7); return poser(av, x, y, z, rot)
def plateau_velcro(x=0, y=0, z=0, rot=0, D=150, trous=(), H=15, bx=0, coul='#1e1f22', vis=True):
    """Support de disques : dos rigide, mousse de polyuréthane, face crochets au-dessus."""
    av = avant(); R = D / 2; noir = S.matiere('pu-noir', coul, rug=.62, grain=.35, grain_taille=.5, vari=.08); k = H / 15
    S.tour('dos-rigide', S.arrondir([(0, 0), (R * .5, 0), (R * .86, 1.2 * k), (R - 3, 4.6 * k), (0, 4.6 * k)], [0, 4, 4, .8, 0], 6), noir, 224); S.tour('mousse-pu', S.arrondir([(0, 4.5 * k), (R - 2.4, 4.5 * k), (R, 7.5 * k), (R, 11.3 * k), (R - .6, 12.2 * k), (0, 12.2 * k)], [0, 1, 2, .8, .6, 0], 6), mat_pu(), 224)
    revolution('support-crochets', S.arrondir([(0, 12 * k), (R - .3, 12 * k), (R - .2, 13.3 * k), (0, 13.3 * k)], .4, 4), S.matiere('bande', '#2b2d31', rug=.5), dens=8); velcro_crochets(R - .4, 13.2 * k); return poser(av, x, y, z, rot, bx)

# ---------- disques abrasifs ----------
def trous15(): return [(0, 0, 9)] + [(40 * math.cos(TAU * k / 6), 40 * math.sin(TAU * k / 6), 5) for k in range(6)] + [(60 * math.cos(TAU * (k + .5) / 8), 60 * math.sin(TAU * (k + .5) / 8), 5) for k in range(8)]
def mat_grain(nom='grain', coul='#8f4a40', taille=.36):
    m = S.matiere(nom, coul, rug=.75, vari=0); n = m.node_tree; b = n.nodes['Principled BSDF']; g = n.nodes.new('ShaderNodeTexCoord'); v = n.nodes.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = 1000 / taille; n.links.new(g.outputs['Object'], v.inputs['Vector'])
    s = n.nodes.new('ShaderNodeSeparateColor'); n.links.new(v.outputs['Color'], s.inputs[0]); q = n.nodes.new('ShaderNodeMapRange'); q.inputs[3].default_value = .62; q.inputs[4].default_value = 1.35; n.links.new(s.outputs[0], q.inputs[0]); h = n.nodes.new('ShaderNodeHueSaturation'); h.inputs['Color'].default_value = S.hexa(coul); n.links.new(q.outputs[0], h.inputs['Value']); n.links.new(h.outputs[0], b.inputs['Base Color'])
    r = n.nodes.new('ShaderNodeMapRange'); r.inputs[3].default_value = .3; r.inputs[4].default_value = .95; n.links.new(s.outputs[1], r.inputs[0]); n.links.new(r.outputs[0], b.inputs['Roughness']); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = .8; u.inputs['Distance'].default_value = S.mm(taille * .5); u.invert = True; n.links.new(v.outputs['Distance'], u.inputs['Height']); n.links.new(u.outputs[0], b.inputs['Normal']); return m
def feuille_trouee(nom, R, trous, ep, mats, galbe=lambda x, y: 0, pas=4):
    """Rond percé d'épaisseur ep, maillé finement pour pouvoir le galber."""
    from mathutils.geometry import delaunay_2d_cdt as cdt
    V, F = [], []
    def boucle(cx, cy, r, n): k = len(V); V.extend(Vector((cx + r * math.cos(TAU * i / n), cy + r * math.sin(TAU * i / n))) for i in range(n)); F.append(list(range(k, k + n)))
    boucle(0, 0, R, 200)
    for t in trous: boucle(*t, 40)
    k = int(R / pas) + 1
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            x, y = (i + .5 * (j % 2)) * pas, j * pas * .87
            if math.hypot(x, y) < R - 1.5 and all(math.hypot(x - a, y - b) > c + 1.2 for a, b, c in trous): V.append(Vector((x, y)))
    v, _, f, *_ = cdt(V, [], F, 2, 1e-5); f = [t for t in f if math.hypot(*(sum((v[i] for i in t), Vector((0, 0))) / len(t))) < R and all(math.hypot(sum(v[i].x for i in t) / len(t) - a, sum(v[i].y for i in t) / len(t) - b) > c * .97 for a, b, c in trous)]
    o = S.objet(nom, [(p.x, p.y, galbe(p.x, p.y)) for p in v], f, None, angle=40)
    if sum(p.normal.z for p in o.data.polygons) < 0: o.data.flip_normals()
    for m in mats: o.data.materials.append(m)
    s = o.modifiers.new('ep', 'SOLIDIFY'); s.thickness = S.mm(ep); s.offset = -1; s.material_offset = len(mats) - 1; s.material_offset_rim = len(mats) - 1; return o
def disque_abrasif(x=0, y=0, z=0, rot=0, bx=0, by=0, velcro=False, galbe=.5, graine=0, D=150):
    """velcro=False : grain dessus. velcro=True : retourné, face velours dessus (vraies boucles)."""
    av = avant(); T = trous15(); M = bpy.data.materials.get; g = M('grain') or mat_grain(); d = M('dos-velcro') or S.matiere('dos-velcro', '#cfcdc4', rug=.95, vari=0); f = lambda X, Y: galbe * noise.noise(Vector((X / 55, Y / 55, graine * 3.1)))
    feuille_trouee('abrasif', D / 2, T, .9, [d, g] if velcro else [g, d], f)
    if velcro:
        rng = np.random.default_rng(9 + graine); R = D / 2; n = int(R * R * math.pi * 1.5); a = rng.uniform(0, TAU, n); r = R * np.sqrt(rng.random(n)); P = nappe(np.stack([r * np.cos(a), r * np.sin(a)], 1), long=8, pas=.45, boucle=(.6, 1.6), zt=.75, ep=.9, dz=.5, rng=rng, haut=.5, tasse=.25); ok = np.hypot(P[..., 0], P[..., 1]) < R + rng.exponential(.15, n)[:, None]
        for (a, b, c) in T: ok &= np.hypot(P[..., 0] - a, P[..., 1] - b) > c - rng.exponential(.2, n)[:, None]
        Q, L = morceaux(P, ok); Q[:, 2] += [f(a, b) for a, b in Q[:, :2]]; courbes('velours', Q, L, .06, mat_brin('velours', '#dbd9d1', vari=.14, laisse=.12), rng, 0)
    return poser(av, x, y, z, rot, bx, by)
def pile_abrasifs(n=16, x=0, y=0, z=0, rot=0, jeu=1.0, tour=4):
    import random; r = random.Random(4); av = avant()
    for k in range(n): disque_abrasif(r.gauss(0, jeu * .6), r.gauss(0, jeu * .6), .9 + k * 1.02, r.gauss(0, tour) if k % 5 else r.gauss(0, tour * 2.5), galbe=.35, graine=k)
    return poser(av, x, y, z, rot)

# ---------- petits supports à vis ----------
def support_vis(D=75, x=0, y=0, z=0, rot=0, bx=0, by=0):
    """Support à vis posé côté velcro : dos rigide, tige filetée vers le haut."""
    av = avant(); R = D / 2; k = .75 + D / 300; acier = bpy.data.materials.get('acier') or S.matiere('acier', '#9a9da0', rug=.26, metal=1); noir = bpy.data.materials.get('pu-noir') or S.matiere('pu-noir', '#1e1f22', rug=.6, grain=.35, grain_taille=.5)
    velcro_crochets(R - .5, -.05, pas=1.4); S.tour('bande', S.arrondir([(0, 1), (R - .4, 1), (R - .2, 2), (0, 2)], .3, 3), noir, 160)
    S.tour('mousse-pu', S.arrondir([(0, 1.9), (R - .3, 1.9), (R, 3), (R - .5, 8 * k), (R - 3, 10.5 * k), (0, 10.5 * k)], [0, .6, .8, 1.6, 2, 0], 6), mat_pu(), 192)
    a = min(R * .74, R - 4.5); h = 10.4 * k; S.tour('dos', S.arrondir([(0, h), (a, h), (a, h + 1.6), (R * .4, h + 4.5), (R * .3, h + 8), (0, h + 8)], [0, .4, 1, 3, 1.2, 0], 6), noir, 160); h += 8
    S.tour('embase', S.arrondir([(0, h - .2), (6.2, h - .2), (6.2, h + 1.6), (0, h + 1.6)], .5, 4), acier, 6 * 16, onde=lambda t, r, q: r / max(math.cos((t + math.pi / 6) % (math.pi / 3) - math.pi / 6), .1) * .93 if r > 5 else r)
    p = [(0, h + 1.5), (3.2, h + 1.5)]
    for i in range(12): q = h + 2.4 + i * 1.05; p += [(3.25, q), (3.95, q + .42), (3.95, q + .55), (3.25, q + .95)]
    p += [(3.1, h + 15.2), (2.5, h + 16), (0, h + 16)]; S.tour('filet', p, acier, 64, angle=20); return poser(av, x, y, z, rot, bx, by)
def mat_pu(): return bpy.data.materials.get('pu-jaune') or S.matiere('pu-jaune', '#d8bb35', rug=.6, grain=.4, grain_taille=.6, vari=.07)

# ---------- peau de mouton ----------
def peau(x=0, y=0, z=0, rot=0, bx=0, by=0, D=182, H=16, n=200000, retourne=False, graine=2):
    """Laine rase et dense : touffes douces, frisure fine, dessus en nuage, bord qui déborde du support et retombe. retourne=True : dos velcro noir, bord surjeté."""
    av = avant(); rng = np.random.default_rng(graine); R = D / 2 - 11; a = rng.uniform(0, TAU, n); r = R * np.sqrt(rng.random(n)); r = np.where(rng.random(n) < .16, R * rng.uniform(.93, 1, n), r); X = np.stack([r * np.cos(a), r * np.sin(a)], 1); m = 22; t = np.linspace(0, 1, m)
    def champ(X, lam, g):   # champ vectoriel doux : la laine se couche par plages, jamais en mèches rangées
        q = np.random.default_rng(graine * 10 + g); return np.stack([nuages(X, lam, np.random.default_rng(int(q.integers(1 << 30)))) - .5 for _ in (0, 1)], 1)
    u = X / np.maximum(r, 1e-3)[:, None]; e = lisse01((r - R * .72) / (R * .28)) * 1.25; couche = (.55 * champ(X, 34, 1) + .6 * champ(X, 9, 2) + .4 * champ(X, 4.2, 3)) * (1 - .6 * np.sin(np.minimum(e, 1.57)))[:, None] + rng.normal(0, .15, (n, 2)); dirx = np.sin(e)[:, None] * u + couche * (.55 + .2 * np.cos(e))[:, None]; dz = np.cos(e)
    haut = H * rng.uniform(.86, 1.04, n) * (.8 + .3 * nuages(X, 30, rng) + .12 * nuages(X, 7, rng)) * (1 + .15 * np.sin(e)); f = rng.uniform(3.6, 5.6, n); ph = 5 * nuages(X, 5, rng) + rng.normal(0, .5, n); w = (.55 * t ** .7)[None, :]
    P = np.empty((n, m, 3))
    for k in (0, 1): P[..., k] = X[:, k:k + 1] + dirx[:, k:k + 1] * haut[:, None] * (.35 * t + .65 * t ** 1.8) + w * np.sin(TAU * t * haut[:, None] / f[:, None] + ph[:, None] + k * math.pi / 2)
    P[..., 2] = 2 + dz[:, None] * haut[:, None] * t - 9 * np.sin(e)[:, None] * t ** 2.2 * .55; P[..., 2] = np.maximum(P[..., 2], .25 + rng.uniform(0, 1, n)[:, None] * t)
    if retourne: P[..., 2] = np.minimum(P[..., 2], 12.5 + rng.uniform(-1.5, .5, n)[:, None])
    Q, L = morceaux(P, np.ones((n, m), bool)); courbes('laine', Q, L, .085, mat_brin('laine', '#fbf9f4', vari=.03, rug=.6, laisse=.55, spec=.25), rng, 0)
    noir = S.matiere('cuir', '#232427', rug=.8, vari=.05); S.tour('dos', S.arrondir([(0, 0), (R, 0), (R + .4, 1), (R, 2.4), (0, 2.4)], [0, .5, .5, .5, 0], 4), noir, 192)
    if retourne:
        k = int(R * R * math.pi * 1.4); a = rng.uniform(0, TAU, k); q = (R - 1) * np.sqrt(rng.random(k)); P = nappe(np.stack([q * np.cos(a), q * np.sin(a)], 1), long=8, pas=.45, boucle=(.6, 1.6), zt=.9, ep=1, dz=.5, rng=rng, haut=.5, tasse=.25); Q, L = morceaux(P, np.hypot(P[..., 0], P[..., 1]) < R - .3); Q[:, 2] *= -1; courbes('velours-noir', Q, L, .065, mat_brin('velours-noir', '#3a3b40', vari=.25, spec=.4), rng, 0)
        k = 118; a = TAU * np.arange(k) / k + rng.normal(0, .004, k); pr = np.array([(-5.5, -.2, 0), (-4.6, -.75, .1), (-2.5, -.95, .35), (-.4, -.8, .65), (.7, .2, .9), (.6, 1.6, 1)]); q = R + pr[:, 0] * 1.0 + rng.normal(0, .15, k)[:, None]; b = a[:, None] + pr[:, 2] * 2.4 / R; P = np.stack([q * np.cos(b), q * np.sin(b), np.broadcast_to(pr[:, 1], b.shape)], -1)
        courbes('surjet', P.reshape(-1, 3), np.full(k, 6), .38, mat_brin('fil', '#cfcbbd', vari=.08, rug=.6), rng, 0)
        bpy.context.view_layer.update(); z += 12.7
        for o in set(bpy.data.objects) - av: o.matrix_world = Matrix.Rotation(math.pi, 4, 'X') @ o.matrix_world
    return poser(av, x, y, z, rot, bx, by)

# ---------- rouleaux abrasifs ----------
AGRO = {'vert': ('#4c7f58', '#12331f'), 'blanc': ('#dedbd1', '#b3b1a8'), 'noir': ('#333335', '#121213')}
def rouleau_abrasif(couleur='vert', x=0, y=0, z=0, rot=0, H=140, long=3000, ep=7.6, r0=17, graine=1):
    """Vraie spirale : la nappe de brins est enroulée. Dernier tour en entier, tours intérieurs seulement près de la tranche."""
    av = avant(); rng = np.random.default_rng(graine); co, fond = AGRO[couleur]; co = eclaircir(co, 1.1); k = ep / TAU; TH = (-r0 + math.sqrt(r0 * r0 + 2 * k * long)) / k; Rf = r0 + k * TH; der = TAU * Rf * 1.12
    n1, n2 = int(der * H * .36), int(long * 14 * .42)
    U = np.concatenate([np.stack([rng.uniform(long - der, long + 8, n1), rng.uniform(-6, H + 6, n1)], 1), np.stack([rng.uniform(0, long - der, n2), rng.uniform(H - 13, H + 5, n2)], 1)])
    P = nappe(U, long=38, pas=1.1, boucle=(2.2, 5.5), zt=ep - 1.1, ep=ep - 1.6, dz=1.5, rng=rng, haut=.45, tasse=.6); P = remous(P, 5.5, .6, rng); n = len(U)
    ok = (P[..., 1] > -.4 - rng.exponential(.3, n)[:, None]) & (P[..., 1] < H + np.minimum(rng.exponential(.7, n), 3.5)[:, None]) & (P[..., 0] < long + rng.exponential(.7, n)[:, None]) & (P[..., 0] > 0)
    s, L = morceaux(P, ok); t = (-r0 + np.sqrt(r0 * r0 + 2 * k * np.maximum(s[:, 0], 0))) / k; leve = 5 * lisse01((s[:, 0] - long + 60) / 70) ** 1.5; rho = r0 + k * t - ep + s[:, 2] + leve; fi = t - TH
    Q = np.stack([rho * np.cos(fi), rho * np.sin(fi), np.maximum(s[:, 1], .15)], 1); courbes('agro-' + couleur, Q, L, .2, mat_brin('agro-' + couleur, co, laisse=.08 if couleur != 'noir' else 0), rng)
    f = S.matiere('agro-fond-' + couleur, fond, rug=1, vari=0); e = 2.2; V, F = [], []; N = int(TH / .06)   # âme sombre de la nappe, en spirale, sous les brins
    for i in range(N + 1): t = TH * i / N - (.03 if i == N else 0); a = t - TH; c = r0 + k * t - ep + 2.9; lv = 5 * float(lisse01((r0 * t + k * t * t / 2 - long + 60) / 70)) ** 1.5; V += [((c + d + lv) * math.cos(a), (c + d + lv) * math.sin(a), q) for d, q in ((-e / 2, 1), (e / 2, 1), (e / 2, H - 4), (-e / 2, H - 4))]
    for i in range(N): a, b = i * 4, i * 4 + 4; F += [(a + j, b + j, b + (j + 1) % 4, a + (j + 1) % 4) for j in range(4)]
    S.objet('ame', V, F + [(0, 1, 2, 3), (N * 4 + 3, N * 4 + 2, N * 4 + 1, N * 4)], f); return poser(av, x, y, z, rot)

# ---------- boîte métallique ----------
def boite_metal(x=0, y=0, z=0, rot=0, R=79, H=104, disques=True, couvercle=True):
    av = avant(); fer = S.matiere('fer-blanc', '#b4b6b7', rug=.27, metal=1, vari=.08, grain=.05, grain_taille=2); dedans = S.matiere('fer-dedans', '#a5a59f', rug=.38, metal=1, vari=.06)
    p = [(0, 2), (R - 6, 2), (R - 4, 0), (R, 0), (R + 1, .8), (R + 1, 2.4), (R, 3.2), (R, 14), (R + .9, 16), (R, 18), (R, H - 20), (R + .9, H - 18), (R, H - 16), (R - .6, H - 12), (R - .6, H - 1.8), (R + .1, H - .6), (R - .5, H + .3), (R - 1.4, H - .4), (R - 1.2, H - 2), (R - 1.2, 3), (0, 3)]
    S.tour('boite', S.arrondir(p, [0, 1, 1, .8, .6, .6, .6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.4, .6, .5, .5, .5, .5, 1, 0], 5), fer, 256)
    S.boite('soudure', .5, 5, H - 24, .2, dedans, (R * math.cos(2.4), R * math.sin(2.4), H / 2)).rotation_euler.z = 2.4
    if disques: pile_abrasifs(22, z=H - 36, jeu=1.2, tour=3); S.tour('pile', [(0, 4), (74, 4), (74, H - 36), (0, H - 36)], mat_grain('grain-pile'), 160)
    if couvercle:
        c = avant(); q = [(0, 15), (R - 14, 15), (R - 11, 13.4), (R - 7, 13.4), (R - 4, 15), (R - 1, 15), (R + 1, 13), (R + 1, 1.4), (R + 1.8, .7), (R + 1, 0), (R + .3, .8), (R + .3, 12.6), (R - 1.4, 14.3), (0, 14.3)]
        S.tour('couvercle', S.arrondir(q, [0, 1.6, 1.6, 1.6, 1.6, 1.6, 1.8, .4, .4, .4, .4, 1.6, .5, 0], 5), fer, 256); poser(c, by=-90); incl = 14; n = poser(c, x=R + 24, y=-30, rot=-24, by=-incl); bpy.context.view_layer.update(); poser(c, z=.2 - 1000 * min((o.matrix_world @ v.co).z for o in n for v in o.data.vertices))
        bpy.context.view_layer.update(); W = np.array([o.matrix_world @ v.co for o in n for v in o.data.vertices]) * 1000; W = W[W[:, 2] < H + .3]; g = np.array([math.cos(math.radians(-24)), math.sin(math.radians(-24))]); k = 0   # et s'appuie vraiment sur la boîte
        while np.hypot(W[:, 0] - k * g[0], W[:, 1] - k * g[1]).min() > R + 1.2 and k < 40: k += .2
        poser(c, x=-k * g[0], y=-k * g[1])
    return poser(av, x, y, z, rot)

# ---------- marguerites ----------
def fleur(cx, cy, pos, mat, r=17.6, ep=.16, graine=0):
    """Fleur abrasive à huit pétales, posée par la fonction pos(x, y, h)."""
    V, F = [], []; na, nr = 144, 14
    for j in range(nr + 1):
        for i in range(na): a = TAU * i / na; q = r * (1 + .06 * math.cos(8 * a + .3) - .017 * math.cos(16 * a + .6)) * (j / nr) if j else .01; h = ep if j < nr else 0; V.append(pos(cx + q * math.cos(a), cy + q * math.sin(a), h))
    for j in range(nr): F += [(j * na + i, j * na + (i + 1) % na, (j + 1) * na + (i + 1) % na, (j + 1) * na + i) for i in range(na)]
    return S.objet('fleur', V, F, mat, angle=50)
def marguerites(x=0, y=0, z=0, rot=0, R=41, L=80, r0=19):
    """Rouleau couché (axe X) : papier siliconé blanc, deux rangs de fleurs grises, comme p22. Une bande de deux fleurs posée devant."""
    av = avant(); pap = S.matiere('siliconé', '#e4e6e6', rug=.3, vari=.05, sss=.15, echelle_sss=1); ab = mat_grain('grain-gris', '#656b6d', .16); car = S.matiere('mandrin', '#a98f6d', rug=.85, grain=.3)
    n = 1500; V, F, U = [], [], []; k = (R - r0) / (TAU * 34)   # spirale de papier : la tranche montre ses couches
    TH = (R - r0) / k
    for i in range(n * 3 + 1): t = TH * i / (n * 3); a = t; q = r0 + k * t; d = .35 * noise.noise(Vector((t * .13, 0, 2))) + .18 * noise.noise(Vector((t * 1.9, 5, 2))); V += [(-L / 2 + d, q * math.cos(a), q * math.sin(a)), (L / 2 + d, q * math.cos(a), q * math.sin(a))]
    F = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n * 3)]; o = S.objet('papier', V, F, pap, angle=60); m = o.modifiers.new('ep', 'SOLIDIFY'); m.thickness = S.mm(.38)
    c = S.tour('mandrin', S.arrondir([(r0 - 2, -L / 2 + .6), (r0 - .2, -L / 2 + .6), (r0 - .2, L / 2 - .6), (r0 - 2, L / 2 - .6), (r0 - 2, -L / 2 + .6)], .3, 3), car, 160); c.rotation_euler.y = math.pi / 2
    def cyl(u, v, h): a = v / R; q = R + .22 + h; return (u, q * math.cos(a), q * math.sin(a))
    pas = TAU * R / 6
    for i in range(6):
        for s in (-1, 1): fleur(s * 19.6, i * pas + .4 * s, cyl, ab, graine=i)
    for o in set(bpy.data.objects) - av: o.location.z += S.mm(R + .3)
    b = avant(); lo = 90
    def bande(u, v, h): c = abs(v / (lo / 2)); return (u, v, .25 + h + 5.5 * c ** 3 + .5 * noise.noise(Vector((u / 30, v / 30, 4))))
    W, G = [], []
    for i in range(41):
        for j in range(21): W.append(bande(-20 + 40 * j / 20, -lo / 2 + lo * i / 40, 0))
    G = [(i * 21 + j, i * 21 + j + 1, (i + 1) * 21 + j + 1, (i + 1) * 21 + j) for i in range(40) for j in range(20)]; o = S.objet('bande', W, G, pap); m = o.modifiers.new('ep', 'SOLIDIFY'); m.thickness = S.mm(.12); m.offset = 0
    for s in (-1, 1): fleur(0, s * 21.5, lambda u, v, h: bande(u, v, h + .1), ab)
    poser(b, 34, -84, 0, 62); return poser(av, x, y, z, rot)

if __name__ == '__main__':
    mo = S.arg('modele', 'disque'); S.debut(); co = S.arg('couleur')
    if mo == 'disque':
        bpy.context.scene.world.node_tree.nodes['Background'].inputs[1].default_value = 1; disque_sol(co or 'vert'); k = 1.24 if co == 'blanc' else 1; ciel(S.arg('rase', 2.6) * k, S.arg('bas', .05), S.arg('zenith', .55) * k); cadre(); verticale(R_SOL * 2 / .8, EP_SOL)
    elif mo in ('mousse', 'mousse-plateau'):
        if mo == 'mousse': mousse(co or 'noire', z=SUR_PLATEAU)   # à la hauteur du plateau : les deux images se superposent sans décalage
        else: plateau_velcro()
        S.lumieres(190); S._boite('arriere', (330, 420, 210), (0, 0, 20), 420, 300, 5.5, coul=(.97, .985, 1)); S._boite('chant', (-480, -330, 90), (0, 0, 14), 260, 420, 4.6)
        if S.arg('ombre', 1): S.sol(z=SUR_PLATEAU if mo == 'mousse' else 0)
        cadre(); S.photo(cible=(0, 0, 20), distance=1000, azimut=-22, hauteur=24, focale=178, f=40)
    else:
        V = {'abrasifs': 1, 'supports': 1, 'peaux': 1, 'rouleaux': 1, 'boite': 1, 'marguerites': 1}; assert mo in V, mo; k = dict(azimut=-22, hauteur=38, focale=140, f=40)
        if mo == 'abrasifs': pile_abrasifs(16, -38, 12); disque_abrasif(74, -14, 12.6, 0, 0, 9, velcro=True, galbe=.3); t = 270; k.update(cible=(16, 0, 10), distance=1200)
        elif mo == 'supports': plateau_velcro(-52, 22); support_vis(75, 74, 34); support_vis(50, 66, -46, rot=20); support_vis(35, 12, -78, rot=40); t = 250; k.update(cible=(-2, -4, 12), distance=1240)
        elif mo == 'peaux': c = bpy.context.scene.cycles; c.max_bounces = 20; c.diffuse_bounces = 18; c.transmission_bounces = 18; peau(-68, 24); peau(108, -34, 0, 30, 0, 0, retourne=True, graine=5); t = 370; k.update(cible=(20, -6, 8), distance=1640)
        elif mo == 'rouleaux': rouleau_abrasif('vert', -205, 10, 0, -55, graine=1); rouleau_abrasif('blanc', 0, -20, 0, -80, graine=2); rouleau_abrasif('noir', 205, 10, 0, -100, graine=3); t = 420; k.update(cible=(4, 0, 66), distance=2520, hauteur=14)
        elif mo == 'boite': boite_metal(-34, 10); t = 290; k.update(cible=(-4, 0, 50), distance=1420)
        else: marguerites(rot=-12); t = 190; k.update(cible=(8, -18, 34), distance=850, hauteur=20)
        S.lumieres(t); S.sol(); cadre(); S.photo(**k)
