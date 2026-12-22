"""Contenants : bidons 1, 5 et 30 L, cuve de 1 000 L, flacons de pâte, senteurs.
--modele bidon-1 | bidon-5 | bidon-30 | cuve-1000 | aquaplus | pates | senteurs
Les bidons sont soufflés : on les décrit par un champ de distance (volumes fondus entre eux), puis openvdb en tire la peau.
Repère d'un bidon : bouchon vers +X, poignée vers -X, grandes faces -Y et +Y, posé sur z = 0. Tout est en mm."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import studio as S, math, bpy, bmesh, random, numpy as np
from mathutils import Vector, Matrix, noise
from mathutils.bvhtree import BVHTree
mm = S.mm

# ---------- champ de distance ----------
class Champ:
    def __init__(s, lo, hi, pas):
        s.lo, s.pas = lo, pas; s.X, s.Y, s.Z = np.meshgrid(*[np.arange(a, b + pas, pas, dtype=np.float32) for a, b in zip(lo, hi)], indexing='ij', sparse=True)
    def plan(s, p, n):
        l = math.sqrt(sum(c * c for c in n)); n = [c / l for c in n]; return (s.X - p[0]) * n[0] + (s.Y - p[1]) * n[1] + (s.Z - p[2]) * n[2]
    def bloc(s, c, d, r):
        q = [np.abs(a - b) - (e - r) for a, b, e in zip((s.X, s.Y, s.Z), c, d)]; m = np.sqrt(np.maximum(q[0], 0) ** 2 + np.maximum(q[1], 0) ** 2 + np.maximum(q[2], 0) ** 2); return m + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - r
    def cylindre(s, cx, cy, z0, z1, r, a=1.5):
        u = np.sqrt((s.X - cx) ** 2 + (s.Y - cy) ** 2) - r + a; v = np.abs(s.Z - (z0 + z1) / 2) - (z1 - z0) / 2 + a
        return np.minimum(np.maximum(u, v), 0) + np.sqrt(np.maximum(u, 0) ** 2 + np.maximum(v, 0) ** 2) - a
    def corde(s, P, r, ey=1.0):
        """Boudin le long d'une ligne dans le plan y = 0 ; r : rayon par point ; ey : élargissement en Y."""
        D = None
        for (x0, z0, r0), (x1, z1, r1) in zip([(*p, q) for p, q in zip(P, r)], [(*p, q) for p, q in zip(P[1:], r[1:])]):
            dx, dz = x1 - x0, z1 - z0; t = np.clip(((s.X - x0) * dx + (s.Z - z0) * dz) / (dx * dx + dz * dz), 0, 1)
            e = np.sqrt((s.X - x0 - t * dx) ** 2 + (s.Z - z0 - t * dz) ** 2 + (s.Y / ey) ** 2) - (r0 + t * (r1 - r0)); D = e if D is None else np.minimum(D, e)
        return D
    def silhouette(s, dehors, trou, ep, arrondi):
        """Plaque épaisse découpée dans le plan y = 0 (contours en (x, z)), aux bords très arrondis : une poignée moulée."""
        def poly(P):
            D, sg = None, 1.0
            for (ax, az), (bx, bz) in zip(P, P[1:] + P[:1]):
                ex, ez = bx - ax, bz - az; wx, wz = s.X - ax, s.Z - az; t = np.clip((wx * ex + wz * ez) / max(ex * ex + ez * ez, 1e-9), 0, 1); d = (wx - ex * t) ** 2 + (wz - ez * t) ** 2; D = d if D is None else np.minimum(D, d)
                c1, c2, c3 = s.Z >= az, s.Z < bz, ex * wz > ez * wx; sg = sg * np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -1.0, 1.0)
            return sg * np.sqrt(D)
        d = fmax(poly(dehors), -poly(trou), 2); a, b = d + arrondi, np.abs(s.Y) - ep + arrondi; return np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2) + np.minimum(np.maximum(a, b), 0) - arrondi
    def peau(s, D, iso=0.0):
        import openvdb as vdb
        g = vdb.FloatGrid(4 * s.pas); g.copyFromArray(np.ascontiguousarray(np.clip(D, -4 * s.pas, 4 * s.pas).astype(np.float32))); g.transform = vdb.createLinearTransform(voxelSize=s.pas)
        P, Q = g.convertToQuads(iso); return P + np.array(s.lo), Q
def fmin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def fmax(a, b, k): return -fmin(-a, -b, k)
def rampe(v, a, b): t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def courbe(P, n=6):
    """Points intermédiaires d'une courbe douce (Catmull-Rom)."""
    Q = [P[0]] + list(P) + [P[-1]]; out = []
    for i in range(1, len(Q) - 2):
        for k in range(n):
            t = k / n; out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(Q[i - 1], Q[i], Q[i + 1], Q[i + 2])))
    return out + [tuple(P[-1])]
def maille(nom, P, Q, mat, retourne=False, lissage=2):
    me = bpy.data.meshes.new(nom); me.vertices.add(len(P)); me.vertices.foreach_set('co', (P / 1000).astype(np.float32).ravel()); Q = Q[:, ::-1] if retourne else Q
    me.loops.add(Q.size); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel()); me.polygons.add(len(Q)); me.polygons.foreach_set('loop_start', np.arange(0, Q.size, 4, dtype=np.int32)); me.update(calc_edges=True); me.validate()
    v = P[Q[:, 0]], P[Q[:, 1]], P[Q[:, 2]]; vol = float(np.einsum('ij,ij->i', np.cross(v[0], v[1]), v[2]).sum())
    if (vol < 0) != retourne: me.flip_normals()
    me.polygons.foreach_set('use_smooth', np.ones(len(Q), bool)); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o); me.materials.append(mat)
    if lissage: m = o.modifiers.new('l', 'SMOOTH'); m.factor = .5; m.iterations = lissage
    return o

# ---------- matières ----------
class N:
    """Petit raccourci pour écrire des nœuds."""
    def __init__(s, m): s.m = m; s.t = m.node_tree; s.n = s.t.nodes
    def m2(s, op, a, b=None, c=None):
        q = s.n.new('ShaderNodeMath'); q.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): q.inputs[i].default_value = v
            else: s.t.links.new(v, q.inputs[i])
        return q.outputs[0]
    def rampe(s, v, a, b, c=0., d=1.):
        q = s.n.new('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHSTEP'; s.t.links.new(v, q.inputs[0])
        for i, k in zip((1, 2, 3, 4), (a, b, c, d)):
            if isinstance(k, (int, float)): q.inputs[i].default_value = k
            else: s.t.links.new(k, q.inputs[i])
        return q.outputs[0]
    def bruit(s, co, ech, detail=3, dist=0):
        q = s.n.new('ShaderNodeTexNoise'); q.inputs['Scale'].default_value = ech; q.inputs['Detail'].default_value = detail; q.inputs['Distortion'].default_value = dist; s.t.links.new(co, q.inputs['Vector']); return q.outputs['Fac']
    def coul(s, f, a, b):
        q = s.n.new('ShaderNodeMix'); q.data_type = 'RGBA'; s.t.links.new(f, q.inputs[0]); q.inputs[6].default_value = (*a, 1); q.inputs[7].default_value = (*b, 1); return q.outputs[2]
    def bosse(s, h, dist, force=1, avant=None):
        q = s.n.new('ShaderNodeBump'); q.inputs['Distance'].default_value = mm(dist); q.inputs['Strength'].default_value = force; s.t.links.new(h, q.inputs['Height'])
        if avant is not None: s.t.links.new(avant, q.inputs['Normal'])
        return q.outputs[0]
def _relief_soufflage(k, g, joint=True, grain=.5):
    """Grain de moule très fin, ondulation lente de la paroi, ligne de joint dans le plan y = 0."""
    sep = k.n.new('ShaderNodeSeparateXYZ'); k.t.links.new(g.outputs['Object'], sep.inputs[0]); n = k.bosse(k.bruit(g.outputs['Object'], 900, 2), .035, grain); n = k.bosse(k.bruit(g.outputs['Object'], 26, 2), .55, .35, n)
    if joint: n = k.bosse(k.rampe(k.m2('ABSOLUTE', sep.outputs[1]), mm(.15), mm(.75), 1, 0), .35, 1, n)
    return n, sep
def pe_feuille(nom, niveau, liquide=(.74, .775, .79), air=(.90, .905, .90), t_liq=.62, t_air=.45, rug=.36, joint=True, bord=1.2):
    """Paroi laiteuse simple : une part de lumière rebondit, une part traverse. Sous le niveau, le liquide colle à la paroi : elle s'assombrit et laisse mieux passer."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; k = N(m); k.n.remove(k.n['Principled BSDF']); L = k.t.links.new; g = k.n.new('ShaderNodeTexCoord'); no, sep = _relief_soufflage(k, g, joint); ge = k.n.new('ShaderNodeNewGeometry')
    f = k.rampe(sep.outputs[2], mm(niveau - bord), mm(niveau + bord)); e = k.bruit(g.outputs['Object'], 9, 3); c = k.coul(f, liquide, air)
    # l'épaisseur varie : la paroi étirée des angles est plus mince, le pied et le col plus épais
    lw = k.n.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = .35; tr = k.m2('MULTIPLY', k.rampe(f, 0, 1, t_liq, t_air), k.rampe(e, .3, .7, .9, 1.08)); tr = k.m2('MULTIPLY', tr, k.rampe(lw.outputs['Facing'], .3, 1, 1, .6))
    d = k.n.new('ShaderNodeBsdfDiffuse'); t = k.n.new('ShaderNodeBsdfTranslucent'); L(c, d.inputs[0]); L(c, t.inputs[0]); L(no, d.inputs['Normal']); L(no, t.inputs['Normal'])
    a = k.n.new('ShaderNodeMixShader'); L(tr, a.inputs[0]); L(d.outputs[0], a.inputs[1]); L(t.outputs[0], a.inputs[2])
    gl = k.n.new('ShaderNodeBsdfAnisotropic'); gl.inputs['Roughness'].default_value = rug; L(k.rampe(e, .3, .7, rug - .06, rug + .06), gl.inputs['Roughness']); L(no, gl.inputs['Normal']); fr = k.n.new('ShaderNodeFresnel'); fr.inputs[0].default_value = 1.5; L(no, fr.inputs['Normal'])
    b = k.n.new('ShaderNodeMixShader'); L(k.m2('MULTIPLY', fr.outputs[0], k.m2('SUBTRACT', 1, ge.outputs['Backfacing'])), b.inputs[0]); L(a.outputs[0], b.inputs[1]); L(gl.outputs[0], b.inputs[2]); L(b.outputs[0], k.n['Material Output'].inputs[0]); return m
def pe_coque(nom, niveau, liquide=(.715, .735, .74), air=(.955, .96, .955), rug=.38, joint=True, bord=1.8, portee=2.6):
    """Vraie paroi de 1,3 mm : la lumière entre dans la masse et ressort de l'autre côté."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; k = N(m); b = k.n['Principled BSDF']; L = k.t.links.new; g = k.n.new('ShaderNodeTexCoord'); no, sep = _relief_soufflage(k, g, joint)
    f = k.rampe(sep.outputs[2], mm(niveau - bord), mm(niveau + bord)); e = k.bruit(g.outputs['Object'], 9, 3); L(k.coul(f, liquide, air), b.inputs['Base Color']); L(no, b.inputs['Normal']); L(k.rampe(e, .3, .7, rug - .06, rug + .06), b.inputs['Roughness'])
    b.subsurface_method = 'RANDOM_WALK'; b.inputs['Subsurface Weight'].default_value = 1; b.inputs['Subsurface Radius'].default_value = (1, 1, 1); b.inputs['Subsurface Scale'].default_value = mm(portee); b.inputs['IOR'].default_value = 1.5; return m

# ---------- étiquettes, bouchons ----------
def coller(corps, img, centre, l, h, sens=-1, axe='y', coin=4, seg=60, ep=.12, biais=0., rug=.34):
    """Étiquette posée sur une paroi (elle suit le galbe). centre = (position le long de la face, z) ; sens : côté -1 ou +1 ; axe : direction de la paroi."""
    dg = bpy.context.evaluated_depsgraph_get(); T = BVHTree.FromObject(corps, dg); V, F, U = [], [], []; nv = max(8, round(seg * h / l)); ca, sa = math.cos(math.radians(biais)), math.sin(math.radians(biais))
    for j in range(nv + 1):
        for i in range(seg + 1):
            x, y = i / seg * l, j / nv * h; dx = max(coin - x, x - (l - coin), 0); dy = max(coin - y, y - (h - coin), 0)
            if dx and dy and math.hypot(dx, dy) > coin: q = coin / math.hypot(dx, dy); x += (dx - dx * q) * (1 if x < l / 2 else -1); y += (dy - dy * q) * (1 if y < h / 2 else -1)
            U.append((x / l, y / h)); x -= l / 2; y -= h / 2; x, y = x * ca - y * sa, x * sa + y * ca; s = x * -sens if axe == 'y' else x * sens
            o, d = (((s + centre[0]), sens * 900, y + centre[1]), (0, -sens, 0)) if axe == 'y' else ((sens * 900, s + centre[0], y + centre[1]), (-sens, 0, 0)); p, n, _, _ = T.ray_cast(Vector([mm(c) for c in o]), Vector(d)); p = p * 1000 + n * (.12 + .10 * max(0, noise.noise(Vector((i / seg * 4, j / nv * 4, 3))))); V.append(tuple(p))
    for j in range(nv):
        for i in range(seg): a = j * (seg + 1) + i; F.append((a, a + 1, a + seg + 2, a + seg + 1))
    me = bpy.data.meshes.new('etiquette'); me.from_pydata([[mm(c) for c in v] for v in V], [], F); o = bpy.data.objects.new('etiquette', me); bpy.context.scene.collection.objects.link(o); me.materials.append(S.etiquette_mat(img, rug)); uv = me.uv_layers.new(name='uv')
    for p in me.polygons: p.use_smooth = True
    for q, lp in enumerate(me.loops): uv.data[q].uv = U[lp.vertex_index]
    m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = mm(ep); m.offset = 1; return o
def bouchon(r=23.5, h=26, stries=64, prof=.7, x=0, y=0, z=0, mat=None, seg=None, tourne=0, lobes=False):
    """Bouchon à vis noir, cannelé, avec sa bague d'inviolabilité retenue par de petits ponts."""
    mat = mat or S.pp_noir('bouchon'); seg = seg or stries * 16; rb = r + 1.9; O = []
    p = S.arrondir([(r - 6, 6), (r + .9, 6), (r + .9, 8), (r + .35, 9.5), (r - .2, h - 3), (r - 2.2, h - .4), (r - 5, h), (r - 6.5, h - .9), (4, h - .9), (2.6, h - .5), (0, h - .5)], [0, .5, .5, .5, 1.6, 1.4, .8, .6, .4, .5, 0], 5)
    def canne(a, q, zz):
        k = S_ramp(zz, 8, 10) * (1 - S_ramp(zz, h - 4.5, h - 2.2)) * (1 if q > r - 3 else 0); c = math.cos(a * stries); return q - prof * k * ((max(0, -c) ** .7) if not lobes else S_ramp(-c, .2, .7) * 1.6)
    O.append(S.tour('bouchon', p, mat, seg, onde=canne)); O.append(S.tour('bague', S.arrondir([(r - 3, .3), (rb, 0), (rb + .3, 1.6), (rb - .3, 4.9), (r - 3, 5.1)], [0, .5, .6, .6, 0], 4), mat, 256))
    for i in range(12): a = 2 * math.pi * (i + .3) / 12; b = S.boite('pont', 2.2, 1.6, 2.4, .3, mat, ((r + .1) * math.cos(a), (r + .1) * math.sin(a), 5.6), seg=2); b.rotation_euler.z = a + math.pi / 2; O.append(b)
    return poser(O, x, y, tourne, z)
def S_ramp(v, a, b): t = min(1, max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t)
def poser(O, x=0, y=0, rot=0, z=0):
    """Tourne (degrés) puis déplace un groupe d'objets autour de l'origine."""
    M = Matrix.Translation(Vector((mm(x), mm(y), mm(z)))) @ Matrix.Rotation(math.radians(rot), 4, 'Z'); bpy.context.view_layer.update()
    for o in O:
        if o.parent is None: o.matrix_world = M @ o.matrix_world
    return O

# ---------- bidons ----------
def _corps(c, L, W, ch, zb, ze, zc, av, lat, ar, joue=1.3, pied=15, r=3):
    """Prisme à angles coupés, épaule en pente. L, W : demi-longueur et demi-largeur ; ch : côté des pans coupés ; zb : haut du pied ; ze : épaule ; zc : base du col ;
    av, lat : retrait de l'épaule devant et sur les côtés à la hauteur zc ; ar = ((x, z), (x, z)) : pente sous la poignée."""
    j = joue * rampe(c.Z, zb + 1, zb + 4) * (1 - rampe(c.Z, ze - 4, ze - 1)); onde = .45 * np.sin(c.X / 31 + c.Z / 47) * np.sin(c.Z / 38 - c.X / 71) + .3 * np.sin(c.Z / 21 + c.Y / 26); galbe = onde + 1.6 * np.cos(np.clip((c.Z - (zb + ze) / 2) / (ze - zb), -.5, .5) * math.pi)
    X, Y = np.abs(c.X), np.abs(c.Y); D = fmax(X + j - L - onde, Y + j - W - galbe * np.cos(np.clip(c.X / (2 * L), -.5, .5) * math.pi), r); D = fmax(D, (X + Y + 1.4 * j - (L + W - ch)) / math.sqrt(2), r * 1.6)
    h = zc - ze; pl = lambda axe, d, i: (axe - d) * h / math.hypot(h, i) + (c.Z - ze) * i / math.hypot(h, i)
    D = fmax(D, pl(c.X, L, av), r); D = fmax(D, pl(Y, W, lat), r); D = fmax(D, pl((c.X + Y) / math.sqrt(2), (L + W - ch) / math.sqrt(2), (av + lat) / 1.35), r * 1.4)
    (x0, z0), (x1, z1) = ar; D = fmax(D, c.plan((x0, 0, z0), (z1 - z0, 0, x0 - x1)), r * 1.6); D = fmax(D, c.Z - zc, r)
    b = pied; D = fmax(D, -c.Z, 3); D = fmax(D, ((X - (L - b)) * zb - c.Z * b * 1.0) / math.hypot(zb, b), r); D = fmax(D, ((Y - (W - b)) * zb - c.Z * b) / math.hypot(zb, b), r); D = fmax(D, ((X + Y - (L + W - ch - b * 1.35)) * zb / 1.41 - c.Z * b) / math.hypot(zb, b), r * 1.4)
    creux = 5 * (1 - rampe(Y, W * .42, W * .62)) * rampe(X, L * .5, L * .8) + 5 * (1 - rampe(X, L * .5, L * .66)); return fmax(D, creux - c.Z, 4)
def _peau_bidon(nom, c, D, niveau, matiere, ep=1.35, **k):
    if matiere == 'coque':
        a = maille(nom, *c.peau(D), pe_coque('pe-' + nom, niveau, **k)); b = maille(nom + '-dedans', *c.peau(D, -ep), a.data.materials[0], retourne=True); bpy.ops.object.select_all(action='DESELECT'); a.select_set(True); b.select_set(True); bpy.context.view_layer.objects.active = a; bpy.ops.object.join(); return a
    return maille(nom, *c.peau(D), pe_feuille('pe-' + nom, niveau))
MAT = S.arg('matiere', 'coque')
def bidon_5(x=0, y=0, rot=0, etiq='contenants-aquabasic-5.png', matiere=None, niveau=206, face=-1, pas=1.0):
    """Bidon de 5 L, 170 x 138 x 286 mm, d'après la photo p23 : pans coupés, épaule en toit, poignée creuse dans l'axe, bouchon au bout."""
    c = Champ((-93, -76, -6), (93, 76, 300), pas); D = _corps(c, 85, 69, 26, 22, 193, 257, 9, 40, ((20, 252), (-77, 206)))
    dehors = S.arrondir([(40, 246), (30, 281), (14, 284), (-42, 284), (-63, 270), (-84, 209), (-84, 186), (10, 200)], [4, 8, 14, 16, 16, 10, 4, 4], 6, True); trou = S.arrondir([(4, 259), (-38, 260), (-52, 243), (-60, 219), (-46, 222), (-8, 243)], [8, 9, 9, 6, 7, 8], 6, True); H = c.silhouette(dehors, trou, 14.5, 9.5)
    D = fmin(D, H, 9); D = fmin(D, c.cylindre(51, 0, 240, 268, 24.6), 5); o = _peau_bidon('bidon-5', c, D, niveau, matiere or MAT); O = [o]
    if etiq: O.append(coller(o, etiq, (0, 108), 120, 133, face, biais=.35))
    O += bouchon(24, 27, 64, .75, 51, 0, 260, tourne=11); return poser(O, x, y, rot)
def bidon_1(x=0, y=0, rot=0, etiq='contenants-aquabasic-1.png', matiere=None, niveau=93, face=1, pas=.7):
    """Bidon de 1 L, 128 x 78 x 146 mm, d'après la photo p23 : bouchon à un bout, poignée en triangle à l'autre."""
    c = Champ((-70, -45, -5), (70, 45, 156), pas); X, Y, Z = c.X, c.Y, c.Z; D = fmax(np.abs(X) - 64, np.abs(Y) - 39 - 1.0 * np.cos(np.clip((Z - 45) / 110, -.5, .5) * 3.14), 9)
    X1 = np.abs(X); o1 = .35 * np.sin(X / 23 + Z / 31) * np.sin(Z / 27 - X / 47); prof = S.arrondir([(64, 0), (64, 97), (0, 97), (-26, 60), (-64, 60), (-64, 0)], [0, 0, 9, 7, 3, 0], 5, True); D = c.silhouette(prof, [(200, 0), (201, 0), (201, 1)], 39, 4.5) - o1 - .8 * np.cos(np.clip((Z - 40) / 90, -.5, .5) * 3.14) * np.cos(np.clip(X / 128, -.5, .5) * 3.14)
    D = fmax(D, (X1 + np.abs(Y) - (64 + 39 - 11)) / 1.414, 5); D = fmax(D, ((X1 - 58) * 10 - Z * 6) / 11.7, 4); D = fmax(D, ((np.abs(Y) - 33) * 10 - Z * 6) / 11.7, 4)
    col = c.silhouette(S.arrondir([(64.4, 80), (64.4, 108), (59, 114), (8, 114), (4, 109), (2, 84)], [0, 3, 4, 4, 5, 0], 4, True), [(200, 0), (201, 0), (201, 1)], 34, 12); D = fmin(D, col, 7)
    dehors = S.arrondir([(12, 90), (8, 117), (-2, 137), (-31, 137), (-62, 84), (-63, 50), (0, 50)], [2, 8, 9, 10, 9, 3, 3], 6, True); trou = S.arrondir([(-5, 116), (-11, 124.5), (-24, 124.5), (-49, 81), (-45, 75), (-26, 75), (-4, 100)], [4, 5, 6, 4, 3, 6, 6], 5, True)
    D = fmin(D, c.silhouette(dehors, trou, 11, 7), 7); D = fmin(D, c.cylindre(34, 0, 100, 121, 21.5), 4)
    creux = 3 * (1 - rampe(np.abs(X), 34, 46)); D = fmax(D, creux - Z, 3); o = _peau_bidon('bidon-1', c, D, niveau, matiere or MAT); O = [o]
    if etiq: O.append(coller(o, etiq, (0, 33), 104, 46, face, coin=3, biais=-.3))
    O += bouchon(21.5, 25, 90, .35, 34, 0, 114, tourne=5); return poser(O, x, y, rot)

def bidon_30(x=0, y=0, rot=0, etiq='contenants-aquabasic-30.png', matiere=None, niveau=338, face=-1, pas=1.6):
    """Bidon empilable de 30 L, 360 x 260 x 409 mm : poignée noyée dans le dessus, bouchon DIN 61 sur une marche, nervures aux angles, bas évidé."""
    c = Champ((-190, -142, -6), (190, 142, 420), pas); X, Y, Z = c.X, c.Y, c.Z; L, W = 180, 130; v = np.clip((Z - 190) / 360, -.5, .5) * math.pi; b = 3.2 * np.cos(v)
    nerv = sum(np.exp(-((np.abs(X) - q) / 4.2) ** 2) for q in (112, 127, 142)) * rampe(Z, 46, 74) * (1 - rampe(Z, 318, 345)) * rampe(np.abs(Y), 90, 110)
    qx = np.abs(X) - L - b * .4 * np.cos(np.clip(Y / 260, -.5, .5) * math.pi) + 44; qy = np.abs(Y) - W - b * np.cos(np.clip(X / 360, -.5, .5) * math.pi) + 2.6 * nerv + 44; D = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - 44
    D = fmax(D, Z - 386 - 3 * np.cos(np.clip(X / 360, -.5, .5) * math.pi), 46); D = fmax(D, -Z, 26); D = fmax(D, c.plan((180, 0, 58), (74, 0, -40)), 24); D = fmax(D, c.plan((-180, 0, 58), (-74, 0, -40)), 24)
    marche = fmax(96 - X, c.plan((180, 0, 358), (16, 0, -96)) , 16); D = fmax(D, -marche, 20)
    val = fmax(np.abs(Y) - 54, 348 - Z, 22); val = fmax(val, np.abs(X + 14) - 116, 26); D = fmax(D, -val, 16)
    P = courbe([(112, 350), (98, 376), (74, 392), (30, 395), (-60, 395), (-104, 390), (-124, 372), (-136, 346)], 5); D = fmin(D, c.corde(P, [13.5] * len(P), 1.25), 12); D = fmin(D, c.cylindre(138, 0, 340, 380, 28.5), 6)
    creux = 7 * (1 - rampe(np.abs(X), 70, 96)); D = fmax(D, creux - Z, 8); o = _peau_bidon('bidon-30', c, D, niveau, matiere or MAT); O = [o]
    if etiq: O.append(coller(o, etiq, (-6 if face < 0 else 6, 188), 180, 198, face, coin=6, biais=.3))
    O += bouchon(31, 34, 12, 3, 138, 0, 368, tourne=11, lobes=True, seg=600); return poser(O, x, y, rot)

# ---------- flacons de pâte ----------
def pe_opaque(nom, coul='#eeeeea', rug=.42, joint=True, sss=.3):
    """PEHD teinté dans la masse, avec grain de moule et ligne de joint."""
    m = S.matiere(nom, coul, rug=rug, sss=sss, rayon=(1, .95, .86), echelle_sss=4, vari=.07); k = N(m); g = next(n for n in k.n if n.type == 'TEX_COORD'); no, _ = _relief_soufflage(k, g, joint); k.t.links.new(no, k.n['Principled BSDF'].inputs['Normal']); return m
def _une(nom, fab, *a, **k): return bpy.data.materials.get(nom) or fab(nom, *a, **k)
def flacon(contenance, sorte, x=0, y=0, rot=0, z=0):
    """Flacon rond à bouchon tirette, 125 ml ou 1 000 ml. sorte : 'tres-abrasive', 'abrasive', 'finition'."""
    R, H, rc = (22.5, 97, 9.5) if contenance == 125 else (41, 206, 13.5); q = R / 41; corps = _une('pe-pate', pe_opaque); noir = _une('noir-pate', S.pp_noir); O = []; u = math.sqrt(q)
    zb, zh = H * .105, H * .80; anneaux = [(R - .9 * u, zh + (2 + 5 * i) * u) if j else (R, zh + (4.4 + 5 * i) * u) for i in range(3) for j in (1, 0)]
    prof = [(0, 5 * q), (R * .72, 5 * q), (R * .8, 0), (R - 3 * u, 0), (R - 1.2 * u, 3 * u), (R - 1.2 * u, zb - 2 * u), (R, zb), (R, zh - 3 * u), *anneaux, (R, zh + 17 * u), (R * .9, H * .925), (R * .5, H * .985), (rc + 1.2, H), (rc, H + 1), (rc, H + 5), (0, H + 5)]
    O.append(S.tour('flacon', S.arrondir(prof, [0, 3 * q, 1.5, 2.5 * u, 1.5, 1, 1, 1] + [1.0 * u] * 6 + [3 * u, 14 * q, 12 * q, 3, 1, 1, 0], 6), corps, 256))
    # bouchon en deux pièces : socle strié, puis tirette
    b = rc + 2.4; h = 17 * u; zc = H + 1.2; st = 60 if contenance > 200 else 44
    O.append(S.tour('socle', S.arrondir([(b - 2, zc), (b, zc), (b - .3, zc + h), (b - 1.8, zc + h + 1.6), (rc * .72, zc + h + 3.4 * u), (rc * .62, zc + h + 9 * u), (0, zc + h + 9 * u)], [0, .5, .8, 1.2, 1.6, .8, 0], 4), noir, st * 14, onde=lambda a, r, zz: r - (.55 * max(0, -math.cos(a * st)) ** .6 * S_ramp(zz, zc + .8, zc + 2) * (1 - S_ramp(zz, zc + h - 1.5, zc + h + .3)) if r > b - 1.2 else 0)))
    e = 4.2 * u; zt = zc + h + 5.5 * u + e * .3; t = rc * .82; O.append(S.tour('tirette', S.arrondir([(rc * .66, zt), (t, zt), (t, zt + 3 * u), (t * .72, zt + 5 * u), (t * .66, zt + 13 * u), (t * .92, zt + 16.5 * u), (t * .86, zt + 18.5 * u), (t * .34, zt + 19 * u), (t * .28, zt + 16 * u), (0, zt + 16 * u)], [0, .8, 1, 2 * u, 3 * u, 1.2, 1, .7, .5, 0], 5), noir, 128))
    lz, lh = (118, 72) if contenance == 125 else (200, 130); deg = math.degrees(lz * (R * 2 * math.pi - 5) / (R * 2 * math.pi - 5) / R); z0 = zb + (zh - 3 * u - zb - lh) / 2 if zh - zb > lh else zb + 1.5; O.append(S.etiquette_cylindre('etiquette', R, R, z0, z0 + min(lh, zh - 5 * u - zb), min(deg, 352), f'contenants-pate-{sorte}-{contenance}.png', centre_deg=-103, dep=.12, plis=.12, coin=2.5, seg=160)); return poser(O, x, y, rot, z)
# ---------- senteurs ----------
def laisse_passer(m, coul):
    """Les rayons d'ombre traversent la matière : sans caustiques, un liquide clair rendrait noir tout ce qu'il contient."""
    k = N(m); L = k.t.links.new; lp = k.n.new('ShaderNodeLightPath'); t = k.n.new('ShaderNodeBsdfTransparent'); t.inputs[0].default_value = S.hexa(coul); x = k.n.new('ShaderNodeMixShader'); L(k.m2('MAXIMUM', lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']), x.inputs[0]); L(k.n['Principled BSDF'].outputs[0], x.inputs[1]); L(t.outputs[0], x.inputs[2]); L(x.outputs[0], k.n['Material Output'].inputs[0]); return m
def senteurs(x=0, y=0, rot=0):
    """Bloc, gel, flacon à mèche, boîte de cubes. Aucune marque, seulement les noms du catalogue."""
    O = []; blanc = pe_opaque('pe-senteur', '#ecece8', .36, joint=False)
    # boîte de cubes : pot rond à couvercle vissé
    G = [S.tour('pot', S.arrondir([(0, 4), (52, 4), (55, 0), (59, 0), (61, 3), (62, 108), (58, 113), (0, 113)], [0, 3, 2, 2, 2, 5, 2, 0], 5), blanc, 256), S.tour('couvercle', S.arrondir([(60, 104), (65, 104), (64.6, 121), (62.5, 123.5), (57, 123.5), (55.5, 121.8), (0, 121.8)], [0, .8, 1.5, 1.4, .8, .8, 0], 5), blanc, 1440, onde=lambda a, r, z: r - (.7 * max(0, -math.cos(a * 90)) ** .6 * S_ramp(z, 105, 107) * (1 - S_ramp(z, 118, 120.5)) if r > 62 else 0)), S.etiquette_cylindre('etiquette', 61.4, 61.9, 12, 96, 305, 'contenants-cubes.png', centre_deg=-90 - 14, dep=.35, coin=3, seg=180)]; O += poser(G, -58, 54, 0)
    def cube(nom, l, p, h, r, coul, px, py, pz, rz, bx=0, nb=26):
        """Pastille pressée : grain de poudre compactée, arêtes usées."""
        m = _une('presse-' + coul, lambda n, c: S.matiere(n, c, rug=.72, sss=.35, rayon=(1, 1, 1), echelle_sss=5, vari=.1, grain=.9, grain_taille=.8), coul); o = S.boite(nom, l, p, h, r, None, (px, py, pz), 4); bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier='b'); q = o.modifiers.new('s', 'SUBSURF'); q.subdivision_type = 'SIMPLE'; q.levels = q.render_levels = 4
        t = bpy.data.textures.new('g', 'CLOUDS'); t.noise_scale = mm(7); t.noise_depth = 4; d = o.modifiers.new('d', 'DISPLACE'); d.texture = t; d.strength = mm(1.1); d.mid_level = .5; d.texture_coords = 'GLOBAL'; o.data.materials.append(m); o.rotation_euler = (math.radians(bx), 0, math.radians(rz)); return o
    O += [cube('cube', 30, 30, 20, 3.5, '#c9dbe4', -26, -58, 10, 14), cube('cube', 30, 30, 20, 3.5, '#c9dbe4', 10, -46, 10, -19), cube('cube', 30, 30, 20, 3.5, '#c9dbe4', -10, -53, 30.2, 38)]
    # blocs parfumés : deux savonnettes pressées, l'une contre l'autre
    O += [cube('bloc', 58, 40, 20, 6, '#e3dc9a', -104, -58, 10, -12), cube('bloc', 58, 40, 20, 6, '#e3dc9a', -106, -54, 30, 7)]
    # gel : socle, gel teinté, cône ajouré relevé
    gel = S.matiere('gel', '#a79ac6', rug=.16, sss=.9, rayon=(.9, .8, 1), echelle_sss=9, vari=.05); G = [S.tour('socle-gel', S.arrondir([(0, 0), (33, 0), (35, 3), (33, 24), (30.5, 26), (29, 24), (0, 22)], [0, 2, 2, 1.5, 1, 1, 0], 5), blanc, 192), S.tour('gel', S.arrondir([(24.5, 20), (23.5, 44), (17, 72), (12, 78), (0, 79)], [0, 6, 6, 4, 0], 5), gel, 160, onde=lambda a, r, z: r + .5 * math.sin(a * 3 + z / 9) + .3 * math.sin(a * 8 - z / 5))]
    cone = S.tour('cone', S.arrondir([(30, 44), (32, 44), (31.4, 52), (19.5, 104), (15, 110), (0, 111)], [0, .8, 2, 7, 5, 0], 6), blanc, 192)
    b = bmesh.new(); b.from_mesh(cone.data)
    fs = [f for f in b.faces if mm(57) < f.calc_center_median().z < mm(97) and (math.degrees(math.atan2(f.calc_center_median().y, f.calc_center_median().x)) % 30) < 15]; bmesh.ops.delete(b, geom=fs, context='FACES'); b.to_mesh(cone.data); b.free(); q = cone.modifiers.new('e', 'SOLIDIFY'); q.thickness = mm(1.6); q.offset = -1; G.append(cone); O += poser(G, 58, 6, 0)
    # flacon à mèche : liquide jaune pâle dans un plastique clair, mèche de feutre tirée hors du col
    clair = laisse_passer(S.matiere('pet', '#ffffff', rug=.05, transl=1, ior=1.5, vari=.02), '#f6f6f6'); liq = laisse_passer(S.matiere('liquide', '#f6eaa0', rug=0, transl=1, ior=1.34, vari=0), '#f4e8a6'); feutre = S.matiere('meche', '#e9e6da', rug=.95, sss=.3, vari=0, grain=1, grain_taille=1.4)
    ov = lambda a, r, z: r * (1 / math.sqrt((math.cos(a)) ** 2 + (math.sin(a) / .72) ** 2) if z < 84 else 1); H = [(0, 3), (22, 3), (24, 0), (28, 0), (31, 4), (31, 58), (26, 72), (11, 80), (10, 84), (10, 92)]
    G = [S.tour('flacon-meche', S.arrondir(H + [(8.6, 92), (8.6, 81), (24.6, 70), (29.4, 57), (29.4, 5), (22, 4.4), (0, 4.4)], [0, 2, 2, 2, 4, 9, 8, 3, 1, .3, .3, 3, 7, 8, 4, 2, 0], 5), clair, 192, onde=ov), S.tour('liquide', S.arrondir([(0, 4.5), (22, 4.5), (29.3, 5.2), (29.3, 52), (0, 52)], [0, 1, 4, .4, 0], 5), liq, 192, onde=ov), S.tour('col', S.arrondir([(10.4, 80), (14.5, 80), (14, 95), (12, 97.5), (7, 97.5), (6.4, 95), (0, 95)], [0, .8, 1.4, 1.2, .8, .6, 0], 5), blanc, 600, onde=lambda a, r, z: r - (.4 * max(0, -math.cos(a * 40)) if r > 13 and z < 93 else 0))]
    G.append(S.tour('meche', S.arrondir([(0, 8), (5.6, 8), (5.8, 124), (4.2, 128), (0, 128.6)], [0, 1, 2, 2, 0], 5), feutre, 64, onde=lambda a, r, z: r * (1 + .03 * math.sin(a * 5 + z / 6)))); O += poser(G, 126, -12, 16)
    bpy.context.view_layer.update(); return poser(O, x, y, rot)

# ---------- cuve de 1 000 L ----------
def galva(nom='galva', coul=(.60, .612, .615), rug=.37, fleur=.05, echelle=9):
    """Acier galvanisé : gris clair, cristaux de zinc à peine visibles, brillance inégale."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; k = N(m); b = k.n['Principled BSDF']; L = k.t.links.new; g = k.n.new('ShaderNodeTexCoord'); b.inputs['Metallic'].default_value = 1
    v = k.n.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = 1000 / echelle; v.inputs['Randomness'].default_value = 1; L(g.outputs['Object'], v.inputs['Vector']); sv = k.n.new('ShaderNodeSeparateColor'); L(v.outputs['Color'], sv.inputs[0]); lent = k.bruit(g.outputs['Object'], 7, 5, .6)
    f = k.m2('ADD', k.m2('MULTIPLY', sv.outputs[0], fleur * 4), k.m2('MULTIPLY', lent, .8)); L(k.coul(f, [c * .84 for c in coul], [min(1, c * 1.16) for c in coul]), b.inputs['Base Color'])
    L(k.m2('ADD', k.rampe(lent, .3, .7, rug - .09, rug + .1), k.m2('MULTIPLY', sv.outputs[1], fleur)), b.inputs['Roughness']); L(k.bosse(k.bruit(g.outputs['Object'], 420, 3), .05, .35, k.bosse(k.bruit(g.outputs['Object'], 32, 3), .5, .3)), b.inputs['Normal']); return m
def plastique(nom, coul, rug=.36): return S.matiere(nom, coul, rug=rug, sss=.12, echelle_sss=2, grain=.3, vari=.08)
def rect_rond(hx, hy, r, pas=6.0):
    """Contour d'un rectangle à coins ronds : [(x, y, nx, ny)], sens direct, départ au milieu de la face -Y."""
    out = []
    def seg(a, b, n):
        l = math.dist(a, b); q = max(1, round(l / pas)); out.extend((a[0] + (b[0] - a[0]) * i / q, a[1] + (b[1] - a[1]) * i / q, *n) for i in range(q))
    def arc(cx, cy, a0):
        q = max(6, round(r * math.pi / 2 / pas)); out.extend((cx + r * math.cos(math.radians(a0 + 90 * i / q)), cy + r * math.sin(math.radians(a0 + 90 * i / q)), math.cos(math.radians(a0 + 90 * i / q)), math.sin(math.radians(a0 + 90 * i / q))) for i in range(q))
    seg((0, -hy), (hx - r, -hy), (0, -1)); arc(hx - r, -hy + r, -90); seg((hx, -hy + r), (hx, hy - r), (1, 0)); arc(hx - r, hy - r, 0); seg((hx - r, hy), (-hx + r, hy), (0, 1)); arc(-hx + r, hy - r, 90); seg((-hx, hy - r), (-hx, -hy + r), (-1, 0)); arc(-hx + r, -hy + r, 180); seg((-hx + r, -hy), (0, -hy), (0, -1)); return out
def loft(nom, profil, hx, hy, r, mat, pas=6.0, onde=None, angle=35):
    """Profil [(décalage vers l'extérieur, z)] promené le long d'un rectangle rond. onde(x, y, d, z) -> (d, z)."""
    C = rect_rond(hx, hy, r, pas); V, F = [], []; P = len(profil); n = len(C)
    for x, y, nx, ny in C:
        for d, z in profil:
            if onde: d, z = onde(x, y, d, z)
            V.append((x + nx * d, y + ny * d, z))
    for i in range(n):
        for j in range(P - 1): a, b = i * P + j, ((i + 1) % n) * P + j; F.append((a, b, b + 1, a + 1))
    return S.objet(nom, V, F, mat, angle=angle)
def tube_soude(nom, P, r, mat, pinces=(), ferme=False, seg=18, ecrase=.42, demi=17, vers=1):
    """Tube d'acier écrasé à chaque croisement soudé. P : [(x, y, z, nx, ny, nz)], n = côté extérieur ; pinces : points des croisements ; vers : le tube se rapproche (+1) ou s'éloigne (-1) de l'extérieur."""
    V, F = [], []; n = len(P); pin = [Vector(q) for q in pinces]
    for i, p in enumerate(P):
        c = Vector(p[:3]); a, b = P[(i - 1) % n] if ferme or i else P[0], P[(i + 1) % n] if ferme or i < n - 1 else P[-1]; t = (Vector(b[:3]) - Vector(a[:3])).normalized(); e = Vector(p[3:]); e = (e - t * e.dot(t)).normalized(); l = t.cross(e)
        k = 0
        for q in pin:
            d = (c - q).length
            if d < demi * 2: k = max(k, 1 - S_ramp(d, demi * .35, demi * 1.5))
        c = c + e * (vers * r * ecrase * .9 * k)
        for j in range(seg): w = 2 * math.pi * j / seg; V.append(tuple(c + l * (r * (1 + .28 * k) * math.cos(w)) + e * (r * (1 - ecrase * k) * math.sin(w))))
    for i in range(n if ferme else n - 1):
        for j in range(seg): a, b = i * seg, ((i + 1) % n) * seg; F.append((a + j, b + j, b + (j + 1) % seg, a + (j + 1) % seg))
    if not ferme: F += [tuple(range(seg)), tuple(range((n - 1) * seg, n * seg))]
    return S.objet(nom, V, F, mat, angle=50)
def tole(nom, l, h, f, mat, pas=3.0, ep=1.2):
    """Tôle verticale (plan XZ) de relief f(x, z) en mm vers -Y, d'épaisseur ep."""
    nx, nz = round(l / pas), round(h / pas); V = [(l * (i / nx - .5), -f(l * (i / nx - .5), h * (j / nz - .5)), h * (j / nz - .5)) for j in range(nz + 1) for i in range(nx + 1)]; F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(nz) for i in range(nx)]
    o = S.objet(nom, V, F, mat, angle=50); m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = mm(ep); m.offset = 0; return o
def cuve_1000(x=0, y=0, rot=0, etiq='contenants-aquabasic-1000.png', matiere=None, niveau=985, pas=5.0):
    """Cuve GRV de 1 000 L, 1 000 x 1 200 x 1 160 mm, d'après la photo p93 : face avec vanne et plaque vers -Y."""
    O = []; acier = galva(); fonce = galva('galva-pied', (.52, .53, .535), .42, .06, 14); noir = S.pp_noir('noir-vanne'); rouge = plastique('rouge', '#b5301f', .34)
    Zr = (295, 494, 685, 918); Vx = (-367, -201, 197, 358); Vy = (-505, -338, -170, 0, 170, 338, 505); R = 95; HX, HY = 491, 591; Zb, Zh = 132, 1142
    # outre : panneaux gonflés entre les montants, angles ronds, dessus bombé avec deux gorges pour les barres, niche de la vanne
    c = Champ((-480, -590, 120), (480, 590, 1135), pas); X, Y, Z = c.X, c.Y, c.Z; hx, hy, z0, z1 = 460, 562, 126, 1078; r = 88
    gx = sum(np.exp(-((X - v) / 20) ** 2) for v in Vx); gy = sum(np.exp(-((Y - v) / 20) ** 2) for v in Vy); vz = np.clip((Z - 610) / 480, -1, 1); bomb = 12 * (1 - vz ** 2)
    fx = np.abs(X) - hx - bomb * .7 + 7 * gy; fy = np.abs(Y) - hy - bomb * .6 + 7 * gx; q0, q1 = fx + r, fy + r; D = np.sqrt(np.maximum(q0, 0) ** 2 + np.maximum(q1, 0) ** 2) + np.minimum(np.maximum(q0, q1), 0) - r
    dessus = Z - z1 - 10 * np.cos(np.clip(X / 960, -.5, .5) * math.pi) * np.cos(np.clip(Y / 1160, -.5, .5) * math.pi) + 16 * (np.exp(-((Y - 205) / 34) ** 2) + np.exp(-((Y + 205) / 34) ** 2)); D = fmax(D, dessus, 95); D = fmax(D, z0 - Z, 48)
    niche = np.sqrt(np.maximum(np.abs(X) - 14, 0) ** 2 + np.maximum(150 - Z, Z - 168) * np.abs(np.maximum(150 - Z, Z - 168)) * (np.maximum(150 - Z, Z - 168) > 0)) - 104; niche = fmax(niche, Y + 478, 24); D = fmax(D, -niche, 26)
    D = fmin(D, c.cylindre(0, 0, 1060, 1102, 82, 4), 14); outre = _peau_bidon('cuve', c, D, niveau, matiere or MAT, ep=2.6, joint=False, bord=5, liquide=(.755, .782, .776), air=(.955, .96, .955), rug=.42, portee=3.2); O.append(outre)
    # cage
    pin = {}
    for i, z in enumerate(Zr):
        P = [(a, b, z, nx, ny, 0) for a, b, nx, ny in rect_rond(HX, HY, R)]; coupe = i == 2
        if coupe: P = [p for p in P if not (p[1] < 0 and p[4] < -.9 and -362 < p[0] < 192)]
        cr = [(v, s * HY, z) for v in Vx for s in (-1, 1)] + [(s * HX, v, z) for v in Vy for s in (-1, 1)]; O.append(tube_soude('ceinture', P, 9, acier, cr, not coupe, ecrase=.22, vers=-1))
    rnd = random.Random(4)
    for a, b, nx, ny in [(v, -HY, 0, -1) for v in Vx] + [(v, HY, 0, 1) for v in Vx] + [(-HX, v, -1, 0) for v in Vy] + [(HX, v, 1, 0) for v in Vy]:
        e = 15.5; P = []; dx = rnd.uniform(-1.2, 1.2)
        for j in range(256): z = 128 + (1136 - 128) * j / 255; f = e - 5 * S_ramp(z, 1085, 1125); w = .8 * math.sin(z / 170 + a + b); P.append((a - nx * f + abs(ny) * (dx + w), b - ny * f + abs(nx) * (dx + w), z, nx, ny, 0))
        O.append(tube_soude('montant', P, 8.6, acier, [(a - nx * e, b - ny * e, z) for z in (*Zr, 1128, 134)], ecrase=.5, demi=20))
    O.append(tube_soude('cadre', [(a, b, Zh + 1.5 * math.sin(a / 210 + b / 330), nx, ny, 0) for a, b, nx, ny in rect_rond(HX - 1, HY - 1, R + 6)], 14, acier, [], True, seg=24))
    for s in (-1, 1):
        P = [(a, s * 205, 1097 + 22 * S_ramp(abs(a), 380, 470), 0, 0, 1) for a in np.linspace(-HX + 4, HX - 4, 160)]; O.append(tube_soude('barre', P, 9.5, acier, [(-HX + 4, s * 205, 1119), (HX - 4, s * 205, 1119)], ecrase=.6, demi=30))
        for t in (-1, 1): o = S.tour('ecrou', S.arrondir([(0, 0), (9, 0), (9, 7), (5, 7.5), (0, 7.5)], .8, 3), acier, 6, angle=25); o.location = (mm(t * (HX - 22)), mm(s * 205), mm(1126)); O.append(o)
    # bac du fond : bord relevé, entonnoir sous la vanne
    def chute(a, b, d, z): k = (1 - S_ramp(abs(a), 48, 128)) if b < -500 else 0; return d + 10 * k, z - 88 * k * S_ramp(z, 100, 125) - 10 * k
    O.append(loft('bac', S.arrondir([(-330, 112), (-26, 112), (-14, 116), (-9, 146), (-4, 152), (6, 150), (8, 140), (6, 121), (4, 120), (5, 139), (1, 147)], [0, 8, 8, 5, 3, 3, 3, 1, 1, 2, 0], 4), HX, HY, R, acier, 4, onde=chute)); O.append(tube_soude('lisse', [(a, b, 128 - (98 * (1 - S_ramp(abs(a), 48, 128)) if b < 0 and ny < -.9 else 0), nx, ny, 0) for a, b, nx, ny in rect_rond(HX - 4, HY - 4, R, 4)], 10, acier, [], True))
    O.append(S.boite('fond', 900, 1090, 6, 2, fonce, (0, 0, 118)))
    # pieds en tôle nervurée et semelle
    def cote(a, b, d, z): w = abs(math.sin((a if abs(b) > abs(a) else b) / 13.5)) ** 6; return d - 3.2 * w * S_ramp(z, 12, 26) * (1 - S_ramp(z, 88, 100)), z
    for sx in (-1, 1):
        for sy in (-1, 0, 1):
            h2 = (84, 84) if sy else (56, 80); o = loft('pied', S.arrondir([(-60, 4), (-14, 4), (-4, 10), (0, 22), (0, 92), (-5, 104), (-14, 112), (-70, 113)], [0, 5, 6, 4, 6, 5, 4, 0], 4), *h2, 34, fonce, 3, onde=cote); px, py = sx * (HX + 4 - h2[0]), sy * (HY + 4 - h2[1]); o.location = (mm(px), mm(py), 0); O.append(o)
            if sy:
                t = S.tour('trou', [(0, 0), (12, 0), (13.5, 1.4), (15, 1.6), (16, .6)], S.pp_noir('trou'), 48); t.rotation_euler = (math.radians(90), 0, 0) if sy < 0 else (math.radians(-90), 0, 0); t.location = (mm(px + sx * 26), mm(py + sy * 84.2), mm(50)); O.append(t)
    O.append(tube_soude('semelle', [(a, b, 13 + 5 * math.sin(a / 90) * math.sin(b / 120), nx, ny, 0) for a, b, nx, ny in rect_rond(HX - 14, HY - 14, 60)], 10, acier, [], True))
    # plaque : tôle galvanisée légèrement ondulée, deux glissières embouties en haut à gauche, bords pliés
    lp, hp = 580, 418
    def relief(a, z):
        bd = min(lp / 2 - abs(a), hp / 2 - abs(z)); v = 1.3 * noise.noise(Vector((a / 190, z / 170, 2))) - 3.5 * (1 - S_ramp(bd, 1, 9)) - 1.2 * (S_ramp(bd, 14, 17) - S_ramp(bd, 19, 22))
        for zz, a0, a1 in ((170, -262, -70), (146, -262, -70)): d = math.hypot(max(a0 - a, a - a1, 0), max(abs(z - zz) - 2, 0)); v += 3.4 * (1 - S_ramp(d, 1, 6))
        return v
    pl = tole('plaque', lp, hp, relief, galva('galva-plaque', (.54, .553, .556), .36, .075, 6)); pl.location = (mm(-85), mm(-HY - 13), mm(706)); O.append(pl)
    if etiq: O.append(coller_monde(pl, etiq, (-85, 684), 400, 283, coin=6, biais=-.25))
    # bouchon du dessus et vanne
    O += bouchon(84, 46, 16, 3.2, 0, 0, 1096, mat=rouge, seg=720, tourne=8, lobes=True)
    def axe_y(o, a, z, yy): o.rotation_euler = (math.radians(90), 0, 0); o.location = (mm(a), mm(yy), mm(z)); O.append(o)
    zv = 158; axe_y(S.tour('bride', S.arrondir([(20, 0), (70, 0), (70, 18), (58, 22), (50, 30), (20, 30)], 3, 4), noir, 96, onde=lambda a, q, z: q - (2.5 * max(0, math.cos(a * 12)) if q > 66 else 0)), 0, zv, -462)
    axe_y(S.tour('corps-vanne', S.arrondir([(0, 0), (33, 0), (33, 26), (41, 32), (41, 66), (34, 72), (34, 96), (0, 96)], 4, 4), noir, 96), 0, zv, -480); axe_y(S.tour('ecrou-vanne', S.arrondir([(30, 0), (44, 0), (46, 4), (46, 26), (43, 30), (31, 30), (30, 22), (0, 22)], [0, 2, 2, 2, 2, 1.5, 1, 0], 4), noir, 480, onde=lambda a, q, z: q - (1.8 * max(0, math.cos(a * 24)) ** .6 if q > 42 else 0)), 0, zv, -556)
    axe_y(S.tour('opercule-vanne', S.arrondir([(29.5, 20), (29.5, 26), (27, 27.5), (22, 27.5), (20, 25.5), (0, 25.5)], .8, 4), rouge, 96), 0, zv, -556)
    t = S.tour('tige', S.arrondir([(0, 0), (17, 0), (17, 16), (13, 20), (0, 20)], 2, 4), noir, 64); t.location = (0, mm(-528), mm(zv + 34)); O.append(t); t = S.tour('moyeu', S.arrondir([(0, 0), (21, 0), (21, 13), (17, 17), (0, 17)], 2.5, 4), rouge, 64); t.location = (0, mm(-530), mm(zv + 55)); O.append(t)
    m = S.extrusion('levier', S.arrondir([(-16, -15), (30, -13), (60, -15), (128, -11), (134, 0), (128, 11), (60, 14), (30, 12), (-16, 15)], 7, 5, True), 9, rouge, 2.2); m.location = (0, mm(-530), mm(zv + 65)); m.rotation_euler = (0, math.radians(-4), math.radians(-9)); O.append(m)
    # graduations moulées, à droite de la plaque
    for i in range(9): z = 960 - i * 88; o = S.boite('graduation', 34 if i % 2 else 22, 2.4, 3.2, 1, outre.data.materials[0], (300, -hy - 9, z), seg=2); O.append(o)
    return poser(O, x, y, rot)
def coller_monde(o, *a, **k):
    """coller() travaille dans le repère de l'objet : on fige d'abord sa position dans son maillage."""
    bpy.context.view_layer.update(); o.data.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4); return coller(o, *a, **k)

# ---------- prises de vue ----------
if S.arg('sec', 0):   # essai sans calcul d'image : le script va au bout, rien n'est rendu
    S.photo = lambda **k: print('SEC', {o.name: (len(o.data.polygons) if o.type == 'MESH' else o.type, tuple(round(v * 1000) for v in o.dimensions)) for o in bpy.context.scene.objects if o.type in ('MESH', 'CURVE') and not o.name.startswith('pont')}, k)
def debut(): S.debut(); c = bpy.context.scene.cycles; c.diffuse_bounces = 10; c.transmission_bounces = 14; c.max_bounces = 16; c.sample_clamp_indirect = 6
def cadre(haut, cible, taille, marge=1.24, **k):
    """Distance pour que `haut` mm tiennent dans l'image (focale 85)."""
    S.lumieres(taille); S.sol(); S.photo(cible=cible, distance=haut * marge * k.get('focale', 85) / 36, **k)
if __name__ == '__main__':
    m = S.arg('modele', 'bidon-5'); debut(); az = S.arg('az', -22.0); ht = S.arg('ht', 14.0)
    if m == 'bidon-5': bidon_5(rot=S.arg('rot', -56.0)); cadre(300, (0, 0, 138), 300, azimut=az, hauteur=ht)
    if m == 'bidon-1': bidon_1(rot=S.arg('rot', 170.0)); cadre(160, (0, 0, 68), 160, marge=1.36, azimut=az, hauteur=ht)
    if m == 'cuve-1000': cuve_1000(rot=S.arg('rot', 0.0)); cadre(1500, (0, 0, 535), 1250, marge=1.29, azimut=az, hauteur=ht)
    if m == 'bidon-30': bidon_30(rot=S.arg('rot', 181.0), face=1); cadre(530, (0, 0, 196), 420, azimut=az, hauteur=ht)
    if m == 'aquaplus': bidon_5(-62, 40, rot=-52, etiq='contenants-aquaplus-5.png'); bidon_1(104, -62, rot=166, etiq='contenants-aquaplus-1.png'); S.lumieres(330); S.sol(); S.photo(cible=(14, 0, 134), distance=400 * 1.36 * 85 / 36, azimut=az, hauteur=ht)
    if m == 'pates':
        for i, q in enumerate(('tres-abrasive', 'abrasive', 'finition')): flacon(1000, q, -172 + 97 * i + (2, -2, 1)[i], 34 + (3, -3, 4)[i], (-6, 2, -3)[i] - 14); flacon(125, q, 104 + 60 * i + (0, 2, -1)[i], -20 + (-3, 5, 0)[i], (3, -6, 1)[i] - 14)
        S.lumieres(330); S.sol(); S.photo(cible=(8, 0, 112), distance=580 * 85 / 36, azimut=az, hauteur=ht)
    if m == 'senteurs': senteurs(); S.lumieres(230); S.sol(); S.photo(cible=(6, 0, 56), distance=352 * 85 / 36, azimut=az, hauteur=S.arg('ht', 18.0))
