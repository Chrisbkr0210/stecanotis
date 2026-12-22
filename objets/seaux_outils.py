"""Outils de la famille SEAUX : ranger un objet sous une racine, photographier en deux passes (objet, puis ombre) pour des bords propres, non-tissé et feuille avec ses fils au bord."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import studio as S, math, bpy, numpy as np, zlib, struct
from mathutils import Vector, noise
class Groupe:
    """Range sous un objet vide tout ce qui est créé dans le bloc, puis le place."""
    def __init__(s, nom, x=0, y=0, rot=0, z=0): s.a = (nom, x, y, rot, z)
    def __enter__(s): s.avant = set(bpy.data.objects); return s
    def __exit__(s, *e):
        nom, x, y, rot, z = s.a; bpy.context.view_layer.update(); r = bpy.data.objects.new(nom, None); bpy.context.scene.collection.objects.link(r); s.objets = [o for o in bpy.data.objects if o not in s.avant and o != r]
        for o in s.objets:
            if o.parent is None: o.parent = r
        r.location = (S.mm(x), S.mm(y), S.mm(z)); r.rotation_euler.z = math.radians(rot); s.racine = r
# ---------- photo en deux passes ----------
def lire(f):
    im = bpy.data.images.load(f); im.colorspace_settings.name = 'Non-Color'; w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return a.reshape(h, w, 4)[::-1]
def ecrire(f, a):
    h, w = a.shape[:2]; d = np.clip(np.round(a * 65535), 0, 65535).astype('>u2'); brut = b''.join(b'\0' + l.tobytes() for l in d); c = lambda t, x: struct.pack('>I', len(x)) + t + x + struct.pack('>I', zlib.crc32(t + x))
    open(f, 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 6, 0, 0, 0)) + c(b'IDAT', zlib.compress(brut, 6)) + c(b'IEND', b''))
def photo2(ombre=.85, sol_z=0, attrape=(), sol_ombre=True, flou=True, **k):
    """Passe 1 : l'objet, le sol invisible mais qui renvoie sa lumière. Passe 2 : l'ombre seule. L'ombre passe sous l'objet : aucun trait gris au contour.
    attrape : objets qui reçoivent aussi l'ombre dans la passe 2 (le couvercle, sous une lingette)."""
    s = bpy.context.scene; objets = [o for o in s.objects if o.type in ('MESH', 'CURVE', 'CURVES')]; sol = S.sol(ombre=False, z=sol_z); sol.visible_camera = False; S.photo(**k); f = s.render.filepath; A = lire(f)
    sol.visible_camera = sol_ombre; sol.is_shadow_catcher = sol_ombre
    for o in objets:
        if o in attrape: o.is_holdout = False; o.is_shadow_catcher = True
        elif o.is_holdout: pass
        else: o.visible_camera = False
    s.render.filepath = f2 = f[:-4] + '_ombre.png'; bpy.ops.render.render(write_still=True); B = lire(f2).copy(); os.remove(f2)
    def doux(X):
        for ax in (0, 1): P = np.moveaxis(np.pad(X, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode='edge'), ax, 0); X = np.moveaxis(P[1:-1] * .5 + (P[:-2] + P[2:]) * .25, 0, ax)
        return X
    if flou:      # on adoucit l'ombre SANS y mêler le noir caché sous l'objet : sinon il déborde et dessine un trait au contour
        w = np.where(A[..., 3:] > .004, 0., 1.).astype(np.float32); X = B * w
        for _ in range(max(2, round(B.shape[1] / 300))): X, w = doux(X), doux(w)
        dehors = w > .02; B = np.where(dehors, X / np.maximum(w, 1e-6), B)
    aa = A[..., 3:]; ab = B[..., 3:] * ombre; al = aa + ab * (1 - aa); C = np.concatenate([(A[..., :3] * aa + B[..., :3] * ab * (1 - aa)) / np.maximum(al, 1e-5), al], -1); ecrire(f, C); print('IMAGE COMPOSÉE', f)
# ---------- non-tissé ----------
def non_tisse(nom, coul='#eceeeb', laisse=.32, relief=.5, humide=0, nuage=.07):
    """UV : 1 = 60 mm. Fibres couchées, nappe un peu nuageuse (l'épaisseur d'un non-tissé n'est jamais égale), lumière qui traverse."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = m.node_tree; N = lambda t: n.nodes.new('ShaderNode' + t); L = n.links.new; b = n.nodes['Principled BSDF']; uv = N('TexCoord').outputs['UV']; base = S.hexa(coul)
    t = N('TexImage'); t.image = S.image('non-tisse-lisse.png'); t.image.colorspace_settings.name = 'Non-Color'; L(uv, t.inputs[0])
    q = N('TexNoise'); q.inputs['Scale'].default_value = 11; q.inputs['Detail'].default_value = 4; q.inputs['Roughness'].default_value = .62; L(uv, q.inputs['Vector']); r = N('MapRange'); r.inputs[1].default_value = .3; r.inputs[2].default_value = .7; L(q.outputs['Fac'], r.inputs[0]); dens = r.outputs[0]
    f = N('Math'); f.operation = 'MULTIPLY_ADD'; f.inputs[1].default_value = .06; f.inputs[2].default_value = 1 - .05 - nuage; L(t.outputs[0], f.inputs[0]); g = N('Math'); g.operation = 'MULTIPLY_ADD'; g.inputs[1].default_value = nuage; L(dens, g.inputs[0]); L(f.outputs[0], g.inputs[2])
    v = N('VectorMath'); v.operation = 'SCALE'; v.inputs[0].default_value = base[:3]; L(g.outputs[0], v.inputs['Scale']); L(v.outputs[0], b.inputs['Base Color']); b.inputs['Roughness'].default_value = .95 if not humide else .5; b.inputs['Sheen Weight'].default_value = .2; b.inputs['Sheen Roughness'].default_value = .5; b.inputs['Specular IOR Level'].default_value = .15
    u = N('Bump'); u.inputs['Strength'].default_value = relief; u.inputs['Distance'].default_value = S.mm(.16); L(t.outputs[0], u.inputs['Height']); u2 = N('Bump'); u2.inputs['Strength'].default_value = relief * .6; u2.inputs['Distance'].default_value = S.mm(.3); L(q.outputs['Fac'], u2.inputs['Height']); L(u.outputs[0], u2.inputs['Normal']); L(u2.outputs[0], b.inputs['Normal'])
    tr = N('BsdfTranslucent'); tr.inputs[0].default_value = base; mx = N('MixShader'); k = N('MapRange'); k.inputs[3].default_value = laisse * 1.3; k.inputs[4].default_value = laisse * .7; L(dens, k.inputs[0]); L(k.outputs[0], mx.inputs[0]); L(b.outputs[0], mx.inputs[1]); L(tr.outputs[0], mx.inputs[2]); L(mx.outputs[0], n.nodes['Material Output'].inputs[0]); return m
def fils(nom, bords, mat, nb_mm=1.4, long=(.8, 3.2), r=.022, graine=1):
    """Fibres qui dépassent. bords : liste de (point, direction vers dehors, tangente) en mm, espacés régulièrement d'environ 1 mm."""
    rg = np.random.default_rng(graine); c = bpy.data.curves.new(nom, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = S.mm(r); c.bevel_resolution = 0
    for p, d, t in bords:
        for _ in range(rg.poisson(nb_mm)):
            L = rg.uniform(*long) * rg.uniform(.35, 1); a = rg.normal(0, .75); D = Vector(d) * math.cos(a) + Vector(t) * math.sin(a); K = Vector(rg.normal(0, .5, 3)); s = c.splines.new('POLY'); s.points.add(4); o = Vector(p) + Vector(t) * rg.uniform(-.6, .6) - Vector(d) * .3
            for i, q in enumerate(s.points): x = i / 4; w = o + D * L * x + K * L * x * x * .55; q.co = (*[S.mm(v) for v in w], 1); q.radius = 1 - .4 * x
    o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); c.materials.append(mat); return o
def feuille(nom, V, U, mat, ep=0, bord=True, graine=1, sub=1, nb_mm=1.4, long=(.8, 3.2), cotes='bhgd'):
    """V : grille (lignes, colonnes, 3) en mm ; U : même grille, UV. ep : épaisseur en mm (0 = simple)."""
    nv, nu = V.shape[:2]; F = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]; P = V.reshape(-1, 3); me = bpy.data.meshes.new(nom); me.from_pydata((P / 1000).tolist(), [], F); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o); me.materials.append(mat); me.shade_smooth(); l = me.uv_layers.new(name='uv'); ix = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', ix); l.data.foreach_set('uv', U.reshape(-1, 2)[ix].astype(np.float32).ravel())
    if sub: S.cuire(o, sub)
    if ep: m = o.modifiers.new('e', 'SOLIDIFY'); m.thickness = S.mm(ep); m.offset = 0
    if bord:
        B = []
        for nomc, l0, l1 in (('b', V[0], V[1]), ('h', V[-1], V[-2]), ('g', V[:, 0], V[:, 1]), ('d', V[:, -1], V[:, -2])):
            if nomc not in cotes: continue
            for i in range(len(l0) - 1):
                a, b = Vector(l0[i]), Vector(l0[i + 1]); d = Vector(l0[i] - l1[i]); t = b - a; n = max(1, round(t.length))
                if d.length < 1e-6 or t.length < 1e-6: continue
                for k in range(n): B.append((a + t * k / n, d.normalized(), t.normalized()))
        fils(nom + '-fils', B, mat, graine=graine, nb_mm=nb_mm, long=long)
    return o
def froisser(V, U, fort=1.0, graine=1, etire=(1, 1)):
    """Petites cassures, en plus de la forme : bruit plissé à trois échelles, le long des normales. U en mm/60."""
    du = np.gradient(V, axis=1); dv = np.gradient(V, axis=0); n = np.cross(du, dv); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; h = np.zeros(V.shape[:2])
    for j in range(V.shape[0]):
        for i in range(V.shape[1]):
            a, b = U[j, i, 0] * 60 * etire[0], U[j, i, 1] * 60 * etire[1]
            for e, k in ((46, 1.3), (19, .75), (8, .28)): h[j, i] += k * (.42 - abs(noise.noise(Vector((a / e + graine * 7.1, b / e, graine * 3.3 + e))) * 2) ** .8)
    return V + n * (h * fort)[..., None]
