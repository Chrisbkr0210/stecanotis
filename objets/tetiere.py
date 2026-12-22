"""Têtières Stecanotis : --modele plat (à la verticale, vierge) ou pile (pliées, un coin retourné sur les fils agrippants)."""
import sys, os, math; import numpy as np
_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [_R, os.path.join(_R, 'objets')]
import bpy, studio as S, poussiere as Q
from mathutils import Vector
CH = {}
def bruit(g, beta=2., bas=1, haut=20):
    k = (g, beta, bas, haut)
    if k not in CH: CH[k] = Q.champ(512, beta, g, bas=bas, haut=haut)
    return CH[k]
def nappe(nom, P, mat, ep=.35, uv=None, tuile=40., lisse=True):
    """Feuille épaisse. P : (a, b, 3) en mm. uv : (a, b, 2) en mm sur la feuille à plat."""
    a, b = P.shape[:2]; me = bpy.data.meshes.new(nom); me.vertices.add(a * b); me.vertices.foreach_set('co', (P / 1000).astype(np.float32).ravel()); I = np.arange(a * b).reshape(a, b); F = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 4, dtype=np.int32)); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.full(len(F), lisse))
    if uv is not None: l = me.uv_layers.new(name='uv'); l.data.foreach_set('uv', (uv.reshape(-1, 2)[F.ravel()] / tuile).astype(np.float32).ravel())
    me.materials.append(mat); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o)
    if ep: m = o.modifiers.new('ep', 'SOLIDIFY'); m.thickness = S.mm(ep); m.offset = 0
    return o
def mat_spunbond(nom='spunbond', coul='#f1f2ee', laisse=.30, force=.8):
    """Non-tissé blanc de têtière. Les fibres sont lues trois fois, à des angles et des échelles différents : aucun carreau visible. Par-dessus, le gaufrage régulier des points soudés (pas 1,8 mm)."""
    m = S.matiere(nom, coul, rug=.68, vari=0); n = m.node_tree; L = n.links; b = n.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .30; b.inputs['Sheen Weight'].default_value = .08; g = n.nodes.new('ShaderNodeTexCoord')
    def tex(im, ech=1., ang=0., dec=0.):
        q = n.nodes.new('ShaderNodeMapping'); q.inputs['Scale'].default_value = (ech, ech, 1); q.inputs['Rotation'].default_value = (0, 0, math.radians(ang)); q.inputs['Location'].default_value = (dec, dec * .7, 0); L.new(g.outputs['UV'], q.inputs[0]); t = n.nodes.new('ShaderNodeTexImage'); t.image = S.image(im); t.image.colorspace_settings.name = 'Non-Color'; L.new(q.outputs[0], t.inputs[0]); return t.outputs[0]
    def mt(op, a, b_): q = n.nodes.new('ShaderNodeMath'); q.operation = op; [L.new(v, q.inputs[i]) if not isinstance(v, (int, float)) else setattr(q.inputs[i], 'default_value', v) for i, v in enumerate((a, b_))]; return q.outputs[0]
    fb = mt('DIVIDE', mt('ADD', mt('ADD', tex('toiles-spunbond-fibres.png'), tex('toiles-spunbond-fibres.png', .7331, 37, .31)), tex('toiles-spunbond-fibres.png', 1.217, -61, .73)), 3.); pt = tex('toiles-spunbond-points.png')
    h = mt('SUBTRACT', fb, mt('MULTIPLY', pt, .75)); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = force; u.inputs['Distance'].default_value = S.mm(.20); L.new(h, u.inputs['Height']); L.new(u.outputs[0], b.inputs['Normal'])
    v = mt('SUBTRACT', mt('ADD', .88, mt('MULTIPLY', fb, .22)), mt('MULTIPLY', pt, .13)); c = n.nodes.new('ShaderNodeMixRGB'); c.blend_type = 'MULTIPLY'; c.inputs[0].default_value = 1; c.inputs[1].default_value = S.hexa(coul); L.new(v, c.inputs[2]); L.new(c.outputs[0], b.inputs['Base Color'])
    tl = n.nodes.new('ShaderNodeBsdfTranslucent'); L.new(c.outputs[0], tl.inputs[0]); mx = n.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = laisse; L.new(b.outputs[0], mx.inputs[1]); L.new(tl.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], n.nodes['Material Output'].inputs[0]); return m
def poils(nom, B, mat, k, long=(.4, 1.8), rayon=.012, graine=1):
    """Fibres qui dépassent d'un bord. B : (n, 5) = x, y, z, direction x, y vers l'extérieur."""
    r = np.random.default_rng(graine); q = B[r.integers(0, len(B), k)]; l = r.uniform(*long, k) * r.random(k) ** .7; a = np.arctan2(q[:, 4], q[:, 3]) + r.normal(0, .7, k); c = r.normal(0, 1.1, k); t = np.linspace(0, 1, 6); u = r.normal(0, .35, k)
    return Q.fils(nom, [np.c_[q[i, 0] + l[i] * t * np.cos(a[i] + c[i] * t), q[i, 1] + l[i] * t * np.sin(a[i] + c[i] * t), np.maximum(.05, q[i, 2] + l[i] * t * u[i])] for i in range(k)], rayon, mat)
def placer(O, x, y, rot, z=0):
    for o in O:
        if o: o.location = (S.mm(x), S.mm(y), S.mm(z)); o.rotation_euler.z = math.radians(rot)
    return O

def tetiere_plat(x=0, y=0, rot=0, W=280., H=318., pas=.40, mat=None, graine=3):
    """À plat, vierge, coupée droit. Ourlet soudé aux ultrasons en haut et en bas. Deux marques de pliage à peine visibles, loin du nom. Le centre reste lisse."""
    m = mat or mat_spunbond(); r = np.random.default_rng(graine); nx, ny = int(W / pas), int(H / pas); u, v = np.meshgrid(np.linspace(-W / 2, W / 2, nx), np.linspace(-H / 2, H / 2, ny)); D = np.minimum(W / 2 - np.abs(u), H / 2 - np.abs(v)); bord = np.exp(-np.maximum(D, 0) / 26)
    A, B, C = bruit(graine, 2.2, 1, 9), bruit(graine + 1, 1.7, 3, 26), bruit(graine + 2, 1.4, 12, 60); l = Q.lire
    onde = 1.5 * l(A, u, v) + .45 * l(B, u, v); z = 2.3 + .42 * onde + bord * (1.5 * np.abs(l(A, u * 1.7 + 80, v * 1.7)) + .9 * l(B, u + 50, v)) + .06 * l(C, u, v)
    for sx, sy, h in ((-1, -1, 3.5), (1, -1, 7.5), (1, 1, 2.5), (-1, 1, 3)): z = z + h * np.clip(1 - np.hypot(u - sx * W / 2, v - sy * H / 2) / 62, 0, 1) ** 2
    # deux longues ondulations de feuille déroulée, hors du centre
    z = z + 1.1 * np.exp(-((u + 118 + .05 * v) / 9) ** 2) + .8 * np.exp(-((u - 112 + .08 * v) / 12) ** 2)
    for vp, h in ((H * .30, .55), (-H * .305, .45)): w = v - vp - .5 * l(B, u * .5, u * 0 + vp); z = z + h * (np.exp(-np.abs(w) / 5.5) - .25 * np.exp(-(w / 18) ** 2)) * (.8 + .2 * l(B, u, v * 0 + 30))
    # ourlets : 20 mm repliés dessous (surépaisseur, petite marche), puis une ligne de soudures en tirets
    for s_, yo in ((1, H / 2 - 20), (-1, -H / 2 + 20)):
        w = s_ * (v - yo) - .25 * l(B, u * .8, u * 0 + 9 * s_); z = z + .62 * Q.lisse(-.7, .5, w)
        for yt in (2.6, 4.6): z = z - .60 * np.exp(-((w - yt) / .62) ** 4) * Q.lisse(.0, .25, .62 - np.abs(((u + 1000) % 3.4) / 1.7 - 1))
    z = np.maximum(z, .3)
    ux = u + .20 * l(A, v * 1.2, u * 0) * (np.abs(u) / (W / 2)) ** 8; vy = v + .18 * l(A, u * 1.2, v * 0 + 90) * (np.abs(v) / (H / 2)) ** 8; O = [nappe('tetiere', np.stack([ux, vy, z], -1), m, .32, np.stack([u, v], -1))]
    z0 = lambda i, j: z[i, j]; E = []
    for i in range(ny): E += [(ux[i, 0], v[i, 0], z[i, 0], -1, 0), (ux[i, -1], v[i, -1], z[i, -1], 1, 0)]
    for j in range(nx): E += [(u[0, j], vy[0, j], z[0, j], 0, -1), (u[-1, j], vy[-1, j], z[-1, j], 0, 1)]
    O.append(poils('fibres-bord', np.array(E), m, 2600, graine=graine)); return placer(O, x, y, rot)

def rouler(P, x0, y0, ang, R, fin=2.75, h=0.):
    """Retourne un coin : tout ce qui dépasse la droite (x0, y0, direction ang) s'enroule sur un cylindre de rayon R puis repart à plat. h : écart à la feuille, qui tourne avec elle."""
    a = math.radians(ang); nx, ny = math.cos(a), math.sin(a); d = (P[..., 0] - x0) * nx + (P[..., 1] - y0) * ny; s = np.maximum(d, 0); t = np.minimum(s / R, fin); reste = s - t * R; av = R * np.sin(t) + reste * np.cos(t); ha = R * (1 - np.cos(t)) + reste * np.sin(t); q = P.copy(); q[..., 0] += (av - s - h * np.sin(t)) * nx; q[..., 1] += (av - s - h * np.sin(t)) * ny; q[..., 2] += ha + h * np.cos(t); return q
def tetiere_pile(x=0, y=0, rot=0, W=290., D=152., nb=22, pas=2.1, coin=62, mat=None, graine=7):
    """Têtières pliées en deux, pli au fond, bords ouverts devant. Le coin avant droit de la première est retourné : deux fils agrippants."""
    m = mat or mat_spunbond(); r = np.random.default_rng(graine); l = Q.lire; A, B = bruit(graine, 2.2, 1, 8), bruit(graine + 1, 1.8, 3, 24); O = []; Ht = nb * pas
    for k in range(nb):
        haut = k == nb - 1; g = 1.0 if haut else 1.6; nx = int(W / g); rp = pas * .27; sup, inf = D + r.normal(0, 1.1), D + r.normal(0, 1.1); arc = math.pi * rp; L = inf + arc + sup; ns = int(L / g); s, u = np.meshgrid(np.linspace(0, L, ns), np.linspace(-W / 2, W / 2, nx), indexing='ij')
        t = np.clip((s - inf) / rp, 0, math.pi); yy = np.where(s < inf, D / 2 - inf + s, np.where(s > inf + arc, D / 2 - (s - inf - arc), D / 2 + rp * np.sin(t))); zz = rp - rp * np.cos(t); av = np.clip((D / 2 - yy) / D, 0, 1)
        zz = zz * (1 + .35 * av) ; c = k / nb; zt = k * pas + .25 + zz + (c * 1.0 + .15) * (.8 * l(A, u, yy) + .8 + 1.1 * av ** 3) + .10 * l(B, u + 53 * k, yy + 31 * k) + .05 * l(B, u * 2 + 90 * k, s * 2)
        x_, y_, a = r.normal(0, 1.3), r.normal(0, 1.2), math.radians(r.normal(0, .45)); 
        if haut: x_ = y_ = a = 0
        P = np.stack([u * math.cos(a) - yy * math.sin(a) + x_ + .3 * l(B, yy * 2, u * 0 + 40 * k) * (np.abs(u) / (W / 2)) ** 8, u * math.sin(a) + yy * math.cos(a) + y_, np.maximum(zt, .2)], -1)
        if haut:
            i0 = int(np.searchsorted(s[:, 0], inf + arc * .5)); f = lambda p, h=0.: rouler(p, W / 2 - coin, -D / 2 + coin * .82, -45, 8.0, 2.86, h); P2 = P.copy(); P2[i0:] = f(P[i0:]); P2[:, :, 2] = np.where(np.arange(ns)[:, None] >= i0, P2[..., 2], P[..., 2]); O.append(nappe('dessus', P2, m, .32, np.stack([u, s], -1)))
            F, C, G = [], [], np.random.default_rng(5)
            for dd in (9., 17.):                                                           # fils agrippants : cordon et petits crochets, sous la feuille
                X = np.arange(-W / 2 + 1, W / 2 - 1, .5); i = np.searchsorted(s[:, 0], L - dd); base = np.stack([X, np.interp(X, u[0], P[i, :, 1]), np.interp(X, u[0], P[i, :, 2])], -1); F.append(f(base, -.62))
                for h in range(5):
                    q = base[::1]; n = len(q); an = G.uniform(0, 6.283, n); hh = G.uniform(1.2, 2.2, n); T = np.linspace(0, 1, 7)[None]; e = np.stack([q[:, :1] + (np.cos(an) * .9)[:, None] * np.sin(T * 2.6), q[:, 1:2] + (np.sin(an) * .9)[:, None] * np.sin(T * 2.6), q[:, 2:] + 0 * T], -1); C += list(f(e, -.5 - hh[:, None] * np.sin(T * 2.2)))
            mf = S.matiere('fil-agrippant', '#8d999d', rug=.45, vari=0); O += [Q.fils('cordon', F, .75, mf), Q.fils('crochets', C, .07, mf)]
        else: O.append(nappe('pli%d' % k, P, m, .32, np.stack([u + 17 * k, s + 9 * k], -1)))
        i = np.r_[np.full(nx, 0), np.full(nx, ns - 1)]; j = np.r_[np.arange(nx), np.arange(nx)]; q = (P2 if haut else P)[i, j]; O.append(poils('poils%d' % k, np.c_[q, np.zeros(len(q)), -np.ones(len(q))], m, 260, graine=k))
    return placer(O, x, y, rot)

if __name__ == '__main__':
    so = os.path.abspath(S.arg('sortie', os.path.join(_R, 'sorties', 'essai.png'))); mo = S.arg('modele', 'plat')
    S.debut(monde=S.arg('monde', .34 if mo == 'plat' else .28))
    if mo == 'plat': tetiere_plat(); S.sol(); Q.lumiere_dessus(330, S.arg('force', 1.75), S.arg('rase', .42)); Q.camera_dessus(S.arg('cote', 372.), (S.arg('vx', 0.), S.arg('vy', 0.))); Q.rendre(so)
    if mo == 'pile':
        tetiere_pile(rot=0); S.sol(); S.lumieres(330, S.arg('force', .46))
        if not S.arg('sec', 0): S.photo(cible=(S.arg('vx', 0.), S.arg('vy', -4.), 12), distance=S.arg('dist', 1500.), azimut=-22, hauteur=38, focale=S.arg('foc', 128.), f=16)
