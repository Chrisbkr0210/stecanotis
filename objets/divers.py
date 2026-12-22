"""Famille TOILES, le reste : --modele tampon-collant | couverture | absorbants | filtres | serviette-reveil | kit-confort | scelles
Chaque objet est une fonction (x, y, rot) qui renvoie ses objets Blender. Mesures en mm."""
import sys, os, math; import numpy as np
_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [_R, os.path.join(_R, 'objets')]
import bpy, studio as S, poussiere as Q, tetiere as T
from mathutils import Vector
l, bruit, nappe, poils, fils = Q.lire, T.bruit, T.nappe, T.poils, Q.fils
def poser(O, x, y, rot, z=0):
    """Place un groupe : tourne autour de l'origine puis déplace (les objets gardent leur place dans le groupe)."""
    M = Vector((S.mm(x), S.mm(y), S.mm(z))); a = math.radians(rot); c, s = math.cos(a), math.sin(a)
    for o in O: p = o.location.copy(); o.location = Vector((p.x * c - p.y * s, p.x * s + p.y * c, p.z)) + M; o.rotation_euler.z += a
    return O
def chemin(pts, pas=1.):
    """Ligne brisée arrondie (y, z) -> points à pas constant et abscisse."""
    p = np.array(pts, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; s = np.arange(0, d[-1], pas); return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1), s
def arc(cy, cz, r, a0, a1, n=14): t = np.radians(np.linspace(a0, a1, n)); return list(zip(cy + r * np.cos(t), cz + r * np.sin(t)))
def bande(nom, prof, W, mat, ep, pas=1., graine=1, amp=.6, rapide=.25, grave=1., tuile=40., decal=0., poil=0, rp=.012, lp=(.4, 1.8)):
    """Feuille de largeur W (x) qui suit le profil (y, z), avec ondulations douces. prof : liste de points."""
    c, s = chemin(prof, pas); x = np.linspace(-W / 2, W / 2, max(2, int(W / pas))); X, Sg = np.meshgrid(x, s); n = np.gradient(c, axis=0); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); N = np.stack([-n[:, 1], n[:, 0]], 1); A, B = bruit(graine, 2.2, 1, 10), bruit(graine + 1, 1.7, 4, 30)
    h = amp * l(A, X + 37 * graine, Sg) + rapide * l(B, X, Sg + 11 * graine); P = np.stack([X + decal + .35 * l(B, Sg * 2, X * 0) * (np.abs(X) / (W / 2)) ** 8, c[:, :1] + N[:, :1] * h * .6, np.maximum(c[:, 1:] + np.abs(N[:, 1:]) * h * grave, ep * .55)], -1); O = [nappe(nom, P, mat, ep, np.stack([X + 13 * graine, Sg], -1), tuile)]
    if poil: e = np.concatenate([np.c_[P[:, 0], -np.ones(len(s)), np.zeros(len(s))], np.c_[P[:, -1], np.ones(len(s)), np.zeros(len(s))], np.c_[P[0], np.zeros(len(x)), -np.ones(len(x))], np.c_[P[-1], np.zeros(len(x)), -np.ones(len(x))]]); O.append(poils(nom + '-poils', e, mat, poil, lp, rp, graine))
    return O, P
def mat_feutre(nom, coul, force=.9, dist=.5, rep=1., rug=.95, chine=None, laisse=0.):
    m = S.matiere(nom, coul, rug=rug, vari=0, relief=('toiles-feutre.png', force, dist, rep)); n = m.node_tree; L = n.links; b = n.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .15; b.inputs['Sheen Weight'].default_value = .2; b.inputs['Sheen Roughness'].default_value = .6
    t = n.nodes.new('ShaderNodeTexImage'); t.image = S.image('toiles-feutre.png'); t.image.colorspace_settings.name = 'Non-Color'; g = n.nodes.new('ShaderNodeTexCoord'); mp = n.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (rep, rep, 1); L.new(g.outputs['UV'], mp.inputs[0]); L.new(mp.outputs[0], t.inputs[0]); r = n.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value = .15; r.inputs[2].default_value = .8; r.inputs[3].default_value = .62; r.inputs[4].default_value = 1.1; L.new(t.outputs[0], r.inputs[0])
    c = n.nodes.new('ShaderNodeMixRGB'); c.blend_type = 'MULTIPLY'; c.inputs[0].default_value = 1; c.inputs[1].default_value = S.hexa(coul); L.new(r.outputs[0], c.inputs[2]); s = c.outputs[0]
    if chine:                                                                               # brins recyclés de couleurs mêlées
        for k, (h, seuil) in enumerate(chine):
            w = n.nodes.new('ShaderNodeTexNoise'); w.inputs['Scale'].default_value = 26; w.inputs['Detail'].default_value = 6; w.inputs['Distortion'].default_value = 3 + k; mq = n.nodes.new('ShaderNodeMapping'); mq.inputs['Scale'].default_value = (1.0, 2.2, 1); mq.inputs['Location'].default_value = (7.3 * k, 3.1 * k, 0); L.new(g.outputs['UV'], mq.inputs[0]); L.new(mq.outputs[0], w.inputs['Vector']); q = n.nodes.new('ShaderNodeMapRange'); q.inputs[1].default_value = seuil; q.inputs[2].default_value = seuil + .05; L.new(w.outputs['Fac'], q.inputs[0]); x = n.nodes.new('ShaderNodeMixRGB'); x.inputs[2].default_value = S.hexa(h); L.new(q.outputs[0], x.inputs[0]); L.new(s, x.inputs[1]); s = x.outputs[0]
    L.new(s, b.inputs['Base Color']); return m
def mat_film(nom='film', voile=.05, rug=.06, coul=(1, 1, 1, 1)):
    """Film plastique mince : transparent, un voile léger, des reflets francs."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = m.node_tree; L = n.links; n.nodes.remove(n.nodes['Principled BSDF']); tr = n.nodes.new('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = (.985, .988, .988, 1); g = n.nodes.new('ShaderNodeBsdfGlossy'); g.inputs['Roughness'].default_value = rug; d = n.nodes.new('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value = coul; f = n.nodes.new('ShaderNodeLayerWeight'); f.inputs[0].default_value = .5; pw = n.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 4.; L.new(f.outputs['Facing'], pw.inputs[0])      # pas le noeud Fresnel : il réfléchit tout quand la normale est retournée
    k = n.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY_ADD'; k.inputs[1].default_value = .75; k.inputs[2].default_value = .075; k.use_clamp = True; L.new(pw.outputs[0], k.inputs[0]); a = n.nodes.new('ShaderNodeMixShader'); a.inputs[0].default_value = voile; L.new(tr.outputs[0], a.inputs[1]); L.new(d.outputs[0], a.inputs[2]); b = n.nodes.new('ShaderNodeMixShader'); L.new(k.outputs[0], b.inputs[0]); L.new(a.outputs[0], b.inputs[1]); L.new(g.outputs[0], b.inputs[2]); L.new(b.outputs[0], n.nodes['Material Output'].inputs[0]); return m
def sachet(nom, W, H, dessus, mat, graine=3, froisse=1.6, soude=9., pas=.8, z0=.25):
    """Sachet : film tendu sur un contenu. dessus(x, y) -> hauteur du contenu. Plis de tension, soudures crantées aux deux bouts."""
    x, y = np.meshgrid(np.arange(-W / 2, W / 2 + pas, pas), np.arange(-H / 2, H / 2 + pas, pas)); A, B, C = bruit(graine, 1.5, 2, 16), bruit(graine + 1, 1.3, 6, 60), bruit(graine + 2, 1.6, 2, 24); d = np.minimum(W / 2 - np.abs(x), H / 2 - np.abs(y)); u = np.clip(d / 14, 0, 1); h = dessus(x, y)
    crete = 1 - np.abs(np.tanh(1.3 * l(A, x + 9, y * .45 + 40))); crete2 = 1 - np.abs(np.tanh(1.1 * l(A, x * .6 + y * .8 + 100, x * .5 - y * .3))); z = z0 + h + u * froisse * (1.2 * crete ** 3 + .9 * crete2 ** 4 + .25 * l(B, x, y)) + .6 * u; bout = np.abs(y) > H / 2 - soude
    z = np.where(bout, z0 + .3 + .28 * np.sin(x * 2 * math.pi / 2.1) + .5 * np.abs(l(C, x, y * 0)) + h * 0, z); yy = y + .4 * np.sin(x * 2.2) * (np.abs(y) > H / 2 - 1.2); xx = x + .7 * l(C, y * 0 + 7, y) * (np.abs(x) / (W / 2)) ** 6; return nappe(nom, np.stack([xx, yy, z], -1), mat, 0)
def tapis_flou(H, k):
    """Le film ne descend pas à pic le long du contenu : maximum glissant puis lissage."""
    return H

# ---------- 1. tampon collant non tissé : blanc, 20 x 45 cm ----------
def mat_viscose(nom='viscose', coul='#f5f4f0'):
    m = S.non_tisse(nom, coul, 'non-tisse-lisse.png', None, rep=1., force=.85, dist=.28, laisse=.3); return m
def tampon_collant(x=0, y=0, rot=0):
    """Un tampon ouvert (posé en vague), un autre plié sous son sachet."""
    m = mat_viscose(); O = []; ep = .42
    # ouvert : trois volets, le dernier se relève
    p = [(-62, .4), (68, .4)] + arc(68, 3.4, 3.0, -90, 90) + [(-52, 6.9)] + arc(-52, 10.4, 3.5, -90, -250) + [(-10, 15.5), (30, 23), (62, 33), (86, 39), (104, 40)]; o, _ = bande('ouvert', p, 200, m, ep, .9, 5, .9, .3, tuile=60, poil=1500); O += poser(o, 122, 22, -11)
    # plié en paquet de 200 x 112, sous film
    Pq = []
    for k in range(4):
        q = [(-55 + k * .8, .5 + k * 1.5), (54, .5 + k * 1.5)] + arc(54, 1.05 + k * 1.5, .55, -90, 90) + [(-55 + (k * 7 % 3), 1.6 + k * 1.5)]; o, _ = bande('volet%d' % k, q, 199, m, ep, 1.2, 20 + k, .22 + .10 * k, .08, tuile=60, poil=150); Pq += o
    lis = lambda a, b, t: (lambda u: u * u * (3 - 2 * u))(np.clip((t - a) / (b - a), 0, 1)); f = lambda X, Y: 7.4 * lis(17, 0, np.maximum(np.abs(X) - 98, 0)) * lis(15, 0, np.maximum(np.abs(Y) - 54, 0))
    s1 = sachet('sachet', 152, 246, lambda X, Y: f(Y, X), mat_film('film', .04, .11), 11, .62); s1.rotation_euler.z = math.pi / 2; O += poser(Pq + [s1], -122, -10, 13); return poser(O, x, y, rot)

# ---------- 2. couverture ignifuge aiguilletée ----------
def couverture(x=0, y=0, rot=0, W=390., D=270., nb=4, ep=5.2):
    """Textile feutré plié en accordéon, la couche du dessus ouverte sur un coin."""
    m = mat_feutre('feutre-ecru', '#d8d4c8', .8, .7, .8); r = np.random.default_rng(4); p = []; pas = ep * 1.16; R_ = pas / 2
    for k in range(nb):
        z = .5 * ep + k * pas; a, b = (-D / 2 + r.uniform(0, 4), D / 2 - r.uniform(0, 4)); a, b = (a, b) if k % 2 == 0 else (b, a); p += [(a, z), (b, z)]
        if k < nb - 1: p += arc(b, z + R_, R_, -90, 90 if b > 0 else -270, 12)
    c, s = chemin(p, 1.6); nx = int(W / 1.6); X = np.linspace(-W / 2, W / 2, nx)[None].repeat(len(c), 0); Sg = s[:, None].repeat(nx, 1); A, B = bruit(31, 2.2, 1, 8), bruit(32, 1.8, 3, 22); k = c[:, 1:] / (nb * pas); Yb = c[:, :1].repeat(nx, 1); Z = c[:, 1:] + k * (2.2 * (l(A, X, Yb) + 1) + 1.0 * l(B, X, Yb)) + .35 * l(B, X + Sg, Sg); P = np.stack([X + .8 * l(B, Sg, X * 0 + 5) * (np.abs(X) / (W / 2)) ** 8, Yb, Z], -1)
    i0 = int(np.searchsorted(s, s[-1] - D + 25)); sg = -1 if p[-1][0] < 0 else 1; f = T.rouler(P[i0:], W / 2 - 74, sg * (D / 2 - 74), 45 * sg, 21, 2.5); P[i0:] = f; O = [nappe('couverture', P, m, ep * .94, np.stack([X, Sg], -1))]
    e = np.concatenate([np.c_[P[:, 0], -np.ones(len(c)), np.zeros(len(c))], np.c_[P[:, -1], np.ones(len(c)), np.zeros(len(c))], np.c_[P[-1], np.zeros(nx), np.full(nx, sg)]]); e = e.repeat(5, 0); e[:, 2] += r.uniform(-.5, .5, len(e)) * ep; O.append(poils('bourre-bord', e, m, 9000, (1, 5), .018, 3)); q = P[i0::2, ::2].reshape(-1, 3); q = np.c_[q[:, :2], q[:, 2] + ep * .47, r.normal(size=(len(q), 2))]; O.append(poils('bourre', q, m, 9000, (1.5, 5), .016, 4)); return poser(O, x, y, rot)

# ---------- 3. absorbants : tapis gris chiné, tapis jaune, boudin ----------
def rouleau(nom, L, r0, r1, mat, ep, bout=0, graine=1, carton=True, pas=2.2, tuile=40., poil=0):
    """Rouleau couché le long de x : vraie spirale, un peu ovale, la fin de la feuille étalée au sol (bout, vers -y)."""
    n = (r1 - r0) / ep; t = np.linspace(0, n * 2 * math.pi, int(n * 90)); r = np.random.default_rng(graine); rr = r0 + ep * t / (2 * math.pi); rr = rr + .25 * ep * np.interp(t, np.linspace(0, t[-1], int(n * 5)), r.normal(0, .35, int(n * 5))); a = -math.pi / 2 - (t[-1] - t); yy, zz = rr * np.cos(a), rr * np.sin(a) * .985; zz = zz + r1
    p = list(zip(yy, np.maximum(zz, ep * .5)))
    if bout: p += [(-v, ep * .5 + 1.4 * math.sin(v / 34 + graine) ** 2 * min(1, v / 40)) for v in np.arange(3, bout, 3)]
    o, P = bande(nom, p, L, mat, ep * .9, pas, graine, .25, .25, tuile=tuile, poil=poil, rp=.02, lp=(1, 5))
    if carton: k = S.matiere(nom + '-carton', '#a98a66', rug=.9, vari=.03, grain=.4, grain_taille=.8); c = S.tour(nom + '-mandrin', S.arrondir([(r0 - 4.5, -L / 2 - 1), (r0 - .8, -L / 2 - 1), (r0 - .8, L / 2 + 1), (r0 - 4.5, L / 2 + 1), (r0 - 4.5, -L / 2 - 1)], .6, 3), k, 96); c.rotation_euler = (0, math.pi / 2, 0); c.location = (0, 0, S.mm(r1)); q = bpy.data.objects.new(nom + '-groupe', None); o.append(c)
    return o, P
def absorbants(x=0, y=0, rot=0):
    gris = mat_feutre('tapis-gris', '#55585a', 1., 1.1, .55, chine=(('#8d9194', .60), ('#3b4a63', .64), ('#7a4a42', .68), ('#a9a48f', .69))); jaune = mat_feutre('tapis-jaune', '#d9b63a', .9, 1.0, .6, chine=(('#e8d27c', .62), ('#b8922a', .66))); O = []
    o, _ = rouleau('gris', 500, 38, 128, gris, 5.0, 300, 3, poil=2600); O += poser_axe(o, 0, 150, 0)
    o, _ = rouleau('jaune', 400, 38, 96, jaune, 4.4, 0, 5, poil=1800); O += debout(o, 400, 385, 145, 20, 96)
    # boudin : gaine tricotée pleine, bouts noués
    g = S.matiere('gaine', '#dcdcd6', rug=.9, vari=0); n = g.node_tree; L = n.links; b = n.nodes['Principled BSDF']; tc = n.nodes.new('ShaderNodeTexCoord'); mp = n.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (190, 60, 1); L.new(tc.outputs['UV'], mp.inputs[0]); br = n.nodes.new('ShaderNodeTexBrick'); br.inputs['Scale'].default_value = 1; br.inputs['Mortar Size'].default_value = .16; br.inputs['Mortar Smooth'].default_value = 1; br.inputs['Color1'].default_value = br.inputs['Color2'].default_value = (1, 1, 1, 1); br.inputs['Mortar'].default_value = (0, 0, 0, 1); L.new(mp.outputs[0], br.inputs[0]); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = .8; u.inputs['Distance'].default_value = S.mm(1.1); L.new(br.outputs[0], u.inputs['Height']); L.new(u.outputs[0], b.inputs['Normal'])
    M, K = 560, 72; t = np.linspace(0, 1, M); cx = -330 + 690 * t; cy = -205 - 46 * np.sin(t * 3.3 + .4) + 20 * t; tx, ty = np.gradient(cx), np.gradient(cy); q = np.hypot(tx, ty); nx, ny = -ty / q, tx / q; e = np.minimum(t, 1 - t) * 700; R = 33 * np.clip(e / 34, 0, 1) ** .5; R = np.where(e < 26, np.maximum(5.5, 33 * np.clip((e - 9) / 30, 0, 1) ** .5), R); R = np.where(e < 7, 5.5 + (7 - e) * .9, R); R = R * (1 + .05 * np.sin(cx / 31) + .03 * np.sin(cx / 12)); an = np.linspace(0, 2 * math.pi, K); A = bruit(9, 1.8, 2, 20)
    RR = R[:, None] * (1 + .045 * l(A, cx[:, None] * 1., an[None] * 30)) + (e[:, None] < 40) * .9 * np.sin(an[None] * 11) * np.clip((40 - e[:, None]) / 30, 0, 1); zc = np.maximum(R * .86, 5.5); P = np.stack([cx[:, None] + nx[:, None] * RR * np.cos(an), cy[:, None] + ny[:, None] * RR * np.cos(an), np.maximum(zc[:, None] + RR * np.sin(an) * .9, .5)], -1); o = nappe('boudin', P, g, 0, np.stack([cx[:, None].repeat(K, 1), an[None].repeat(M, 0) * 33], -1), 700 / 1.); O.append(o); return poser(O, x, y, rot)
def poser_axe(O, x, y, rot): return poser(O, x, y, rot)
def debout(O, L, x, y, rot, r1):
    """Relève un rouleau couché (axe x -> axe z)."""
    V = bpy.data.objects.new('debout', None); bpy.context.scene.collection.objects.link(V)
    for o in O: o.parent = V
    V.rotation_euler = (0, -math.pi / 2, 0); W = bpy.data.objects.new('debout2', None); bpy.context.scene.collection.objects.link(W); V.parent = W; V.location = (S.mm(r1), 0, S.mm(L / 2)); W.location = (S.mm(x), S.mm(y), 0); W.rotation_euler.z = math.radians(rot); return [W]

# ---------- 4. filtres de cabine : fibre de verre en rouleau, carton plissé ----------
def fibre_verre(L=460., r0=34., r1=122., bout=250., nb=60000, graine=2):
    """De vrais brins longs et ondés, blancs au dos et vert pâle dessus : on voit à travers."""
    r = np.random.default_rng(graine); mv = S.matiere('verre-vert', '#bfdccb', rug=.35, vari=0, transl=.25); mb = S.matiere('verre-blanc', '#e9efe9', rug=.35, vari=0, transl=.25); O = []
    def lot(nom, k, mat, creux, ray):
        F = []; K = 26; t = np.linspace(-.5, .5, K)
        for _ in range(k):
            Lb = r.uniform(40, 130); an = r.normal(0, 1.05); cb = r.normal(0, 1.6); an_ = an + cb * t; u0, v0 = r.uniform(-L / 2, L / 2), r.uniform(-bout - 30, 2 * math.pi * r1 * 1.15); u = u0 + Lb * np.cumsum(np.cos(an_ + math.pi / 2)) / K + 1.8 * np.sin(t * r.uniform(8, 40) + r.uniform(0, 6)); v = v0 + Lb * np.cumsum(np.sin(an_ + math.pi / 2)) / K + 1.8 * np.sin(t * r.uniform(8, 40) + r.uniform(0, 6)); w = creux(r) + 2.5 * np.sin(t * r.uniform(2, 9) + r.uniform(0, 6))
            a = -math.pi / 2 - np.maximum(v, 0) / r1; rr = np.maximum(r1 - np.maximum(v, 0) / (2 * math.pi * r1) * 16 - w, r0) * (1 + .018 * np.sin(2 * a + 1) + .012 * np.sin(3 * a)); y_ = np.where(v > 0, rr * np.cos(a), v); z_ = np.where(v > 0, r1 + rr * np.sin(a), np.clip(w * np.where(v < -bout + 40, .75, 1), .3, 40)); k_ = (np.abs(u) < L / 2 + r.uniform(-4, 7)) & (v > -bout - r.uniform(-10, 14))
            if k_.sum() > 4: i = np.flatnonzero(k_); i = i[:np.argmax(np.diff(i) > 1) + 1] if (np.diff(i) > 1).any() else i; F.append(np.stack([u, y_, np.maximum(z_, .2)], -1)[i])
        F = [f for f in F if len(f) > 3]; O.append(fils(nom, F, ray, mat))
    lot('dessus', int(nb * .6), mv, lambda q: abs(q.normal(0, 5)), .085); lot('dessous', int(nb * .4), mb, lambda q: q.uniform(3, 24), .085)
    # bouts du rouleau : la spirale des couches, en brins
    F = []
    for _ in range(int(nb * .30)):
        sg = 1 if r.random() < .5 else -1; a = r.uniform(0, 6.283) + np.linspace(0, r.uniform(.3, 1.3), 18); q = r0 + (r1 - 17 - r0) * math.sqrt(r.random()); q = q + 1.6 * np.sin(4 * a + r.uniform(0, 6)) + 4 * np.linspace(0, 1, 18) * r.normal(); F.append(np.stack([sg * (L / 2 - np.abs(r.normal(0, 9))) + r.normal(0, 2) * np.sin(3 * a), q * np.cos(a), r1 + q * np.sin(a) * .985], -1))
    O.append(fils('bouts', F, .085, mb)); mi = S.matiere('coeur', '#c9dccf', rug=1, vari=0); c = S.tour('coeur', [(r0, -L / 2 + 16), (r1 - 26, -L / 2 + 16), (r1 - 26, L / 2 - 16), (r0, L / 2 - 16)], mi, 128); c.rotation_euler = (0, math.pi / 2, 0); c.location.z = S.mm(r1); O.append(c)
    k = S.matiere('mandrin', '#a98a66', rug=.9, vari=.03, grain=.4, grain_taille=.8); c = S.tour('mandrin', S.arrondir([(r0 - 5, -L / 2 - 2), (r0, -L / 2 - 2), (r0, L / 2 + 2), (r0 - 5, L / 2 + 2), (r0 - 5, -L / 2 - 2)], .6, 3), k, 96); c.rotation_euler = (0, math.pi / 2, 0); c.location.z = S.mm(r1); O.append(c); return O
def carton_plisse(W=300., plis=11, pas=44., H=62., graine=6):
    """Deux feuilles en accordéon : blanche percée devant, kraft derrière. Trous ronds, tranche brune."""
    r = np.random.default_rng(graine); O = []
    def carton(nom, coul, phase, tr=True):
        m = S.matiere(nom, coul, rug=.86, vari=.04, grain=.25, grain_taille=.5)
        if tr:
            n = m.node_tree; L = n.links; g = n.nodes.new('ShaderNodeTexCoord'); s = n.nodes.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['UV'], s.inputs[0])
            def M(op, a, b): q = n.nodes.new('ShaderNodeMath'); q.operation = op; [L.new(v, q.inputs[i]) if not isinstance(v, (int, float)) else setattr(q.inputs[i], 'default_value', v) for i, v in enumerate((a, b))]; return q.outputs[0]
            u = M('SUBTRACT', M('FRACT', M('ADD', M('DIVIDE', s.outputs[0], 50.), phase), 0), .5); v = M('SUBTRACT', M('FRACT', s.outputs[1], 0), .5); d = M('SQRT', M('ADD', M('POWER', M('MULTIPLY', u, 50.), 2), M('POWER', M('MULTIPLY', v, 2 * math.hypot(pas / 2, H)), 2)), 0); k = M('GREATER_THAN', d, 11.5); t = n.nodes.new('ShaderNodeBsdfTransparent'); x = n.nodes.new('ShaderNodeMixShader'); L.new(k, x.inputs[0]); L.new(t.outputs[0], x.inputs[1]); L.new(n.nodes['Principled BSDF'].outputs[0], x.inputs[2]); L.new(x.outputs[0], n.nodes['Material Output'].inputs[0])
        return m
    mb, mk = carton('carton-blanc', '#e9e9e4', 0., True), carton('carton-kraft', '#a98763', .5, False); A = bruit(77, 1.8, 2, 14)
    jy, jz = r.normal(0, 1.3, 2 * plis + 1), r.normal(0, 1.5, 2 * plis + 1)
    for nom, m, dz, dx in (('kraft', mk, 0, 1.2), ('blanc', mb, 4.2, 0)):
        p = [(-plis * pas / 2 + i * pas / 2 + jy[i] * (0 < i < 2 * plis), (0 if i % 2 == 0 else H + jz[i]) + dz + 1) for i in range(2 * plis + 1)]; lg = math.hypot(pas / 2, H); Y, Z, V = [], [], []
        for i in range(2 * plis): t = np.linspace(0, 1, 16)[:-1] if i < 2 * plis - 1 else np.linspace(0, 1, 16); Y += list(p[i][0] + (p[i + 1][0] - p[i][0]) * t); Z += list(p[i][1] + (p[i + 1][1] - p[i][1]) * t); V += list((i + t) / 2 + .0)
        Y, Z, V = map(np.array, (Y, Z, V)); f = lambda a: np.convolve(np.pad(a, 1, 'edge'), (.2, .6, .2), 'valid'); Y, Z = f(Y), f(Z); X = np.linspace(-W / 2, W / 2, 90); XX, YY = np.meshgrid(X, Y); ZZ = Z[:, None].repeat(90, 1) + .6 * l(A, XX, YY * 3); P = np.stack([XX + dx, YY + .9 * l(A, XX + 50, YY * 2), np.maximum(ZZ, .5)], -1); O.append(nappe(nom, P, m, .8, np.stack([XX, V[:, None].repeat(90, 1) + (.5 if nom == 'blanc' else 0)], -1), 1.))
    return O
def filtres(x=0, y=0, rot=0): O = poser(fibre_verre(), -130, 120, 6); O += poser(carton_plisse(), 274, -142, -62); return poser(O, x, y, rot)

# ---------- 5. serviette de réveil : barquette bleue, rouleaux, pince, film ; pile de non-tissés pliés ----------
def superrect(a, b, r, n=26):
    p = []
    for sx, sy, t0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)): t = np.radians(t0 + np.linspace(0, 90, n)); p += list(zip(sx * (a - r) + r * np.cos(t), sy * (b - r) + r * np.sin(t)))
    return np.array(p)
def barquette(L=236., l_=158., h=30., mat=None):
    """Thermoformée : fond, flancs ondulés, rebord plat retourné."""
    N = 26; q = [(-16, .8, 0), (-11, .5, 0), (-9, 2.5, 0), (-3, h - 5, 1), (-1.5, h - 1, .3), (0, h, 0), (6, h, 0), (7.6, h - .6, 0), (8, h - 3.2, 0)]; R = []; k = np.arange(4 * N)
    for d, z, on in q: P = superrect(L / 2 + d, l_ / 2 + d, 20 + d * .6, N); R.append(np.c_[P, np.full(len(P), z)])
    pr = np.array(R); s = np.linspace(0, len(q) - 1, 60); i = np.minimum(s.astype(int), len(q) - 2); f = (s - i)[:, None, None]; P = pr[i] * (1 - f) + pr[i + 1] * f; # plus de points sur le tour, avec ondes sur les flancs
    M = 900; per = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[P[0, :, :2], P[0, :1, :2]], axis=0).T))]; u = np.linspace(0, per[-1], M); W = np.stack([np.stack([np.interp(u, per, np.r_[P[j, :, c], P[j, 0, c]]) for c in range(3)], -1) for j in range(60)]); c = W[:, :, :2]; di = c / np.linalg.norm(c, axis=-1, keepdims=True); z = W[:, :, 2:]; o = np.clip((z - 3) / 6, 0, 1) * np.clip((h - 4 - z) / 6, 0, 1) * (np.arange(60) < 26)[:, None, None]; W[:, :, :2] += di * o * 1.5 * np.sin(u / per[-1] * 2 * math.pi * 46)[None, :, None]
    fond = np.array([np.concatenate([W[0, :, :2] * t, np.full((M, 1), .8)], 1) for t in np.linspace(.02, .98, 8)]); m = mat or S.matiere('barquette', '#16296b', rug=.3, vari=.05, grain=.06, ior=1.49); return nappe('barquette', np.concatenate([fond, W]), m, .7)
def eponge(nom, P, N, mat, k, long=1.5, ray=.055, graine=1):
    """Bouclettes humides : petites boucles couchées sur une surface P (points) de normales N."""
    r = np.random.default_rng(graine); i = r.integers(0, len(P), k); p, n = P[i], N[i]; a = r.normal(size=(k, 3)); a -= (a * n).sum(1, keepdims=True) * n; a /= np.linalg.norm(a, axis=1, keepdims=True); t = np.linspace(0, math.pi, 7); lo = r.uniform(.6, 1.2, k) * long; q = p[:, None] + n[:, None] * (np.sin(t) * .75)[None, :, None] * lo[:, None, None] + a[:, None] * ((1 - np.cos(t)) * .42)[None, :, None] * lo[:, None, None]; return fils(nom, list(q), ray, mat)
def rouleaux_serviette(n, pas, L, h, mat, graine=3):
    r = np.random.default_rng(graine); O = []; A = bruit(41, 1.8, 2, 16); PP, NN = [], []; K, M = 72, 110
    for k in range(n):
        rx, rz = pas * .56 * r.uniform(.96, 1.06), h * r.uniform(.46, .52); y0 = (k - (n - 1) / 2) * pas + r.normal(0, .8); u = np.linspace(-1, 1, M); a = np.linspace(0, 2 * math.pi, K); e = np.sqrt(np.clip(1 - np.abs(u) ** 26, 0, 1)); X = (u * L / 2 * r.uniform(.96, 1.0))[:, None] + 0 * a[None]; g = 1 + .05 * l(A, X * 1.3 + 90 * k, a[None] * 14) + .035 * (np.mod(a[None] - (.9 + .5 * k), 2 * math.pi) < .55); Y = y0 + rx * e[:, None] * np.cos(a)[None] * g + 1.6 * np.sin(X / 40 + k); Z = 1.5 + rz + rz * e[:, None] * np.sin(a)[None] * g; P = np.stack([X, Y, Z], -1); o = nappe('serviette%d' % k, P, mat, 0, np.stack([X, a[None].repeat(M, 0) * 18], -1), 18); O.append(o)
        du, da = np.gradient(P, axis=0), np.gradient(P, axis=1); nn = np.cross(da, du); nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-9); nn = np.where((nn * (P - np.array([0, y0, 1.5 + rz]))).sum(-1, keepdims=True) < 0, -nn, nn); c = P[..., 2] > 1.5 + rz * .7; PP.append(P[c]); NN.append(nn[c])
    O.append(eponge('bouclettes', np.concatenate(PP), np.concatenate(NN), mat, 65000, 1.7, .06, graine)); return O
def pince(mat, L=128.):
    """Pince moulée : deux bras courbes, ressort au bout, dents et butées."""
    O = []; t = np.linspace(0, 1, 60)
    for sg in (-1, 1):
        x = -L / 2 + L * t; y = sg * (2.0 + 16.5 * np.sin(np.pi * .74 * t) ** .9); b = 2.4 + 2.2 * np.sin(np.pi * t) ** .7 - 1.0 * t; hz = 2.6 - .7 * t; nx, ny = -np.gradient(y), np.gradient(x); q = np.hypot(nx, ny); nx, ny = nx / q, ny / q; V = []; a = np.linspace(0, 2 * math.pi, 21)
        for c in a: k = np.sign(math.cos(c)) * abs(math.cos(c)) ** .5; w = np.sign(math.sin(c)) * abs(math.sin(c)) ** .5; V.append(np.stack([x + nx * b * k * .62, y + ny * b * k * .62, hz * w], -1))
        O.append(nappe('bras', np.array(V), mat, 0)); i = 20
        for j in range(5): c = 44 + j * 3; O.append(S.boite('dent', 1.0, 2.0, 3.0, .3, mat, (x[c], y[c] - sg * 1.6, 0)))
        O.append(S.boite('butee', 9, 4.2, 3.6, .8, mat, (x[31], y[31] - sg * (2.6 + (sg > 0) * 1.2), 0)))
    O.append(S.boite('talon', 9, 7.5, 4.6, 1.6, mat, (-L / 2 + 1, 0, 0))); return O
def pile_pliee(W=205., D=150., nb=26, pas=3.1, mat=None, graine=12):
    """Non-tissés blancs pliés en deux, un peu ouverts, comme sur la photo du catalogue."""
    m = mat or mat_viscose('nt-pile', '#f3f3f0'); r = np.random.default_rng(graine); O = []; A = bruit(51, 2.2, 1, 7)
    for k in range(nb):
        z = .5 + k * pas; g = k / nb; q = [(-D / 2 + r.normal(0, 1.6), z), (D / 2 - 1, z)] + arc(D / 2 - 1, z + .75, .75, -90, 90, 8) + [(0, z + 1.6 + .3 * g), (-D / 2 + r.normal(0, 1.6), z + 2.0 + .3 * g)]; o, P = bande('nt%d' % k, q, W + r.normal(0, .8), m, .5, 2.0 if k < nb - 2 else 1.0, 60 + k, .28 + .12 * g, .16, tuile=60, decal=r.normal(0, 1.0), poil=140 if k % 2 else 200)
        for i in o: i.rotation_euler.z = math.radians(r.normal(0, .5))
        O += o
    # onde commune : la pile n'est pas un pavé
    for o in O:
        if o.type == 'MESH': v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); a = v * 1000; v[:, 2] += (a[:, 2] / (nb * pas)) ** 1.3 * (3.2 * np.sin(a[:, 0] / 62 + .6) + 2.4 * l(A, a[:, 0], a[:, 1]) + 5.5 * np.exp(-((a[:, 1] - 12) / 26) ** 2)) / 1000; o.data.vertices.foreach_set('co', v.ravel())
    return O
def serviette_reveil(x=0, y=0, rot=0):
    eb = S.matiere('eponge', '#f2f2ef', rug=.85, vari=0, sss=.12, echelle_sss=2, relief=('microfibre.png', .7, .6, 1.)); bl = S.matiere('pince', '#1c3a93', rug=.32, vari=.05, grain=.05); O = [barquette()]
    s = rouleaux_serviette(8, 28.0, 145, 33, eb)
    for o in s: o.rotation_euler.z = math.pi / 2
    p = poser(pince(bl), 14, 8, 62, 38.5); O += s + p
    lis = lambda a, b, t: (lambda u: u * u * (3 - 2 * u))(np.clip((t - a) / (b - a), 0, 1)); f = lambda X, Y: 33.5 + 6.5 * lis(118, 40, np.abs(X)) * lis(79, 30, np.abs(Y)); W, D = 256, 178; X, Y = np.meshgrid(np.linspace(-W / 2, W / 2, 330), np.linspace(-D / 2, D / 2, 230)); rc = 32.; gx, gy = np.maximum(np.abs(X) - W / 2 + rc, 0), np.maximum(np.abs(Y) - D / 2 + rc, 0); gm = np.maximum(gx, gy) / np.maximum(np.hypot(gx, gy), 1e-6); gm = np.where((gx > 0) & (gy > 0), gm, 1); X, Y = np.sign(X) * (np.abs(X) - gx * (1 - gm)), np.sign(Y) * (np.abs(Y) - gy * (1 - gm)); A = bruit(61, 1.4, 3, 40); an = np.arctan2(np.abs(Y) - D / 2 + 2, np.abs(X) - W / 2 + 2); dc = np.hypot(np.abs(X) - W / 2, np.abs(Y) - D / 2); bd = np.where((gx > 0) & (gy > 0), rc - np.maximum(gx, gy), np.minimum(W / 2 - np.abs(X), D / 2 - np.abs(Y))); Z = f(X, Y) + .5 * np.exp(-dc / 26) * np.sin(an * 15) * np.clip(dc / 9, 0, 1) + .35 * (1 - np.abs(np.tanh(1.4 * l(A, X, Y)))) ** 3; Z = np.where(bd < 3, np.minimum(Z, 31.5) - (3 - bd) * 1.1, Z); O.append(nappe('film', np.stack([X, Y, Z], -1), mat_film('film-tendu', .03, .05), 0)); O = poser(O, -138, -34, 50)
    O += poser(pile_pliee(), 122, 40, -46); return poser(O, x, y, rot)

# ---------- 6. kit confort : pochette, masque, bas, brosse, dentifrice, bouchons ----------
def kit_confort(x=0, y=0, rot=0):
    O = []; r = np.random.default_rng(3); A = bruit(71, 1.9, 2, 18)
    # bas de contention, tricot côtelé brun, pliés
    mb = S.matiere('tricot', '#5a3329', rug=.9, vari=0); n = mb.node_tree; L = n.links; b = n.nodes['Principled BSDF']; b.inputs['Sheen Weight'].default_value = .25; tc = n.nodes.new('ShaderNodeTexCoord'); mp = n.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 1, 1); L.new(tc.outputs['UV'], mp.inputs[0]); w = n.nodes.new('ShaderNodeTexWave'); w.wave_type = 'BANDS'; w.bands_direction = 'X'; w.inputs['Scale'].default_value = 5.5; w.inputs['Distortion'].default_value = .25; w2 = n.nodes.new('ShaderNodeTexWave'); w2.bands_direction = 'Y'; w2.inputs['Scale'].default_value = 7; w2.inputs['Distortion'].default_value = .3; L.new(mp.outputs[0], w.inputs[0]); L.new(mp.outputs[0], w2.inputs[0]); mu = n.nodes.new('ShaderNodeMath'); mu.operation = 'MULTIPLY_ADD'; mu.inputs[1].default_value = .35; L.new(w2.outputs[1], mu.inputs[0]); L.new(w.outputs[1], mu.inputs[2]); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = 1; u.inputs['Distance'].default_value = S.mm(.7); L.new(mu.outputs[0], u.inputs['Height']); L.new(u.outputs[0], b.inputs['Normal']); cr = n.nodes.new('ShaderNodeMixRGB'); cr.inputs[1].default_value = S.hexa('#3a1d17'); cr.inputs[2].default_value = S.hexa('#6d4133'); L.new(mu.outputs[0], cr.inputs[0]); L.new(cr.outputs[0], b.inputs['Base Color'])
    for k in range(2): q = [(-104 + 2 * k, 1.2 + 4.6 * k), (102, 1.2 + 4.6 * k)] + arc(102, 2.3 + 4.6 * k, 1.1, -90, 90, 8) + [(-103 + 3 * k, 3.5 + 4.6 * k)]; o, _ = bande('bas%d' % k, q, 96, mb, 1.7, 1., 80 + k, .35, .2, tuile=20, decal=2 * k, poil=700, rp=.02, lp=(.5, 2)); O += poser(o, 10, 0, -4)
    # masque de sommeil, satin prune
    ms = S.matiere('satin', '#55303b', rug=.56, vari=.04, grain=.35, grain_taille=.45); bb = ms.node_tree.nodes['Principled BSDF']; bb.inputs['Anisotropic'].default_value = .6; bb.inputs['Sheen Weight'].default_value = .5; bb.inputs['Specular IOR Level'].default_value = .3; t = np.linspace(0, 2 * math.pi, 361); c = np.stack([98 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .86, 43 * np.sin(t) * (1 - .06 * np.cos(2 * t))], 1); c[:, 1] += np.where(c[:, 1] < 0, 24 * np.exp(-(c[:, 0] / 17) ** 2), 0) - 4 * np.exp(-(c[:, 0] / 60) ** 2) * (c[:, 1] > 0)
    R_ = np.linspace(0, 1, 70)[:, None]; P = np.stack([c[None, :, 0] * R_, (c[None, :, 1] - 6) * R_ + 6, 0 * R_ + 0 * c[None, :, 0]], -1); d = 1 - R_; P[..., 2] = 1.6 + 6.5 * (1 - R_ ** 3.2) + .9 * l(A, P[..., 0] * 1.4, P[..., 1] * 1.4) * np.clip(d * 6, 0, 1) + .5 * np.sin(np.arctan2(P[..., 1], P[..., 0]) * 34) * np.exp(-((R_ - .9) / .07) ** 2); O2 = [nappe('masque', P, ms, .8)]; bz = np.array([[c[i, 0], c[i, 1], 2.2] for i in range(0, 360, 2)]); O2.append(S.tube('biais', [tuple(v) for v in bz[::3]], 1.9, S.matiere('biais', '#432430', rug=.6, vari=0, grain=.4), ferme=True, res=8))
    el = [(82, 8, 2.5), (128, 30, 2.5), (110, 66, 2.5), (20, 78, 2.5), (-90, 68, 2.5), (-124, 34, 2.5), (-78, 6, 2.5)]; q = np.array(el); tt = np.linspace(0, 6, 220); from_ = lambda i: np.interp(tt, range(7), q[:, i]); e = np.stack([from_(0), from_(1)], 1); k7 = np.ones(41) / 41; e = np.stack([np.convolve(np.pad(e[:, i], 20, 'edge'), k7, 'valid') for i in (0, 1)], 1); g = np.gradient(e, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True); N_ = np.stack([-g[:, 1], g[:, 0]], 1); tw = np.linspace(-1, 1, 7); PE = np.stack([np.stack([e[:, 0] + N_[:, 0] * 3.2 * v, e[:, 1] + N_[:, 1] * 3.2 * v, 1.5 + .9 * np.sin(np.linspace(0, 9, 220))], -1) for v in tw]); O2.append(nappe('elastique', PE, S.matiere('elastique', '#33212a', rug=.8, vari=0, grain=.5), .9)); O += poser(O2, -95, 62, 17, 8)
    # brosse à dents
    bl = S.matiere('brosse', '#eef0ee', rug=.25, vari=.04, sss=.2, echelle_sss=3); s = np.linspace(0, 1, 90); xb = -88 + 176 * s; la = np.interp(s, [0, .05, .3, .52, .66, .78, .82, .95, 1], [2, 5.2, 6.2, 5.2, 3.0, 2.8, 5.4, 5.6, 2.5]); ha = np.interp(s, [0, .05, .4, .7, .8, 1], [1.5, 2.6, 3.2, 2.2, 2.2, 1.6]); zb = 4 + 2.2 * np.sin(s * 3.1); a = np.linspace(0, 2 * math.pi, 33); sg = lambda v: np.sign(v) * np.abs(v) ** .7; P = np.stack([xb[:, None] + 0 * a[None], la[:, None] * sg(np.cos(a))[None], zb[:, None] + ha[:, None] * sg(np.sin(a))[None]], -1); B = [nappe('manche', P, bl, 0)]; F = []
    for i in range(10):
        for j in range(4):
            for k in range(34): u_, v_ = r.normal(0, .55, 2); x0, y0 = 58 + i * 2.7 + u_ * .8, -3.9 + j * 2.6 + v_ * .7; F.append(np.array([[x0, y0, 7.0], [x0 + u_ * .1, y0 + v_ * .1, 12], [x0 + u_ * .5, y0 + v_ * .5, 17 + (j in (0, 3)) * .5]]))
    B.append(fils('poils-brosse', F, .10, S.matiere('nylon', '#fafafa', rug=.5, vari=0))); O += poser(B, 98, -14, 74)
    # dentifrice : tube blanc, sans texte
    s = np.linspace(0, 1, 60); a = np.linspace(0, 2 * math.pi, 65); w_, h_ = 11.5 + 4.5 * s, 11.0 * (1 - s ** 1.6) + .5; P = np.stack([-34 + 78 * s[:, None] + 0 * a[None], w_[:, None] * sg(np.cos(a))[None] ** 1, np.maximum(h_[:, None] * (1 + np.sin(a)[None]) * .98 + .5 + .5 * l(A, s[:, None] * 90, a[None] * 12) * (s[:, None] < .9), .3)], -1); tb = S.matiere('tube', '#f0f1ef', rug=.28, vari=.04, sss=.15, echelle_sss=2); D = [nappe('tube', P, tb, 0), S.boite('soudure', 8, 32.5, 1.0, .35, tb, (47, 0, 1.0))]; ca = S.tour('bouchon', S.arrondir([(0, 0), (6.5, 0), (8.6, 1.5), (8.2, 15), (0, 15)], .9, 4), S.pehd('bouchon', '#e9ebe9', .35), 128, onde=lambda q, rr, zz: rr - (.35 * (math.cos(q * 26) > 0) if rr > 7 else 0)); ca.rotation_euler = (0, -math.pi / 2, 0); ca.location = (S.mm(-34), 0, S.mm(11)); D.append(ca); O += poser(D, 142, 28, 78)
    # bouchons d'oreille : mousse, forme de balle
    mj = S.matiere('mousse-bo', '#e3a63a', rug=.95, vari=0, sss=.3, echelle_sss=2, grain=1., grain_taille=.7)
    for i, (px, py, ro) in enumerate(((22, -66, 28), (66, -88, -40))): o = S.tour('bouchon-oreille', S.arrondir([(0, 0), (6.4, 0), (5.6, 14), (4.6, 21), (0, 24)], [0, 1.2, 5, 4, 0], 6), mj, 96); o.rotation_euler = (math.pi / 2 - .05, 0, math.radians(ro)); o.location = (S.mm(px), S.mm(py), S.mm(6.6 + 9.4)); O.append(o)
    # pochette transparente à pression, dessous
    W, H = 232, 176; X, Y = np.meshgrid(np.linspace(-W / 2, W / 2, 290), np.linspace(-H / 2, H / 2, 220)); Z = .5 + .35 * np.abs(l(A, X, Y)) + 1.6 * np.clip(1 - np.hypot(X - W / 2, Y + H / 2) / 50, 0, 1) ** 2; mf = mat_film('pochette', .07, .10, (.93, .95, .95, 1)); PO = [nappe('pochette', np.stack([X, Y, Z], -1), mf, .25), nappe('pochette2', np.stack([X[:180] + .6, Y[:180], Z[:180] + .9], -1), mf, .25)]; bo = S.pehd('pression', '#e4e8e8', .3); k = S.tour('pression', S.arrondir([(0, 0), (6.5, 0), (6.5, 1.6), (3.6, 2.1), (3.2, 3.0), (0, 3.0)], .6, 4), bo, 96); k.location = (S.mm(-60), S.mm(-H / 2 + 22), S.mm(1.8)); PO.append(k); O += poser(PO, -76, -58, 9); return poser(O, x, y, rot)

# ---------- 7. scellés : barrettes rouge et bleu clair, câbles à bloc rouge ----------
CHIF = {'0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgedc', '7': 'abc', '8': 'abcdefg', '9': 'abcdfg'}
def numero(t, x, y, z, h, mat, ep=.16, vertical=False):
    """Numéro frappé par points, en vrais petits points d'encre."""
    f = bpy.data.curves.new('num', 'FONT'); f.body = t; f.size = S.mm(h * 1.4); f.align_x = 'CENTER'; f.align_y = 'CENTER'; f.extrude = S.mm(.03); f.space_character = 1.12; o = bpy.data.objects.new('num', f); bpy.context.scene.collection.objects.link(o); o.location = (S.mm(x), S.mm(y), S.mm(z)); o.data.materials.append(mat)
    if vertical: o.rotation_euler.z = math.pi / 2
    return o
def plaque(nom, C, e, mat, z=0, b=.45): return S.extrusion(nom, [tuple(p) for p in C], e, mat, b, z)
def tige(nom, P, mat, perles=True, r0=1.1, debut=26):
    """Tige en chapelet : une perle tous les 3,1 mm, lisse près de la plaquette, picots au départ. P (n, 3)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.arange(0, d[-1], .22); Q_ = np.stack([np.interp(s, d, P[:, i]) for i in range(3)], 1); per = 3.1; f = np.abs(np.sin(np.pi * s / per)); R = np.where(s > debut, r0 * (.72 + .62 * f ** .8), r0 * (1.35 - .3 * np.clip(s / debut, 0, 1))); R = R * np.clip((d[-1] - s) / 5 + .25, 0, 1) ** .6 if perles else R; g = np.gradient(Q_, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True); up = np.array([0, 0, 1.]); n1 = np.cross(g, up); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(n1, g); a = np.linspace(0, 2 * math.pi, 15); return nappe(nom, Q_[:, None] + R[:, None, None] * (n1[:, None] * np.cos(a)[None, :, None] + n2[:, None] * np.sin(a)[None, :, None]), mat, 0)
def courbe_libre(x0, y0, L, derive, graine, z=1.6):
    r = np.random.default_rng(graine); t = np.linspace(0, 1, 120); return np.stack([x0 + derive * t ** 1.8 + 1.6 * np.sin(3.5 * t + r.uniform(0, 6)) * t, y0 - L * t, z + r.uniform(.2, 1.6) * np.sin(np.pi * t) ** 2 + 0 * t], 1)
def barrette(n, W, H, mat, enc, num0, L=235., pointe=True, coul2=None, graine=1, derive=(-6, 0, 7)):
    O = []; r = np.random.default_rng(graine); g = W + 1.3
    for k in range(n):
        cx = (k - (n - 1) / 2) * g; w = W / 2
        if pointe: C = S.arrondir([(cx - w, H), (cx + w, H), (cx + w, H * .28), (cx + 4.2, 1.5), (cx + 2, -3), (cx - 2, -3), (cx - 4.2, 1.5), (cx - w, H * .28)], [1.4, 1.4, 2.5, 5, 1.2, 1.2, 5, 2.5], 5, True)
        else: C = S.arrondir([(cx - w * .82, H), (cx + w * .82, H), (cx + w, 9), (cx + w * .72, 1.5), (cx + 1.6, -3.4), (cx - 1.6, -3.4), (cx - w * .72, 1.5), (cx - w, 9)], [1.6, 1.6, 8, 6, 1, 1, 6, 8], 6, True)
        O.append(plaque('plaquette', C, 1.5, mat, .6)); yb = 8.5; O.append(S.tour('bague', S.arrondir([(1.9, 2.0), (2.3, 3.7), (4.4, 3.7), (5.6, 2.0)], .5, 4), mat, 72)); O[-1].location = (S.mm(cx), S.mm(yb), 0); q = S.tour('trou', [(0, 2.16), (1.95, 2.16)], S.matiere('noir', '#14100f', rug=.8, vari=0) if 'noir' not in bpy.data.materials else bpy.data.materials['noir'], 48); q.location = (S.mm(cx), S.mm(yb), 0); O.append(q)
        O.append(tige('tige', courbe_libre(cx, -2.5, L - H, derive[k % len(derive)] + r.normal(0, 1), graine * 10 + k), mat))
        if k < n - 1:
            for yp in (H - 5, H * .45): O.append(S.boite('pont', 2.2, 1.5, 1.0, .3, mat, (cx + g / 2, yp, 1.35)))
        O.append(numero('%06d' % (num0 + k), cx, H * .60, 2.12, 2.9 if pointe else 2.2, enc)); O.append(S.boite('zone', W * .72, .35, .05, .02, enc, (cx, H * .78, 2.12)))
    return O
def cable(W, H, L, d, mat_bloc, acier, clair, num, graine=1, derive=-10):
    """Bloc d'aluminium anodisé et câble : 7 torons de 7 fils en hélice."""
    O = [S.boite('bloc', W, H, d * 2.1, .9, mat_bloc, (0, H / 2, d * 1.05))]; O.append(numero(num, -W * .16, H / 2, d * 2.1 + .03, 3.4, clair, vertical=True)); O.append(numero('STECANOTIS', W * .16, H / 2, d * 2.1 + .03, 2.3, clair, vertical=True)); P = courbe_libre(W * .3, 1, L - H, derive, graine, d * .62 + .3); dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.arange(0, dd[-1], .5); q = np.stack([np.interp(s, dd, P[:, i]) for i in range(3)], 1); g = np.gradient(q, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True); n1 = np.cross(g, [0, 0, 1.]); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(n1, g); F = []; R = d / 2; r = np.random.default_rng(graine); rt = R * .34
    for i in range(7):
        ph = 2 * math.pi * i / 6 + s / (d * 6.2) * 2 * math.pi; rc = 0 if i == 6 else R - rt
        for j in range(7): p2 = 2 * math.pi * j / 6 - s / (d * 2.7) * 2 * math.pi; rf = 0 if j == 6 else rt * .66; fin = np.clip((s - s[-1] + 5) / 5, 0, 1) ** 2 * r.uniform(0, 1.1); a, b = rc * np.cos(ph) + rf * np.cos(p2) , rc * np.sin(ph) + rf * np.sin(p2); F.append(q + n1 * (a * (1 + fin))[:, None] + n2 * (b * (1 + fin * .6))[:, None])
    for f in F: f[:, 2] = np.maximum(f[:, 2], .1)
    O.append(fils('cable', F, rt * .335, acier)); return O
def scelles(x=0, y=0, rot=0):
    ro = S.matiere('pp-rouge', '#c93226', rug=.34, vari=.05, sss=.35, rayon=(1, .25, .15), echelle_sss=2.2, grain=.08); bl = S.matiere('pp-bleu', '#5bb4d0', rug=.34, vari=.05, sss=.35, rayon=(.4, .9, 1), echelle_sss=2.2, grain=.08); al = S.matiere('alu-rouge', '#8c1a2b', rug=.36, metal=.55, vari=.06, grain=.12, grain_taille=.25); ac = S.matiere('acier', '#e2e4e4', rug=.36, metal=.75, vari=0); en = S.matiere('encre', '#23191a', rug=.6, vari=0); cl = S.matiere('gravure', '#e6c9cc', rug=.6, vari=0); O = []
    O += poser(cable(38, 31, 330, 5., al, ac, cl, '0000415', 3, -16), -128, 82, 3); O += poser(cable(26, 25, 285, 3.2, al, ac, cl, '0000732', 5, -6), -78, 86, -2); O += poser(barrette(3, 20, 39, ro, en, 204817, 235), -10, 76, 1.5); O += poser(barrette(3, 17.5, 33, bl, en, 716250, 235, False, graine=4, derive=(-3, 5, 12)), 78, 79, -3); return poser(O, x, y, rot)

SC = {  # taille de lumière, cible, distance, focale, azimut, hauteur, force
    'tampon-collant': (tampon_collant, 460, (2, 2, 10), 2100, 138, -22, 38, .44), 'couverture': (couverture, 470, (4, 0, 14), 2300, 142, -22, 38, .37), 'absorbants': (absorbants, 760, (58, 20, 110), 3600, 126, -22, 15, .36), 'filtres': (filtres, 780, (58, -20, 72), 3600, 108, -22, 18, .36),
    'serviette-reveil': (serviette_reveil, 520, (-8, 0, 24), 2300, 142, -22, 38, .38), 'kit-confort': (kit_confort, 420, (-61, -28, 6), 2000, 144, -22, 50, .36), 'scelles': (scelles, 400, (-22, -42, 2), 2000, 156, -12, 60, .34)}
if __name__ == '__main__':
    so = os.path.abspath(S.arg('sortie', os.path.join(_R, 'sorties', 'essai.png'))); mo = S.arg('modele', 'couverture'); f, t, c, d, fo, az, ha, fc = SC[mo]
    S.debut(monde=S.arg('monde', .3)); f(); S.sol(); S.lumieres(t, S.arg('force', fc)); bpy.context.view_layer.update(); print('POINTS', mo, sum(len(o.data.vertices) for o in bpy.data.objects if o.type == 'MESH'))
    if not S.arg('sec', 0): S.photo(cible=(c[0] + S.arg('vx', 0.), c[1] + S.arg('vy', 0.), c[2]), distance=d, azimut=az, hauteur=ha, focale=fo * S.arg('zoom', 1.), f=18)
