"""Scène 5 : le panneau poncé (sale / propre) et le tampon Tack Rag.
--modele panneau   : calcule d'un coup <sortie>-propre et <sortie>-sale (même caméra, même lumière, même panneau)
--modele tack      : le tampon de gaze écrue, vu à la verticale, fond transparent
Hors Blender :  python objets/poussiere.py apercu        -> carte de densité seule (rapide)
                python objets/poussiere.py monter <brut> -> sorties/panneau-propre.png et panneau-sale.png
Le montage recopie le propre au pixel près partout où il n'y a pas de poussière (différence nulle)."""
import sys, os, math; import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
CHAMP = 600.0      # côté du panneau photographié, en mm
N = 2400           # cartes : 1 texel = 1 pixel de l'image finale
lisse = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# ---------- bruits par transformée de Fourier : aucune répétition, aucune grille visible ----------
def champ(n, beta, graine, bas=0, haut=None, etire=None):
    """Bruit de spectre 1/f^beta entre deux tailles (en périodes par image). etire = (angle, facteur) : traînées."""
    r = np.random.default_rng(graine); f = np.fft.fft2(r.normal(size=(n, n)).astype(np.float32)); k = np.fft.fftfreq(n) * n; X, Y = np.meshgrid(k, k)
    if etire: a, q = etire; X, Y = (X * math.cos(a) + Y * math.sin(a)) * q, (-X * math.sin(a) + Y * math.cos(a))
    d = np.hypot(X, Y); d[0, 0] = 1e9; g = d ** -beta
    if bas: g *= 1 - np.exp(-(d / bas) ** 4)
    if haut: g *= np.exp(-(d / haut) ** 2)
    g[0, 0] = 0; o = np.fft.ifft2(f * g).real; return ((o - o.mean()) / o.std()).astype(np.float32)
def ligne(m, graine, beta=.8):
    r = np.random.default_rng(graine); f = np.fft.rfft(r.normal(size=m)); k = np.arange(len(f)); k[0] = 1; o = np.fft.irfft(f * k ** -beta, m); return (o - o.mean()) / o.std()

def lire(c, x, y, cote=400.):
    """Lit un champ de bruit en (x, y) mm, en bilinéaire, avec répétition."""
    n = c.shape[0]; u, v = (x / cote * n) % n, (y / cote * n) % n; i, j = np.floor(u).astype(int) % n, np.floor(v).astype(int) % n; fx, fy = u - np.floor(u), v - np.floor(v); i1, j1 = (i + 1) % n, (j + 1) % n
    return (c[j, i] * (1 - fx) + c[j, i1] * fx) * (1 - fy) + (c[j1, i] * (1 - fx) + c[j1, i1] * fx) * fy
def cartes(n=N, graine=11):
    """(couverture 0-1, relief, densité) : un voile fin presque continu, sans traînée ni motif. Le panneau se devine entre les grains.
    Du texte sombre est posé dessus : contraste local faible, encore plus dans le tiers du haut. Lignes vers le haut (y croissant)."""
    G = champ(n, 2.4, graine, haut=4); M = champ(n, 1.3, graine + 1, bas=5, haut=60)                          # deux ou trois variations très douces, puis à peine nuageux
    P = champ(n, .75, graine + 2, bas=60, haut=420); F = champ(n, .2, graine + 4, bas=330, haut=900)          # paquets de 1,5 à 10 mm ; grains de 0,5 à 1,8 mm
    y = np.linspace(0, 1, n, dtype=np.float32)[:, None]; calme = 1 - .45 * lisse(.52, .72, y); d = .745 + .066 * G * calme + (.030 * M + .026 * champ(n, 1.0, graine + 9, bas=14, haut=190)) * calme + .03 * lisse(.52, .72, y)
    bruit = .60 * F + .55 * P; couv = lisse(.02, 1.02, d + bruit * .080 * calme * (1.35 - d) * 1.9)
    relief = .40 * d + .017 * P + .012 * F + .012 * M; return couv.astype(np.float32), relief.astype(np.float32), d.astype(np.float32)

def rayures(n=N, graine=5):
    """Fines rayures de ponceuse orbitale : petits arcs, plus quelques longs traits de cale à poncer."""
    r = np.random.default_rng(graine); H = np.zeros(n * n, np.float32)
    def poser(x, y, v):
        i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - i, y - j
        for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ok = (i + di >= 0) & (i + di < n) & (j + dj >= 0) & (j + dj < n); H[:] += np.bincount((j + dj)[ok] * n + (i + di)[ok], (w * v)[ok], n * n).astype(np.float32)
    px = n / CHAMP
    for lot in range(4):
        m = 260; cx, cy = r.uniform(-60, 660, (2, m, 1)) * px; ra = r.uniform(14, 75, (m, 1)) * px; a0 = r.uniform(0, 6.283, (m, 1)); da = r.uniform(.6, 2.2, (m, 1)); t = np.linspace(0, 1, 420)[None]; a = a0 + da * t
        poser((cx + ra * np.cos(a)).ravel(), (cy + ra * np.sin(a)).ravel(), (.45 * r.uniform(.1, .9, (m, 1)) ** 2.5 * np.sin(np.pi * t) ** .5 * np.ones_like(a)).ravel())
    m = 11000; x0, y0 = r.uniform(-40, 640, (2, m, 1)) * px; an = math.radians(-24) + r.normal(0, .06, (m, 1)); L = r.uniform(50, 330, (m, 1)) * px; t = np.linspace(-.5, .5, 1400)[None]
    poser((x0 + L * t * np.cos(an)).ravel(), (y0 + L * t * np.sin(an)).ravel(), (r.uniform(.1, .95, (m, 1)) ** 3 * np.sin(np.pi * (t + .5)) ** .6 * .6).ravel())
    return np.clip(H.reshape(n, n), 0, 1.6) / 1.6

# ---------- hors Blender ----------
def _hors():
    import cv2; S = os.path.join(R, 'sorties')
    if sys.argv[1] == 'apercu':
        c, h, d = cartes(); gx = np.gradient(h, axis=1); gy = np.gradient(h, axis=0); om = np.clip(1 + 5 * (gx - gy), .3, 1.7); p = np.array([42, 49, 44]) / 255; q = np.array([188, 201, 198]) / 255
        im = (p ** 2.2 * (1 - c[..., None]) + q ** 2.2 * c[..., None] * om[..., None]) ** (1 / 2.2); im = (im[::-1].clip(0, 1) * 255).astype(np.uint8); print('moyenne RVB', im.reshape(-1, 3).mean(0)[::-1].round(), 'zones nues', round(float((c < .004).mean()) * 100, 1), '%'); cv2.imwrite(S + '/_apercu.jpg', cv2.resize(im, (1200, 1200), interpolation=cv2.INTER_AREA)); cv2.imwrite(S + '/_apercu100.jpg', im[200:1100, 100:1300]); return
    b = sys.argv[2]; pr, sa = [cv2.imread(f'{S}/{b}-{k}.png', -1)[..., :3].astype(np.float32) / 257 for k in ('propre', 'sale')]
    # nuages moyens (15 à 250 px) adoucis pour ne pas évoquer le béton ; grains, fibres et grandes variations gardés ; puis moyenne calée sur la cible du plan
    lu = sa.mean(2); f1 = cv2.GaussianBlur(lu, (0, 0), 14, borderType=cv2.BORDER_REFLECT); f2 = cv2.GaussianBlur(lu, (0, 0), 260, borderType=cv2.BORDER_REFLECT); sa = sa * ((f2 / f1) ** .62)[..., None]
    fc = cv2.GaussianBlur(sa, (0, 0), 14, borderType=cv2.BORDER_REFLECT); rc = fc / fc.mean(2, keepdims=True); sa = sa * (rc.reshape(-1, 3).mean(0, dtype=np.float64).astype(np.float32) / rc)      # une seule teinte de poussière partout
    pr, sa = [i * (np.array(c, np.float32) / i.reshape(-1, 3).mean(0, dtype=np.float64)).astype(np.float32) for i, c in ((pr, (42, 49, 44)), (sa, (161, 174, 169)))]
    e = np.abs(pr - sa).max(2); m = cv2.GaussianBlur(e, (0, 0), 2.0); m = lisse(1.6, 4.5, m)[..., None]
    a = np.round(pr).clip(0, 255); s = np.round(pr * (1 - m) + sa * m).clip(0, 255); s = np.where(m == 0, a, s)
    for n_, i in (('panneau-propre', a), ('panneau-sale', s)):
        cv2.imwrite(f'{S}/{n_}.png', i.astype(np.uint8)); k = i.shape[0] // 2; mo = lambda z: '#%02x%02x%02x' % tuple(int(round(v)) for v in z.reshape(-1, 3).mean(0, dtype=np.float64)[::-1]); print(n_, i.shape, 'moyenne', mo(i), 'quarts', [mo(i[y:y + k, x:x + k]) for y in (0, k) for x in (0, k)], 'brûlé', round(float((i.min(2) >= 250).mean()) * 100, 3), '%')
    print('sans poussière, différence nulle :', round(float((m == 0).mean()) * 100, 1), '% de l’image ; écart max dans ces zones', float(np.abs(a - s).max(2)[m[..., 0] == 0].max(initial=0)))
if __name__ == '__main__' and 'bpy' not in sys.modules and len(sys.argv) > 1 and sys.argv[1] in ('apercu', 'monter'): _hors(); sys.exit()

# ---------- Blender ----------
import bpy; import studio as S
from mathutils import Vector
def carte(nom, a):
    h, w = a.shape; im = bpy.data.images.new(nom, w, h, alpha=False, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; q = np.ones((h, w, 4), np.float32); q[..., :3] = a[..., None]; im.pixels.foreach_set(q.ravel()); im.update(); im.pack(); return im
def camera_dessus(cote, cible=(0, 0)):
    """Caméra C : à la verticale exacte, sans perspective."""
    s = bpy.context.scene; c = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', c); s.collection.objects.link(o); s.camera = o; c.type = 'ORTHO'; c.ortho_scale = S.mm(cote); o.location = (S.mm(cible[0]), S.mm(cible[1]), 1.0); c.clip_start = .01; c.clip_end = 10
def rendre(chemin):
    s = bpy.context.scene
    if S.arg('sec', 0): print('A SEC', chemin); return
    s.render.filepath = os.path.abspath(chemin); bpy.ops.render.render(write_still=True); print('IMAGE', chemin)
def soleil(elev, azim, force, angle=5, coul=(1, .985, .96)):
    """Lumière lointaine : même force sur toute l'image. azim : d'où elle vient, 135 = en haut à gauche."""
    d = bpy.data.lights.new('soleil', 'SUN'); d.energy = force; d.angle = math.radians(angle); d.color = coul; o = bpy.data.objects.new('soleil', d); bpy.context.scene.collection.objects.link(o); e, a = math.radians(elev), math.radians(azim); o.rotation_euler = (-Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))).to_track_quat('-Z', 'Y').to_euler(); return o
ICO = None
def grumeaux(nom, P, taille, mat, graine=1, sub=1, plat=.62, z0=0.):
    """Un seul maillage pour des milliers de grains : icosphères cabossées, tournées, aplaties. P (n,2 ou 3) en mm, taille (n,) en mm."""
    r = np.random.default_rng(graine); bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1); o = bpy.context.object; v = np.array([p.co[:] for p in o.data.vertices], np.float32); f = np.array([p.vertices[:] for p in o.data.polygons], np.int32); bpy.data.objects.remove(o)
    n = len(P); k = len(v); q = r.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
    M = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(n, 3, 3)
    b = v[None] * (1 + r.normal(0, .2, (n, k, 1))) * r.uniform(.65, 1.25, (n, 1, 3)); b = np.einsum('nij,nkj->nki', M, b) * (taille[:, None, None] / 2); b[..., 2] *= plat; b[..., :2] += P[:, None, :2]; b[..., 2] += (P[:, 2] if P.shape[1] > 2 else z0)[..., None] + taille[:, None] * .5 * plat * .7 if P.shape[1] > 2 else z0 + taille[:, None] * .5 * plat * .7
    F = (f[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, 3); me = bpy.data.meshes.new(nom); me.vertices.add(n * k); me.vertices.foreach_set('co', (b / 1000).astype(np.float32).ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32)); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); me.materials.append(mat)
    o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o); return o
def fils(nom, L, rayon, mat, attr=None):
    """Vrais fils (courbes Cycles, section ronde). L : liste de tableaux (m,3) en mm ; rayon en mm (nombre ou liste de tableaux) ; attr : {nom: liste de tableaux}."""
    c = bpy.data.hair_curves.new(nom); t = [len(p) for p in L]; c.add_curves(t); A = np.concatenate(L).astype(np.float32) / 1000; c.attributes['position'].data.foreach_set('vector', A.ravel())
    ra = (np.full(len(A), rayon, np.float32) if np.isscalar(rayon) else np.concatenate(rayon).astype(np.float32)) / 1000; at = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT'); at.data.foreach_set('value', ra)
    for k, v in (attr or {}).items(): c.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.concatenate(v).astype(np.float32))
    c.materials.append(mat); o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); s = bpy.context.scene; s.render.hair_type = 'STRIP'; s.cycles_curves.shape = 'THICK'; return o
def mat_poudre(nom='poudre', coul='#d3d5ca'):
    m = S.matiere(nom, coul, rug=1, vari=0); b = m.node_tree.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .1; b.inputs['Diffuse Roughness'].default_value = 1; return m

def panneau(sortie):
    s = S.debut(transparent=False, monde=S.arg('monde', .25)); s.cycles.adaptive_threshold = .008; s.render.resolution_x = s.render.resolution_y = S.arg('w', N)
    couv, relief, dens = cartes(); C, H, Y = carte('couv', couv), carte('relief', relief), carte('ray', rayures()); T = carte('teinte', champ(N, 1.4, 77, haut=300) * .5 + .5)
    bpy.ops.mesh.primitive_plane_add(size=S.mm(CHAMP)); o = bpy.context.object; o.name = 'tole'; m = S.matiere('tole', '#31362e', rug=.42, vari=0); o.data.materials.append(m); n = m.node_tree; L = n.links; b = n.nodes['Principled BSDF']; b.inputs['Coat Weight'].default_value = 0; b.inputs['Specular IOR Level'].default_value = .42
    def tex(im): t = n.nodes.new('ShaderNodeTexImage'); t.image = im; t.interpolation = 'Cubic'; t.extension = 'EXTEND'; return t
    def mat(op, *v):
        q = n.nodes.new('ShaderNodeMath'); q.operation = op
        for i, x in enumerate(v):
            if isinstance(x, (int, float)): q.inputs[i].default_value = x
            else: L.new(x, q.inputs[i])
        return q.outputs[0]
    ty = tex(Y); tt = tex(T); u = n.nodes.new('ShaderNodeBump'); u.invert = True; u.inputs['Strength'].default_value = S.arg('rayure', .9); u.inputs['Distance'].default_value = S.mm(.05); L.new(ty.outputs[0], u.inputs['Height'])
    tc = n.nodes.new('ShaderNodeTexCoord'); po = n.nodes.new('ShaderNodeTexNoise'); po.inputs['Scale'].default_value = 700; po.inputs['Detail'].default_value = 3; L.new(tc.outputs['Object'], po.inputs['Vector']); u2 = n.nodes.new('ShaderNodeBump'); u2.inputs['Strength'].default_value = .10; u2.inputs['Distance'].default_value = S.mm(.06); L.new(po.outputs[0], u2.inputs['Height']); L.new(u.outputs[0], u2.inputs['Normal']); L.new(u2.outputs[0], b.inputs['Normal'])
    L.new(mat('ADD', mat('MULTIPLY', tt.outputs[0], .07), mat('ADD', mat('MULTIPLY', ty.outputs[0], .22), .33)), b.inputs['Roughness'])
    # lumière rasante, régulière d'un bord à l'autre, plus une toile haute qui donne le satiné
    soleil(S.arg('elev', 15.), 142, S.arg('soleil', 5.75), 4); S._boite('toile', (-560, 600, 1700), (0, 0, 0), 1700, 1500, S.arg('toile', 17.), coul=(.97, .99, 1)); camera_dessus(CHAMP - .5)
    rendre(sortie + '-propre.png')
    # --- la poussière : film dans la matière, puis grains et amas en volume, avec leur ombre
    pf = n.nodes.new('ShaderNodeBsdfPrincipled'); pf.inputs['Roughness'].default_value = 1; pf.inputs['Specular IOR Level'].default_value = .08; pf.inputs['Diffuse Roughness'].default_value = 1
    cr = n.nodes.new('ShaderNodeMixRGB'); cr.inputs[1].default_value = S.hexa('#bfc3b5'); cr.inputs[2].default_value = S.hexa('#d3d5c9'); L.new(tt.outputs[0], cr.inputs[0]); L.new(cr.outputs[0], pf.inputs['Base Color'])
    th = tex(H); uf = n.nodes.new('ShaderNodeBump'); uf.inputs['Strength'].default_value = 1; uf.inputs['Distance'].default_value = S.mm(S.arg('epais', .75)); L.new(th.outputs[0], uf.inputs['Height']); L.new(uf.outputs[0], pf.inputs['Normal'])
    mx = n.nodes.new('ShaderNodeMixShader'); L.new(tex(C).outputs[0], mx.inputs[0]); L.new(b.outputs[0], mx.inputs[1]); L.new(pf.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], n.nodes['Material Output'].inputs[0])
    r = np.random.default_rng(8); am = np.clip(champ(N, 1.1, 91, bas=8, haut=200) * .5 + .6, 0, None) ** 1.6
    def tirer(k, poids):
        p = (poids / poids.sum()).ravel(); i = r.choice(N * N, k, p=p); j = np.stack([i % N, i // N], 1) + r.random((k, 2)); return j / N * CHAMP - CHAMP / 2
    pd = mat_poudre(); nu = 1 - .6 * lisse(.56, .72, np.linspace(0, 1, N))[:, None] * np.ones((1, N))
    P = tirer(S.arg('fins', 90000), nu * np.clip(dens, 0, 1) ** 1.3 * (.35 + am)); grumeaux('fins', P, r.lognormal(math.log(.21), .35, len(P)).clip(.10, .6), pd, 2, 1)
    P = tirer(S.arg('moyens', 9500), nu * np.clip(dens, 0, 1.2) ** 1.6 * am); grumeaux('moyens', P, r.lognormal(math.log(.42), .38, len(P)).clip(.22, 1.1), pd, 3, 2)
    c0 = tirer(130, nu * np.clip(dens, 0, 1.3) ** 2.5 * am); P = np.concatenate([q + r.normal(0, r.uniform(.4, 2.6), (int(min(40, 2 + r.exponential(7))), 2)) for q in c0]); t = r.lognormal(math.log(.52), .5, len(P)).clip(.22, 1.9); grumeaux('amas', np.c_[P, r.uniform(0, .25, len(P)) * t], t, pd, 4, 3, .7)
    F = []      # quelques fibres tombées là
    for q in tirer(130, nu * np.clip(dens, 0, 1)): a = r.uniform(0, 6.28); k = np.cumsum(np.r_[a, r.normal(0, .16, 23) + r.normal(0, .06)]); l = min(14, 1.6 + r.exponential(2.8)) / 24; F.append(np.c_[q[0] + np.cumsum(np.cos(k)) * l, q[1] + np.cumsum(np.sin(k)) * l, .1 + .5 * np.abs(np.sin(np.linspace(0, 3.1, 24) * r.uniform(.5, 1.5)))])
    fils('fibres', F, .065, S.matiere('fibre', '#f0eee4', rug=.7, vari=0)); rendre(sortie + '-sale.png')

def lumiere_dessus(taille, force=1., rase=.55, monde=None):
    """Lumière des vues à la verticale : boîte en haut à gauche (comme le panneau), rebond doux en face."""
    t = taille; k = (t / 400) ** 2 * force; S._boite('cle', (-t * 2.4, t * 2.2, t * 3.3 * rase), (0, 0, 0), t * 1.7, t * 1.7, 15 * k, coul=(1, .987, .965)); S._boite('haut', (t * .3, t * .5, t * 3.4), (0, 0, 0), t * 2.6, t * 2.2, 7 * k); S._boite('rebond', (t * 2.4, -t * 2.0, t * 1.6), (0, 0, 0), t * 1.8, t * 1.4, 2.6 * k, coul=(.97, .985, 1))

def tampon(x=0, y=0, rot=0, z=0, W=158., H=168., nx=4, pas=.667, poussiere=1., coul='#f3ebd9', graine=3, duvet=9000):
    """Tack Rag : une bande de gaze de coton écru, pliée en accordéon dans la largeur puis en deux. Chaque fil existe."""
    r = np.random.default_rng(graine); ep = .62; r0 = .5
    # chemin de la bande dans la largeur : u -> (x, h, couche)
    PX, PH, PK = [], [], []; larg = W / 2 + r.normal(0, .8, nx + 1); larg[-1] -= 4.5
    for k in range(nx):
        a, b = -larg[k], larg[k + 1] if k < nx - 1 else larg[-1]
        if k % 2: a, b = b if k == nx - 1 else larg[k], -larg[k + 1] if k < nx - 1 else -larg[-1]
        m = int(W / .1); PX.append(np.linspace(PX[-1][-1] if PX else a, b, m)); PH.append(np.full(m, k * ep)); PK.append(np.full(m, k))
        if k < nx - 1: t = np.linspace(-math.pi / 2, math.pi / 2, 12)[1:-1]; sg = 1 if b > 0 else -1; PX.append(b + sg * np.cos(t) * ep / 2); PH.append(k * ep + ep / 2 + np.sin(t) * ep / 2); PK.append(np.full(10, k + .5))
    PX, PH, PK = map(np.concatenate, (PX, PH, PK)); U = np.r_[0, np.cumsum(np.hypot(np.diff(PX), np.diff(PH)))]; Lu = U[-1]; hm = (nx - 1) * ep; zc = r0 + hm + .25
    N1, N2, N3, N4 = champ(512, 2.1, graine + 1, bas=1.5, haut=26), champ(512, 1.8, graine + 2, bas=2, haut=30), champ(512, 1.8, graine + 3, bas=2, haut=30), champ(512, 1.1, graine + 4, bas=20, haut=130)
    Lv = 2 * H + 6
    def poser(u, v, dz):
        xx, h, k = np.interp(u, U, PX), np.interp(u, U, PH), np.interp(u, U, PK); rr = r0 + h; haut = v > H; ga = math.pi * rr
        t = np.clip((v - H) / ga, 0, 1) * math.pi; yy = np.where(v <= H, v - H / 2, np.where(v >= H + ga, H / 2 - (v - H - ga), H / 2 + rr * np.sin(t))); zz = zc - rr * np.cos(t); q = np.where(haut, 1, -1); zz = zz + dz * np.where(v < H + ga / 2, -1, 1)
        c = np.where(haut, k + nx, nx - 1 - k); g = zz / (2 * zc)      # chaque couche a son propre désordre
        ox, oy = 61.7 * c, 38.3 * c; e = .25 + .75 * g; X_ = xx + 1.15 * e * lire(N2, xx + ox, yy + oy) + .10 * lire(N4, xx + ox, yy + oy); Y_ = yy + 1.3 * e * lire(N3, xx + ox, yy + oy) + .10 * lire(N4, yy + oy, xx + ox)
        bosse = .5 + .5 * np.tanh(1.1 * lire(N1, xx + 13, yy + 77)); plis = np.zeros_like(xx)
        for px, py, an, am, la, lo in ((-20, 30, 2.55, 2.0, 5.5, 60), (38, -30, .75, 1.7, 5, 48), (-48, -44, 1.25, 1.5, 6, 36), (30, 58, 3.0, 1.3, 4.5, 40)):
            A, B_ = (xx - px) * math.cos(an) + (yy - py) * math.sin(an), -(xx - px) * math.sin(an) + (yy - py) * math.cos(an); B_ = B_ + 3 * lire(N1, xx + 200, yy + 90); plis = plis + am * np.exp(-(B_ / la) ** 2 - (A / lo) ** 2)
        coin = np.clip(((xx - 40) + (-yy - 40)) / 75, 0, 1) ** 2 * 5.0      # coin bas droit un peu relevé
        Z_ = zz * (1 + .55 * bosse * g) + g ** 1.5 * (plis + 2.6 * bosse + coin) + .22 * lire(N2, xx * 2.3 + ox, yy * 2.3 + oy) * e; return np.stack([X_, Y_, np.maximum(Z_, .12)], -1), c, xx, yy
    fr = 6.5; I = np.arange(int(Lu / pas)); J = np.arange(int(Lv / pas)); Pt, Ra, Sa, To = [], [], [], []; dess = []
    def salete(c, xx, yy): e = np.hypot((xx - 63) / 29, (yy + 66) / 22) + .22 * lire(N2, xx * .8, yy * .8 + 50) + .16 * lire(N4, xx, yy); return .62 * lisse(1.5, .1, e) * np.clip((c - 2 * nx + 3) / 2, 0, 1) * poussiere
    def ajouter(u, v, i, dz, lib=None):
        P, c, xx, yy = poser(u, v, dz)
        if lib is not None: P[..., 0] += lib[0]; P[..., 1] += lib[1]; P[..., 2] += lib[2]
        P[..., 2] = np.maximum(P[..., 2], .12); ep_ = .138 * (1 + .16 * np.sin(np.linspace(0, r.uniform(4, 30), len(u)) + r.uniform(0, 6)) + r.normal(0, .07)); Pt.append(P); Ra.append(np.full(len(u), 1.) * ep_); Sa.append(salete(c, xx, yy)); To.append(np.full(len(u), r.normal(.5, .16)))
        k = (c > 2 * nx - 1.2); dess.append(np.c_[P[k], Sa[-1][k]][::7])
    sv = np.arange(0, Lv, pas / 2)
    for i in I:                                                                                    # chaîne : fils dans la longueur
        u = np.full(len(sv), (i + .5) * pas + r.normal(0, .045)); a, b = r.uniform(0, 3.2) * (r.random() < .8), r.uniform(0, 3.2); k = (sv > a) & (sv < Lv - b); v = sv[k]; dz = .10 * np.cos(math.pi * (v / pas - .5 + i))
        d = np.clip((fr - np.minimum(v, Lv - v)) / fr, 0, 1); lx = d ** 1.6 * r.normal(0, 1.5) + d * .5 * np.sin(v * r.uniform(.8, 2) + r.uniform(0, 6)); ajouter(u[k], v, i, dz, (lx, d * 0, d ** 1.5 * r.uniform(-1.4, .5)))
    su = np.arange(0, Lu, pas / 2)
    for j in J:                                                                                    # trame : fils dans la largeur
        v0 = (j + .5) * pas + r.normal(0, .05); bord = min(v0, Lv - v0)
        if bord < fr and r.random() > .10 + .5 * (bord / fr) ** 3: continue
        if r.random() < .004: v0 += .3
        ajouter(su, v0 + .10 * np.sin(su / 37 + j), j, -.10 * np.cos(math.pi * (su / pas - .5 + j)))
    m = S.matiere('coton', coul, rug=.92, vari=0); n = m.node_tree; L = n.links; b = n.nodes['Principled BSDF']; b.inputs['Specular IOR Level'].default_value = .22; b.inputs['Sheen Weight'].default_value = .12
    at = lambda q: (lambda t: (setattr(t, 'attribute_name', q), t)[1])(n.nodes.new('ShaderNodeAttribute')); t1 = at('ton'); mr = n.nodes.new('ShaderNodeMixRGB'); mr.inputs[1].default_value = S.hexa(coul); mr.inputs[2].default_value = S.hexa('#faf6ea'); L.new(t1.outputs['Fac'], mr.inputs[0]); t2 = at('sale'); m2 = n.nodes.new('ShaderNodeMixRGB'); m2.inputs[2].default_value = S.hexa('#d3d4ca'); L.new(t2.outputs['Fac'], m2.inputs[0]); L.new(mr.outputs[0], m2.inputs[1]); L.new(m2.outputs[0], b.inputs['Base Color'])
    tl = n.nodes.new('ShaderNodeBsdfTranslucent'); L.new(m2.outputs[0], tl.inputs[0]); mx = n.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .30; L.new(b.outputs[0], mx.inputs[1]); L.new(tl.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], n.nodes['Material Output'].inputs[0])
    O = [fils('gaze', Pt, Ra, m, {'sale': Sa, 'ton': To})]; D = np.concatenate(dess)
    k = r.integers(0, len(D), duvet); q = D[k]; an = r.uniform(0, 6.283, duvet); l = r.uniform(.6, 2.6, duvet); t = np.linspace(0, 1, 6); cb = r.normal(0, 1.2, duvet); F = [np.c_[q[i, 0] + l[i] * t * np.cos(an[i] + cb[i] * t), q[i, 1] + l[i] * t * np.sin(an[i] + cb[i] * t), q[i, 2] + .5 * l[i] * t * (1.1 - t)] for i in range(duvet)]; O.append(fils('duvet', F, .013, m, {'sale': [np.full(6, v) for v in q[:, 3]], 'ton': [np.full(6, .8)] * duvet}))
    if poussiere:
        pp = D[:, 3] ** 1.1; k = r.choice(len(D), 2600, p=pp / pp.sum()); q = D[k]; O.append(grumeaux('prise', q[:, :3] + np.c_[r.normal(0, .2, (2600, 2)), np.full(2600, .02)], r.lognormal(math.log(.19), .34, 2600).clip(.10, .5), mat_poudre('prise', '#dddcd2'), 5, 2))
    for o in O: o.location = (S.mm(x), S.mm(y), S.mm(z)); o.rotation_euler.z = math.radians(rot)
    print('fils', sum(map(len, Pt)), 'points'); return O

if __name__ == '__main__':
    so = os.path.abspath(S.arg('sortie', os.path.join(R, 'sorties', 'essai.png'))); mo = S.arg('modele', 'panneau')
    if mo == 'panneau': panneau(so[:-4])
    if mo == 'tack':
        S.debut(monde=S.arg('monde', .38)); tampon(rot=-5); S.sol(); lumiere_dessus(190, S.arg('force', 1.4)); camera_dessus(S.arg('cote', 226.), (S.arg('vx', 2.), S.arg('vy', -3.))); rendre(so)
