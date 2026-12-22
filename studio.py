"""Le studio photo commun. Unités : on modélise en MILLIMÈTRES (1 unité Blender = 1 mm / 1000 via mm()).
Usage : blender -b -P objets/<objet>.py -- --nom seau --w 1600 --h 1600 --ech 64 --sortie sorties/seau.png
Chaque objet appelle : import studio as S ; S.debut() ; ... ; S.photo(cible=..., angle=..., focale=...)"""
import bpy, bmesh, math, os, sys, random
from mathutils import Vector, Matrix, noise
ICI = os.path.dirname(os.path.abspath(__file__)); TEX = os.path.join(ICI, 'textures')
_a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def arg(n, d=None):
    return type(d)(_a[_a.index('--' + n) + 1]) if '--' + n in _a and d is not None else (_a[_a.index('--' + n) + 1] if '--' + n in _a else d)
mm = lambda v: v / 1000.0
hexa = lambda h: tuple((c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4) for c in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))) + (1,)

def debut(transparent=True, monde=None):
    monde = arg('monde', .28) if monde is None else monde
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; r = s.render
    r.engine = 'CYCLES'; c = s.cycles; c.device = 'CPU'; c.samples = arg('ech', 96); c.use_adaptive_sampling = True; c.adaptive_threshold = .012
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'
    c.max_bounces = 10; c.diffuse_bounces = 5; c.glossy_bounces = 6; c.transmission_bounces = 10; c.volume_bounces = 2; c.transparent_max_bounces = 24; c.sample_clamp_indirect = 8; c.caustics_reflective = False; c.caustics_refractive = False
    r.film_transparent = transparent; r.resolution_x = arg('w', 1200); r.resolution_y = arg('h', 1200); r.resolution_percentage = 100
    r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGBA'; r.image_settings.color_depth = '16'
    s.view_settings.view_transform = 'Khronos PBR Neutral'; s.view_settings.look = 'None'; s.view_settings.exposure = 0
    w = bpy.data.worlds.new('monde'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = monde
    s.unit_settings.scale_length = 1; return s

# ---------- lumière : une grande boîte au-dessus, deux bandes de contour, un réflecteur ----------
def _boite(nom, pos, vers, l, h, puissance, douceur=None, coul=(1, 1, 1)):
    d = bpy.data.lights.new(nom, 'AREA'); d.shape = 'RECTANGLE'; d.size = mm(l); d.size_y = mm(h); d.energy = puissance; d.color = coul
    # dégradé sur la boîte : les reflets ont un bord qui s'éteint, comme une vraie toile de studio
    d.use_nodes = True; n = d.node_tree; e = n.nodes['Emission']; g = n.nodes.new('ShaderNodeNewGeometry'); sep = n.nodes.new('ShaderNodeSeparateXYZ'); n.links.new(g.outputs['Parametric'], sep.inputs[0])
    def bosse(o):
        a = n.nodes.new('ShaderNodeMath'); a.operation = 'SUBTRACT'; a.inputs[1].default_value = .5; n.links.new(o, a.inputs[0]); b = n.nodes.new('ShaderNodeMath'); b.operation = 'ABSOLUTE'; n.links.new(a.outputs[0], b.inputs[0])
        m = n.nodes.new('ShaderNodeMapRange'); m.interpolation_type = 'SMOOTHSTEP'; m.inputs[1].default_value = .5; m.inputs[2].default_value = .22; m.inputs[3].default_value = 0; m.inputs[4].default_value = 1; n.links.new(b.outputs[0], m.inputs[0]); return m.outputs[0]
    p = n.nodes.new('ShaderNodeMath'); p.operation = 'MULTIPLY'; n.links.new(bosse(sep.outputs[0]), p.inputs[0]); n.links.new(bosse(sep.outputs[1]), p.inputs[1]); k = n.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = 1.7; n.links.new(p.outputs[0], k.inputs[0]); n.links.new(k.outputs[0], e.inputs['Strength'])
    o = bpy.data.objects.new(nom, d); bpy.context.scene.collection.objects.link(o); o.location = Vector([mm(x) for x in pos]); o.rotation_euler = (Vector([mm(x) for x in vers]) - o.location).to_track_quat('-Z', 'Y').to_euler(); return o
def lumieres(taille=400, force=None, cle='gauche'):
    """taille = plus grande dimension de l'objet en mm ; les boîtes suivent l'échelle."""
    force = arg('force', .3) if force is None else force; t = taille; k = (t / 400) ** 2 * force; g = -1 if cle == 'gauche' else 1; c = (0, 0, t * .45)
    _boite('cle', (g * t * 2.2, -t * 1.9, t * 2.7), c, t * 2.6, t * 2.2, 46 * k, coul=(1, .985, .965))
    _boite('contour', (-g * t * 2.5, t * 1.3, t * 1.7), c, t * .7, t * 3.0, 26 * k, coul=(.97, .985, 1))
    _boite('bande', (-g * t * 2.6, -t * 1.6, t * 1.1), c, t * .5, t * 2.6, 9 * k)
    _boite('fond', (0, t * 2.4, t * 3.2), c, t * 3.2, t * 1.4, 20 * k)
def sol(ombre=True, z=0, taille=6000):
    """Sol qui ne garde que l'ombre et la couleur renvoyée (fond transparent)."""
    bpy.ops.mesh.primitive_plane_add(size=mm(taille), location=(0, 0, mm(z))); o = bpy.context.object; o.name = 'sol'; o.is_shadow_catcher = ombre; o.data.materials.append(matiere('sol', '#ffffff', rug=.9)); return o
def photo(cible=(0, 0, 200), distance=1600, azimut=-22, hauteur=14, focale=85, f=11, net=None, decal=(0, 0)):
    """azimut : degrés autour de l'objet (0 = de face, négatif = depuis la gauche). hauteur : degrés au-dessus. f : ouverture."""
    s = bpy.context.scene; c = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', c); s.collection.objects.link(o); s.camera = o; C = Vector([mm(x) for x in cible]); a, h = math.radians(azimut), math.radians(hauteur); d = mm(distance)
    o.location = C + Vector((math.sin(a) * math.cos(h) * d, -math.cos(a) * math.cos(h) * d, math.sin(h) * d)); o.rotation_euler = (C - o.location).to_track_quat('-Z', 'Y').to_euler()
    c.lens = focale; c.sensor_width = 36; c.clip_start = .01; c.clip_end = 100; c.shift_x, c.shift_y = decal; c.dof.use_dof = bool(f)
    if f: c.dof.aperture_fstop = f; c.dof.focus_distance = mm(net) if net else d
    s.render.filepath = os.path.abspath(arg('sortie', os.path.join(ICI, 'sorties', 'essai.png'))); bpy.ops.render.render(write_still=True); print('IMAGE', s.render.filepath)

# ---------- matières ----------
def matiere(nom, coul='#ffffff', rug=.4, metal=0, sss=0, rayon=(1, .9, .75), echelle_sss=6, vernis=0, relief=None, transl=0, ior=1.5, vari=.06, grain=0, grain_taille=.35):
    """relief : (image.png dans textures/, force, distance mm, répétitions UV) ; grain : relief fin de moulage (0 à 1) ; vari : variation de rugosité (rien n'est uniforme en vrai)."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; n = m.node_tree; b = n.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = hexa(coul) if isinstance(coul, str) else coul
    b.inputs['Metallic'].default_value = metal; b.inputs['IOR'].default_value = ior; b.inputs['Coat Weight'].default_value = vernis; b.inputs['Coat Roughness'].default_value = .04; b.inputs['Transmission Weight'].default_value = transl
    if sss: b.inputs['Subsurface Weight'].default_value = sss; b.inputs['Subsurface Radius'].default_value = rayon; b.inputs['Subsurface Scale'].default_value = mm(echelle_sss)
    g = n.nodes.new('ShaderNodeTexCoord'); b.inputs['Roughness'].default_value = rug
    if vari:
        t = n.nodes.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 14; t.inputs['Detail'].default_value = 5; n.links.new(g.outputs['Object'], t.inputs['Vector']); q = n.nodes.new('ShaderNodeMapRange'); q.inputs[3].default_value = max(0, rug - vari); q.inputs[4].default_value = min(1, rug + vari); n.links.new(t.outputs['Fac'], q.inputs[0]); n.links.new(q.outputs[0], b.inputs['Roughness'])
    dernier = None
    if grain:
        t = n.nodes.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 1000 / grain_taille; t.inputs['Detail'].default_value = 3; n.links.new(g.outputs['Object'], t.inputs['Vector']); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = grain; u.inputs['Distance'].default_value = mm(.05); n.links.new(t.outputs['Fac'], u.inputs['Height']); dernier = u
    if relief:
        im, force, dist, rep = relief; t = n.nodes.new('ShaderNodeTexImage'); t.image = image(im); t.image.colorspace_settings.name = 'Non-Color'; mp = n.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (rep if isinstance(rep, tuple) else (rep, rep)) + (1,); n.links.new(g.outputs['UV'], mp.inputs[0]); n.links.new(mp.outputs[0], t.inputs[0]); u = n.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value = force; u.inputs['Distance'].default_value = mm(dist); n.links.new(t.outputs[0], u.inputs['Height'])
        if dernier: n.links.new(dernier.outputs[0], u.inputs['Normal'])
        dernier = u
    if dernier: n.links.new(dernier.outputs[0], b.inputs['Normal'])
    return m
def image(nom): return bpy.data.images.load(os.path.join(TEX, nom), check_existing=True)
def pehd(nom='pehd', coul='#f4f5f2', rug=.36): return matiere(nom, coul, rug=rug, sss=.35, rayon=(1, .95, .85), echelle_sss=5, grain=.12, vari=.07)          # plastique blanc de seau
def pehd_translucide(nom='pehd-t', coul='#eef1ec', rug=.42): return matiere(nom, coul, rug=rug, sss=.9, rayon=(1, .97, .9), echelle_sss=22, grain=.14, vari=.08)   # bidon laiteux
def pp_noir(nom='pp-noir'): return matiere(nom, '#1a1b1d', rug=.38, grain=.3, vari=.09)
def etiquette_mat(img, rug=.34):
    m = matiere('etiq-' + img, '#ffffff', rug=rug, vari=.03); n = m.node_tree; t = n.nodes.new('ShaderNodeTexImage'); t.image = image(img); t.interpolation = 'Cubic'; n.links.new(t.outputs[0], n.nodes['Principled BSDF'].inputs['Base Color']); return m
def non_tisse(nom, coul, carte='non-tisse-ajoure.png', trous=None, rep=1, force=.55, dist=.25, laisse=.35):
    """Feuille de fibres : relief de fibres, lumière qui traverse, petits trous (carte alpha) si donnée."""
    m = matiere(nom, coul, rug=.95, vari=0, relief=(carte, force, dist, rep)); n = m.node_tree; b = n.nodes['Principled BSDF']; b.inputs['Sheen Weight'].default_value = .25; b.inputs['Sheen Roughness'].default_value = .5; b.inputs['Specular IOR Level'].default_value = .2
    o = n.nodes['Material Output']; t = n.nodes.new('ShaderNodeBsdfTranslucent'); t.inputs[0].default_value = hexa(coul) if isinstance(coul, str) else coul; mx = n.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = laisse; n.links.new(b.outputs[0], mx.inputs[1]); n.links.new(t.outputs[0], mx.inputs[2]); fin = mx
    if trous:
        im = n.nodes.new('ShaderNodeTexImage'); im.image = image(trous); im.image.colorspace_settings.name = 'Non-Color'; g = n.nodes.new('ShaderNodeTexCoord'); mp = n.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (rep if isinstance(rep, tuple) else (rep, rep)) + (1,); n.links.new(g.outputs['UV'], mp.inputs[0]); n.links.new(mp.outputs[0], im.inputs[0]); tr = n.nodes.new('ShaderNodeBsdfTransparent'); y = n.nodes.new('ShaderNodeMixShader'); n.links.new(im.outputs[0], y.inputs[0]); n.links.new(tr.outputs[0], y.inputs[1]); n.links.new(mx.outputs[0], y.inputs[2]); fin = y
    n.links.new(fin.outputs[0], o.inputs[0]); return m

# ---------- formes ----------
def arrondir(pts, r=2.0, n=6, ferme=False):
    """Profil en mm : chaque angle devient un petit arc. r : nombre ou liste. Aucun bord n'est vif en vrai."""
    out = []; N = len(pts)
    for i, p in enumerate(pts):
        if not ferme and i in (0, N - 1): out.append(tuple(p)); continue
        a, b, c = Vector(pts[i - 1]), Vector(p), Vector(pts[(i + 1) % N]); u, v = (a - b), (c - b); R = r[i] if isinstance(r, (list, tuple)) else r
        if u.length < 1e-6 or v.length < 1e-6 or R <= 0: out.append(tuple(p)); continue
        d = min(R, u.length * .48, v.length * .48); u.normalize(); v.normalize(); A, C = b + u * d, b + v * d
        for k in range(n + 1): t = k / n; out.append(tuple(A * (1 - t) ** 2 + b * 2 * t * (1 - t) + C * t ** 2))
    return out
def objet(nom, verts, faces, mat=None, lisse=True, angle=35):
    me = bpy.data.meshes.new(nom); me.from_pydata([tuple(mm(c) for c in v) for v in verts], [], faces); me.validate(); o = bpy.data.objects.new(nom, me); bpy.context.scene.collection.objects.link(o)
    if mat: me.materials.append(mat)
    b = bmesh.new(); b.from_mesh(me); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(me); b.free()
    if lisse:
        for p in me.polygons: p.use_smooth = True
        bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_auto_smooth(angle=math.radians(angle)); o.select_set(False)
    return o
def tour(nom, profil, mat=None, seg=192, onde=None, angle=35, uv=True):
    """Solide de révolution. profil = [(rayon, z)] en mm. onde(a, r, z) -> r : déforme (cannelures, nervures)."""
    V, F = [], []; P = len(profil)
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for r, z in profil: q = onde(a, r, z) if onde else r; V.append((q * math.cos(a), q * math.sin(a), z))
    for i in range(seg):
        for j in range(P - 1): a, b = i * P + j, ((i + 1) % seg) * P + j; F.append((a, b, b + 1, a + 1))
    o = objet(nom, V, F, mat, angle=angle)
    if uv:
        L = o.data.uv_layers.new(name='uv'); h = [0]
        for j in range(1, P): h.append(h[-1] + math.dist(profil[j], profil[j - 1]))
        for p in o.data.polygons:
            ii = [o.data.loops[l].vertex_index // P for l in p.loop_indices]; bord = max(ii) - min(ii) > seg / 2
            for l, i in zip(p.loop_indices, ii): v = o.data.loops[l].vertex_index % P; L.data[l].uv = ((i + (seg if bord and i < seg / 2 else 0)) / seg, h[v] / max(h[-1], 1e-6))
    return o
def tube(nom, pts, r, mat=None, ferme=False, res=10, seg=24):
    c = bpy.data.curves.new(nom, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = mm(r); c.bevel_resolution = seg // 4; c.use_fill_caps = True; s = c.splines.new('BEZIER'); s.bezier_points.add(len(pts) - 1); s.use_cyclic_u = ferme; s.resolution_u = res
    for b, p in zip(s.bezier_points, pts): b.co = [mm(x) for x in p]; b.handle_left_type = b.handle_right_type = 'AUTO'
    o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o)
    if mat: c.materials.append(mat)
    return o
def extrusion(nom, contour, e, mat=None, biseau=.8, z=0, trous=()):
    """Plaque découpée d'épaisseur e (mm), bords biseautés. contour et trous : listes de (x, y)."""
    c = bpy.data.curves.new(nom, 'CURVE'); c.dimensions = '2D'; c.fill_mode = 'BOTH'; c.extrude = mm(e / 2 - biseau); c.bevel_depth = mm(biseau); c.bevel_resolution = 3; c.offset = -mm(biseau)
    for P in (contour, *trous):
        s = c.splines.new('POLY'); s.points.add(len(P) - 1); s.use_cyclic_u = True
        for q, p in zip(s.points, P): q.co = (mm(p[0]), mm(p[1]), 0, 1)
    o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); o.location.z = mm(z + e / 2)
    if mat: c.materials.append(mat)
    return o
def boite(nom, l, p, h, r, mat=None, pos=(0, 0, 0), seg=6):
    bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object; o.name = nom; o.scale = (mm(l), mm(p), mm(h)); bpy.ops.object.transform_apply(scale=True); o.location = [mm(x) for x in pos]; m = o.modifiers.new('b', 'BEVEL'); m.width = mm(r); m.segments = seg; m.limit_method = 'NONE'
    for q in o.data.polygons: q.use_smooth = True
    if mat: o.data.materials.append(mat)
    return o
def etiquette_cylindre(nom, r_bas, r_haut, z0, z1, larg_deg, img, centre_deg=-90, dep=.45, plis=.1, seg=120, coin=5):
    """Étiquette collée sur un cylindre ou un cône, face à la caméra (-Y), avec de tout petits défauts de pose."""
    V, F, U = [], [], []; H = 40; h = z1 - z0; rm = (r_bas + r_haut) / 2; L = math.radians(larg_deg) * rm
    for i in range(seg + 1):
        for j in range(H + 1):
            u, v = i / seg, j / H; x, y = u * L, v * h  # coins arrondis
            dx = max(coin - x, x - (L - coin), 0); dy = max(coin - y, y - (h - coin), 0)
            if dx and dy and math.hypot(dx, dy) > coin: k = coin / math.hypot(dx, dy); x += (dx - dx * k) * (1 if x < L / 2 else -1); y += (dy - dy * k) * (1 if y < h / 2 else -1)
            uu, vv = x / L, y / h; a = math.radians(centre_deg - larg_deg / 2 + larg_deg * uu); r = r_bas + (r_haut - r_bas) * vv + dep + plis * max(0, noise.noise(Vector((uu * 5, vv * 3, 7)))); V.append((r * math.cos(a), r * math.sin(a), z0 + vv * h)); U.append((uu, vv))
    for i in range(seg):
        for j in range(H): a = i * (H + 1) + j; F.append((a, a + H + 1, a + H + 2, a + 1))
    o = objet(nom, V, F, etiquette_mat(img)); l = o.data.uv_layers.new(name='uv')
    for k, lp in enumerate(o.data.loops): l.data[k].uv = U[lp.vertex_index]
    return o
def cuire(o, sub=2):
    """Applique une subdivision douce."""
    m = o.modifiers.new('s', 'SUBSURF'); m.levels = 1; m.render_levels = sub; return o
