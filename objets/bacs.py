"""Bac de tri à trois bacs, et supports de sacs-poubelle. --modele bac-tri | supports-sacs"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contenants as C, studio as S, math, bpy, random, numpy as np
from mathutils import Vector, noise
mm = S.mm
def cintre(P, r=60, n=10, ferme=False):
    """Ligne brisée 3D dont chaque angle est cintré au rayon r (tube plié à la machine)."""
    out = []; N = len(P)
    for i, p in enumerate(P):
        if not ferme and i in (0, N - 1): out.append(tuple(p)); continue
        a, b, c = Vector(P[i - 1]), Vector(p), Vector(P[(i + 1) % N]); u, v = a - b, c - b; t = u.angle(v); d = min(r / math.tan(t / 2), u.length * .49, v.length * .49); R = d * math.tan(t / 2); u.normalize(); v.normalize(); m = b + (u + v).normalized() * (R / math.sin(t / 2))
        e1 = (b + u * d) - m; e2 = (b + v * d) - m; w = e1.angle(e2)
        for k in range(n + 1): q = k / n; out.append(tuple(m + (e1 * math.sin((1 - q) * w) + e2 * math.sin(q * w)) / math.sin(w)))
    return out
def tuyau(nom, P, r, mat, ferme=False):
    c = bpy.data.curves.new(nom, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = mm(r); c.bevel_resolution = 7; c.use_fill_caps = True; s = c.splines.new('POLY'); s.points.add(len(P) - 1); s.use_cyclic_u = ferme; s.use_smooth = True
    for q, p in zip(s.points, P): q.co = (*[mm(v) for v in p], 1)
    o = bpy.data.objects.new(nom, c); bpy.context.scene.collection.objects.link(o); c.materials.append(mat); return o
def epoxy(nom, coul): return S.matiere(nom, coul, rug=.3, vernis=.25, grain=.5, grain_taille=1.3, vari=.07)
def film(nom='film', brume=.10):
    """Polyéthylène de 45 microns : on voit au travers, il blanchit de biais et brille sur ses plis."""
    m = bpy.data.materials.new(nom); m.use_nodes = True; k = C.N(m); L = k.t.links.new; k.n.remove(k.n['Principled BSDF']); g = k.n.new('ShaderNodeTexCoord'); no = k.bosse(k.bruit(g.outputs['Object'], 55, 3, 1.2), 1.6, .35, k.bosse(k.bruit(g.outputs['Object'], 9, 3, .8), 7, .3)); lw = k.n.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; L(no, lw.inputs['Normal'])
    tr = k.n.new('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = (.965, .97, .97, 1); d = k.n.new('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value = (.86, .87, .87, 1); t = k.n.new('ShaderNodeBsdfTranslucent'); t.inputs[0].default_value = (.86, .87, .87, 1); a = k.n.new('ShaderNodeMixShader'); a.inputs[0].default_value = .5; L(d.outputs[0], a.inputs[1]); L(t.outputs[0], a.inputs[2])
    b = k.n.new('ShaderNodeMixShader'); L(k.rampe(lw.outputs['Facing'], .35, 1, brume, .5), b.inputs[0]); L(tr.outputs[0], b.inputs[1]); L(a.outputs[0], b.inputs[2]); gl = k.n.new('ShaderNodeBsdfAnisotropic'); gl.inputs['Roughness'].default_value = .16; L(no, gl.inputs['Normal']); fr = k.n.new('ShaderNodeFresnel'); fr.inputs[0].default_value = 1.5; L(no, fr.inputs['Normal']); ge = k.n.new('ShaderNodeNewGeometry')
    f = k.n.new('ShaderNodeMixShader'); L(k.m2('MULTIPLY', k.m2('MINIMUM', k.m2('MULTIPLY', fr.outputs[0], 1.6), .5), k.m2('SUBTRACT', 1, k.m2('MULTIPLY', ge.outputs['Backfacing'], .5))), f.inputs[0]); L(b.outputs[0], f.inputs[1]); L(gl.outputs[0], f.inputs[2]); L(f.outputs[0], k.n['Material Output'].inputs[0]); return m
def roulette(x, y, z, r, ep, angle, acier, noir):
    O = [S.tour('roue', S.arrondir([(0, -ep / 2), (r * .5, -ep / 2), (r * .55, -ep / 2 + 2), (r * .8, -ep / 2 + 2), (r * .84, -ep / 2), (r, -ep / 2), (r, ep / 2), (r * .84, ep / 2), (r * .8, ep / 2 - 2), (r * .55, ep / 2 - 2), (r * .5, ep / 2), (0, ep / 2)], [0, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 0], 4), noir, 96)]
    O[0].rotation_euler = (math.radians(90), 0, 0); O[0].location = (0, 0, mm(r)); return O
def sac(hx, hy, z, long, mat, pas=14, images=70, rab=130, graine=1):
    """Sac à soufflets accroché à un cadre : simulation de tissu, bord rabattu par-dessus le tube, bas soudé qui touche le sol."""
    C4 = C.rect_rond(hx + 16, hy + 16, 55, pas); n = len(C4); V, F = [], []; H = round(long / pas); R = round(rab / pas)
    for j in range(-R, H + 1):
        s = j / H
        for i, (x, y, nx, ny) in enumerate(C4):
            if j < 0: e = 5 + 9 * abs(noise.noise(Vector((i * .16, j * .25, graine)))) * (-j / R); V.append((x + nx * e, y + ny * e, z + 16 + j * pas)); continue
            k = C.S_ramp(s, .05, 1) * .82; b = 1 - k; cote = max(0, 1 - abs(y) / (hy + 16)) if abs(nx) > .5 else 0; px = x * (1 - .05 * k) - (nx * hy * .75 * k * cote); q = 6 * s * noise.noise(Vector((i * .09, j * .05, graine + 5)))
            V.append((px + nx * q, y * b + ny * q, z + 16 - j * pas * .93))
    m = R + H + 1
    for j in range(m - 1):
        for i in range(n): a, b = j * n + i, j * n + (i + 1) % n; F.append((a, b, b + n, a + n))
    # le bord rabattu est décrit de bas en haut puis le sac de haut en bas : une seule nappe continue
    me = bpy.data.meshes.new('sac'); me.from_pydata([[mm(c) for c in v] for v in V], [], F); o = bpy.data.objects.new('sac', me); bpy.context.scene.collection.objects.link(o); me.materials.append(mat)
    for p in me.polygons: p.use_smooth = True
    g = o.vertex_groups.new(name='tenu'); g.add([i for i in range((R + 1) * n)], 1, 'REPLACE'); c = o.modifiers.new('tissu', 'CLOTH'); q = c.settings; q.quality = 7; q.mass = .12; q.tension_stiffness = q.compression_stiffness = 22; q.shear_stiffness = 12; q.bending_stiffness = .12; q.air_damping = 2.2; q.vertex_group_mass = 'tenu'; q.use_pressure = True; q.uniform_pressure_force = .05; c.collision_settings.use_collision = True; c.collision_settings.distance_min = mm(4); c.point_cache.frame_start = 1; c.point_cache.frame_end = images
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, 0)); t = bpy.context.object; t.name = 'appui'; t.hide_render = True; t.modifiers.new('c', 'COLLISION'); sc = bpy.context.scene; sc.frame_start = 1; sc.frame_end = images
    for i in range(1, images + 1): sc.frame_set(i)
    dg = bpy.context.evaluated_depsgraph_get(); neuf = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = neuf; bpy.data.objects.remove(t, do_unlink=True)
    for p in neuf.polygons: p.use_smooth = True
    o.modifiers.new('s', 'SUBSURF').render_levels = 1; zs = [v.co.z for v in neuf.vertices]; print('sac', round(min(zs) * 1000), round(max(zs) * 1000)); return o
def support_600(x=0, y=0, rot=0, images=70):
    """Support de 600 L, 800 x 800 x 1 200 mm, tube Ø 25 époxy bleu, quatre roulettes Ø 50."""
    bleu = epoxy('bleu', '#1f3f93'); acier = C.galva('zinc', rug=.28); noir = S.pp_noir('caoutchouc'); O = [tuyau('cadre', cintre([(-387, -387, 1188), (387, -387, 1188), (387, 387, 1188), (-387, 387, 1188)], 55, ferme=True), 12.5, bleu, True)]
    for s in (-1, 1):
        for t in (-1, 1):
            O.append(tuyau('montant', cintre([(s * 387, t * 372, 1188), (s * 387, t * 20, 84), (s * 387, t * 372, 84)], 70), 12.5, bleu))
            G = roulette(0, 0, 0, 25, 19, 0, acier, noir); G.append(S.boite('chape', 30, 3, 34, 1.4, acier, (4, 12.5, 40))); G.append(S.boite('chape', 30, 3, 34, 1.4, acier, (4, -12.5, 40))); G.append(S.boite('platine', 36, 30, 3.5, 1.4, acier, (4, 0, 57))); u = S.tour('axe', S.arrondir([(0, 57), (11, 57), (11, 66), (6, 70), (6, 80), (0, 80)], 1.2, 3), acier, 48); G.append(u); O += C.poser(G, s * 387, t * 362, 35 * s * t + 20)
    for z, yy in ((262, 58),): O.append(tuyau('traverse', [(-387, yy, z), (387, yy, z)], 9, bleu))
    O.append(sac(387, 387, 1188, 1200, film(), images=images)); return C.poser(O, x, y, rot)
def support_reglable(x=0, y=0, rot=0, haut=1500, images=70):
    """Support réglable (1 000, 1 500 ou 2 500 L) : base poudrée Ø 40, montants emboîtés Ø 40 et 35, porte-sac zingué Ø 30 et 25, deux roues Ø 160."""
    bleu = epoxy('bleu-2', '#25479c'); zinc = C.galva('zinc-2', rug=.3); noir = S.pp_noir('caoutchouc-2'); O = []; lx, py = 520, 330
    for s in (-1, 1):
        X = s * lx; O.append(tuyau('base', cintre([(X, -py - 90, 20), (X, -py - 90, 170), (X, py, 170), (X, py, 820)], 80), 20, bleu)); O.append(S.boite('pied', 46, 46, 14, 4, noir, (X, -py - 90, 7))); O.append(tuyau('mat', [(X, py, 780), (X, py, haut - 30)], 17.5, bleu)); O.append(S.tour('collier', S.arrondir([(17.6, 800), (24, 800), (24, 832), (17.6, 832)], 1.5, 3), noir, 64)); O[-1].location = (mm(X), mm(py), 0)
        k = tuyau('vis', [(X + s * 20, py, 816), (X + s * 46, py, 816)], 5, zinc); O.append(k); b = S.tour('molette', S.arrondir([(0, 0), (17, 0), (17, 12), (13, 17), (0, 17)], 2, 4), noir, 140, onde=lambda a, r, z: r - (1.8 * max(0, math.cos(a * 7)) if r > 14 else 0)); b.rotation_euler = (0, s * math.pi / 2, 0); b.location = (mm(X + s * 42), mm(py), mm(816)); O.append(b)
        G = roulette(0, 0, 0, 80, 34, 0, zinc, noir); O += C.poser(G, X, py + 62, 90); O.append(tuyau('essieu', [(X, py, 172), (X, py + 62, 80)], 11, bleu))
        O.append(tuyau('coude', cintre([(X, py, haut - 60), (X, py, haut), (X, py - 90, haut)], 40), 15, zinc))
    O.append(tuyau('entretoise', [(-lx, py - 150, 170), (lx, py - 150, 170)], 20, bleu)); O.append(tuyau('entretoise', [(-lx, py, 640), (lx, py, 640)], 16, bleu)); hy = 380
    O.append(tuyau('porte-sac', cintre([(-lx, -hy - 50, haut), (lx, -hy - 50, haut), (lx, py, haut), (-lx, py, haut)], 45, ferme=True), 12.5, zinc, True))
    b = sac(lx, hy, haut, haut + 30, film('film-2'), images=images, graine=3); b.location.y += mm(-50); O.append(b); return C.poser(O, x, y, rot)
def bac(coul, x=0, y=0, rot=0, grave=1):
    """Un bac de tri 300 x 400 x 640 mm : cuve grise, dessus de couleur ouvert, panneau vierge tenu par deux crochets."""
    gris = C._une('bac-gris', lambda n: S.matiere(n, '#b4b8b8', rug=.42, sss=.1, grain=.55, grain_taille=.9, vari=.08)); teinte = S.matiere('bac-' + coul, coul, rug=.38, sss=.12, grain=.45, grain_taille=.9, vari=.08); zinc = C._une('zinc-c', C.galva, rug=.26); O = []
    p = [(-150, 9), (-30, 9), (-26, 0), (-21, 0), (-18, 6), (-14, 120), (-4, 560), (4, 562), (5, 590), (1, 592), (1, 604), (-3, 604), (-6, 560), (-16, 120), (-21, 12), (-150, 12)]
    def nervure(a, b, d, z): k = C.S_ramp(z, 40, 70) * (1 - C.S_ramp(z, 505, 535)); u = a if abs(b) > 180 else b; return d + (3.4 * k * (C.S_ramp(abs(u), 88, 92) - C.S_ramp(abs(u), 100, 104)) if -20 < d < 0 else 0), z
    O.append(C.loft('cuve-bac', S.arrondir(p, [0, 3, 2, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1, 3, 3, 0], 4), 150, 200, 34, gris, 4, onde=nervure))
    O.append(C.loft('dessus', S.arrondir([(3, 590), (8, 590), (8, 618), (1, 634), (-20, 641), (-44, 642), (-50, 636), (-56, 610), (-53, 610), (-47, 632)], [0, 1.5, 7, 9, 6, 4, 5, 1, 1, 0], 6), 150, 200, 38, teinte, 4))
    l = S.extrusion('panneau', [(a, b) for a, b, _, _ in C.rect_rond(98, 72, 9, 3)], 3, teinte, .9); l.rotation_euler = (math.radians(87.6), 0, math.radians(.5 * grave)); l.location = (mm(1.5 * grave), mm(-218), mm(478)); O.append(l)
    for s in (-1, 1): O.append(tuyau('crochet', cintre([(s * 62, -217, 530), (s * 62, -224, 536), (s * 62, -216, 598), (s * 62, -213, 650), (s * 62, -188, 652), (s * 62, -184, 634)], 7), 1.9, zinc)); O.append(S.boite('attache', 12, 3, 16, 1.2, zinc, (s * 62, -222, 532)))
    return C.poser(O, x, y, rot)
if __name__ == '__main__':
    m = S.arg('modele', 'bac-tri'); C.debut(); az = S.arg('az', -22.0); ht = S.arg('ht', 14.0)
    if m == 'bac-tri':
        for i, c in enumerate(('#4a82ad', '#e2c05c', '#7ba267')): bac(c, (i - 1) * 342 + (0, 4, -3)[i], (3, -4, 2)[i], (.8, -.6, .4)[i], (1, -1, .6)[i])
        S.lumieres(900); S.sol(); S.photo(cible=(0, 0, 318), distance=1390 * 85 / 36, azimut=az, hauteur=S.arg('ht', 20.0))
    if m == 'supports-sacs':
        n = S.arg('images', 70); bpy.context.scene.cycles.use_adaptive_sampling = False; support_600(-560, -140, 14, n); support_reglable(560, 220, 10, 1500, n); S.lumieres(1700); S.sol(taille=16000); S.photo(cible=(0, 0, 690), distance=3250 * 85 / 36, azimut=az, hauteur=ht)
