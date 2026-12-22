"""Simulation de tissu des lingettes (à lancer en local, sans rendu) : blender -b -P objets/seaux_tissu.py -- --cas sortie --sortie dossier --graine 1
Écrit <dossier>/<cas>-<graine>.npz : grille (lignes, colonnes), positions en mm par image de simulation, origine au centre de l'opercule. 1 unité de simulation = 100 mm."""
import bpy, sys, math, numpy as np, os
from mathutils import Vector, noise
A = sys.argv[sys.argv.index('--') + 1:]; arg = lambda n, d: type(d)(A[A.index('--' + n) + 1]) if '--' + n in A else d
cas = arg('cas', 'sortie'); G = arg('graine', 1); L = arg('long', 200.); W = arg('larg', 240.); raide = arg('raide', 6.); images = arg('images', 60); pas = arg('pas', 3.4); n_plis = arg('plis', 7); tour = arg('tour', 290.); demi = arg('demi', 15.); garder = arg('garder', 10); vent = arg('vent', 0.)
nu, nv = int(round(W / pas)), int(round(L / pas)); B = lambda *a: noise.noise(Vector(a) + Vector((G * 11.3, G * 5.1, G * 2.7)))
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
plat = [((i / nu - .5) * W, 0, j / nv * L) for j in range(nv + 1) for i in range(nu + 1)]; faces = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
dep, pin = [], []
serre_z = arg('serre', 11.); t_serre = arg('tserre', 36); t_lache = arg('tlache', 46); fin = []
if cas == 'sortie':      # le bas de la feuille est froncé peu à peu dans le trou pendant que la feuille est tirée vers le haut, puis elle retombe
    for j in range(nv + 1):
        s = j / nv * L
        for i in range(nu + 1):
            m = i / nu - .5; dep.append((m * W * .97, 6 * B(m * 5, s / 80, 1) + 4 * math.sin(m * W / 9 + 2 * B(m * 3, 0, 5)), s - 1)); pin.append(1.0 if s <= serre_z else 0.0)
            ph = m * n_plis * 6.283 + 1.3 * B(m * 3, 7, 7); fin.append((m * 9 + 1.2 * math.cos(ph * .5), (3.6 - 5 * m * m) * math.sin(ph), s - 1) if s <= serre_z else dep[-1])
else:                    # tenue : pincée en un point du bord haut, le reste pend
    for j in range(nv + 1):
        for i in range(nu + 1):
            x, z = (i / nu - .5) * W, j / nv * L; y = 7 * B(x / 45, z / 90, 1) + 5 * math.sin(x / 11); d = math.hypot(x - arg('px', 0.), z - (L - arg('pz', 8.))); q = max(0, 1 - d / 26); dep.append((x * .93, y * (1 - q), z)); pin.append(1.0 if d < 8 else 0)
u = lambda P: [tuple(c / 100 for c in p) for p in P]
me = bpy.data.meshes.new('t'); me.from_pydata(u(plat), [], faces); o = bpy.data.objects.new('t', me); sc.collection.objects.link(o); bpy.context.view_layer.objects.active = o
o.shape_key_add(name='Basis'); k = o.shape_key_add(name='depart'); k.value = 1
for a, p in zip(k.data, u(dep)): a.co = p
if fin:
    k2 = o.shape_key_add(name='serre'); k2.relative_key = k
    for a, p in zip(k2.data, u(fin)): a.co = p
    for f, v in ((1, 0), (t_serre, 1)): k2.value = v; k2.keyframe_insert('value', frame=f)
    sc.use_gravity = True
    for f, v in ((1, arg('haut', 6.)), (t_lache, arg('haut', 6.)), (t_lache + 1, -9.81 * arg('chute', 1.))): sc.gravity = (arg('gx', 0.) if v < 0 else 0, arg('gy', 0.) if v < 0 else 0, v); sc.keyframe_insert('gravity', frame=f)
vg = o.vertex_groups.new(name='pin')
for i, w in enumerate(pin):
    if w: vg.add([i], w, 'REPLACE')
m = o.modifiers.new('c', 'CLOTH'); c = m.settings; c.quality = 9; c.mass = .25; c.air_damping = 2.2; c.tension_stiffness = c.shear_stiffness = 22; c.compression_stiffness = 14; c.shear_stiffness = 12; c.bending_model = 'ANGULAR'; c.bending_stiffness = raide; c.bending_damping = 1.2; c.tension_damping = c.compression_damping = c.shear_damping = 8; c.vertex_group_mass = 'pin'; c.rest_shape_key = o.data.shape_keys.key_blocks['Basis']
q = m.collision_settings; q.use_collision = True; q.collision_quality = 4; q.distance_min = .008; q.use_self_collision = True; q.self_distance_min = .010; q.self_friction = 4; m.point_cache.frame_end = images + 1
if cas == 'sortie':
    bpy.ops.mesh.primitive_cylinder_add(radius=1.3, depth=.2, vertices=64, location=(0, 0, -.07)); d = bpy.context.object; d.modifiers.new('k', 'COLLISION'); d.collision.thickness_outer = .01
if vent: bpy.ops.object.effector_add(type='WIND', location=(-3, -1, 1), rotation=(0, math.pi / 2, arg('dir', .3))); bpy.context.object.field.strength = vent * 100; bpy.context.object.field.noise = 1
P = []
for f in range(1, images + 2):
    sc.frame_set(f)
    if (f - 1) % garder == 0: e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); X = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get('co', X); P.append(X.reshape(nv + 1, nu + 1, 3) * 100)
os.makedirs(arg('sortie', '.'), exist_ok=True); n = os.path.join(arg('sortie', '.'), f'{arg("nom", cas)}-{G}.npz'); np.savez_compressed(n, p=np.array(P), W=W, L=L); print('SIM', n, np.array(P).shape, np.array(P)[-1].min((0, 1)), np.array(P)[-1].max((0, 1)))
