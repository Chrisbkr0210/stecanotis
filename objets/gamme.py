# La photo de famille de l'accueil. u = vers la droite de l'image, v = vers le fond, en mm. --modele large | haute
import sys, os; I = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [I, os.path.dirname(I)]
import studio as S, bpy, math, seau as SE, contenants as C, papier as P, feuilles as F, disques as D, ponceuses as PO
from mathutils import Matrix, Vector
AZ = -22; a = math.radians(AZ)
def lieu(u, v): return u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)
def bouger(f, u, v, rot=0, z=0, bascule=0):   # construit à l'origine, puis place d'un bloc
    av = set(bpy.data.objects); f(); x, y = lieu(u, v); M = Matrix.Translation(Vector((S.mm(x), S.mm(y), S.mm(z)))) @ Matrix.Rotation(math.radians(AZ + rot), 4, 'Z') @ Matrix.Rotation(math.radians(bascule), 4, 'X')
    for o in set(bpy.data.objects) - av:
        if o.parent is None: o.matrix_world = M @ o.matrix_world
def debout(c, u, v, rot=0, pench=78): bouger(lambda: D.disque_sol(c), u, v, rot, z=216 * math.sin(math.radians(pench)) + 3, bascule=pench)
def mousses(u, v):
    for i, (c, du, dv, r) in enumerate((('blanche', 0, 0, 0), ('bleue', 5, -4, 30), ('orange', -4, 5, 70), ('noire', 6, 2, 110))): bouger(lambda c=c: D.mousse(c), u + du, v + dv, r, z=i * 30.5)
S.debut(monde=S.arg('monde', .2)); c = bpy.context.scene.cycles; c.transparent_max_bounces = 48; c.diffuse_bounces = 7; c.transmission_bounces = 12; c.max_bounces = 14; bpy.context.scene.cycles_curves.shape = 'RIBBONS'
m = S.arg('modele', 'large'); L = m == 'large'
def seau20():
    x, y = lieu(*(10, 90) if L else (-60, 90)); g = SE.seau('20', x, y); SE.lingette(3, x, y, z=getattr(g, 'haut', None))
seau20()
if L:
    bouger(lambda: P.rouleau(200, 290, graine=1), -262, 215, 20); bouger(lambda: P.rouleau(170, 230, graine=2), -425, 120, -10)
    bouger(lambda: C.bidon_30(rot=203, face=1), 372, 190); bouger(lambda: C.bidon_5(rot=-34), 196, -40); bouger(lambda: C.bidon_1(rot=192), 318, -196)
    bouger(lambda: P.rouleau(300, 260, graine=5), 640, 420, 0); debout("bleu", 640, 205, -8)
    for i, k in enumerate(('rouge', 'vert')): bouger(lambda k=k: D.disque_sol(k), 598 + 6 * i, -110 - 4 * i, 40 * i, z=27 * i)
    bouger(F.haccpro50, -330, -90, 14); mousses(-112, -262); bouger(PO.ponceuse_ronde, 70, -352, 8)
    cam = dict(cible=(*lieu(118, 0), 200), distance=1590 * 85 / 36, hauteur=20)
else:
    bouger(lambda: P.rouleau(200, 290, graine=1), -300, 180, 20); bouger(lambda: C.bidon_30(rot=203, face=1), 262, 215); bouger(lambda: C.bidon_5(rot=-34), 165, -60)
    bouger(F.haccpro50, -240, -170, 14); mousses(20, -235); bouger(PO.ponceuse_ronde, 215, -270, 8); cam = dict(cible=(*lieu(-15, 0), 205), distance=1040 * 85 / 36, hauteur=20)
S.lumieres(620, force=S.arg("force", .4)); S.sol(); S.photo(azimut=AZ, focale=85, f=22, **cam)
