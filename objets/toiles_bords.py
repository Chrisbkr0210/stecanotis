# fond l'ombre (jamais l'objet) vers 0 sur les bords : python bords.py fichier.png [part]
import sys, numpy as np
from PIL import Image
f=sys.argv[1]; p=float(sys.argv[2]) if len(sys.argv)>2 else .1
a=np.asarray(Image.open(f).convert('RGBA')).copy(); H,W=a.shape[:2]; m=p*max(H,W)
x=np.minimum(np.arange(W),W-1-np.arange(W))/m; y=np.minimum(np.arange(H),H-1-np.arange(H))/m
s=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1)); k=s(x)[None]*s(y)[:,None]
o=a[...,3]>200
if (o&(k<.999)).any(): print('attention : objet dans la marge, laissé tel quel', int((o&(k<.999)).sum()))
v=a[...,3].astype(float); a[...,3]=np.where(o,v,v*k).round(); Image.fromarray(a).save(f,optimize=True)
al=a[...,3]; print(f,'alpha bords',al[0].max(),al[-1].max(),al[:,0].max(),al[:,-1].max())
