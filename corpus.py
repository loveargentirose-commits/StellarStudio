from pathlib import Path
from PIL import Image,ImageFilter
import numpy as np
def pairs():
 seen=set()
 for p in sorted(Path('E:/光照贴图研究院').rglob('*Body*LightMap*.png')):
  key=p.stem.lower()
  if key in seen or 'argenti' in key:continue
  prefix=p.name.lower().split('lightmap')[0]
  choices=sorted(q for q in p.parent.glob('*.png') if q.name.lower().startswith(prefix+'color'))
  if not choices:continue
  c=choices[0]
  if Image.open(c).size!=Image.open(p).size:continue
  seen.add(key);yield c,p
def features(im):
 rgb=np.asarray(im);y=im.convert('L');l=np.asarray(y,dtype=np.int16)
 yield from rgb.transpose(2,0,1)
 yield l
 r,g,b=rgb.transpose(2,0,1).astype(np.int16)
 yield r-g;yield g-b;yield np.ptp(rgb,axis=2)
 for scale in [3,18,72]:
  radius=max(1,round(max(im.size)*scale/4096))
  avg=np.asarray(y.filter(ImageFilter.BoxBlur(radius)),dtype=np.int16)
  yield l-avg
  yield np.asarray(Image.fromarray(abs(l-avg).astype('uint8')).filter(ImageFilter.BoxBlur(radius)))
  if scale>3:
   a=np.asarray(im.filter(ImageFilter.BoxBlur(radius)),dtype=np.int16)
   yield a[:,:,0]-a[:,:,1];yield a[:,:,1]-a[:,:,2];yield avg
def hold(p):return p.name.split('_')[1].lower() in ('jade','huohuo','klara','mar','acheron','firefly','kafka')
if __name__=='__main__':
 rng=np.random.default_rng(103);xs=[];ys=[]
 with open('../output/v03/samples.txt','w',encoding='utf8') as f:
  for c,p in pairs():
   print('test' if hold(p) else 'train',c.name,p.name,file=f,flush=True)
   if hold(p):continue
   im=Image.open(c).convert('RGB');w,h=im.size
   i=rng.integers(h,size=11000);j=rng.integers(w,size=len(i))
   xs.append(np.stack([a[i,j] for a in features(im)],1))
   ys.append(np.asarray(Image.open(p).convert('RGB'))[i,j])
 np.savez('../tmp/samples03.npz',x=np.concatenate(xs),y=np.concatenate(ys))
