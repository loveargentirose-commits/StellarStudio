"""Full-resolution material cleanup and RGB coverage, independent of UV layout."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
from corpus import features

def infer(rgb):
 with np.load(Path(__file__).with_name('body.npz')) as z:trees=[z[k] for k in z.files]
 fs=[f.ravel() for f in features(rgb)]
 n=len(fs[0]);result=np.empty((n,5),np.uint8)
 import forest
 # 0.7.1: fixed-depth walk on independent row chunks, run side by side (same leaves as the old
 # recursive walk, integer sums, so the result is identical)
 def part(se):
  s,e=se;XT=np.concatenate([f[s:e].astype(np.int16) for f in fs]);acc=np.zeros((e-s,5),np.int32)
  for t in trees:acc+=t[forest.leaves(t,XT,e-s),4:]
  result[s:e]=(acc+len(trees)//2)//len(trees)
 forest.pmap(part,forest.chunks(n,131072))
 return result.reshape(rgb.height,rgb.width,5)
def blur(a,r):
 return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(r)))

def radius(size,opt):
 return max(1,min(5,round(max(size)/1450*opt.get('clean',1))))

def tidy(a,guide,r,categorical=False):
 # Evaluate only non-flat pixels. Support on opposite sides protects long
 # one-pixel strokes, while a short isolated run gets a wider neighbourhood.
 # 0.7.1: same rule as before, computed on flat indices with per-channel guide planes
 # (about twice as fast, output identical byte for byte).
 h,w=a.shape;pad=r+2;W=w+2*pad
 p=np.pad(a,pad,mode='edge').ravel()
 gp=np.pad(guide,((pad,pad),(pad,pad),(0,0)),mode='edge')
 gc=[gp[:,:,k].ravel().astype(np.int16) for k in range(gp.shape[2])]
 out=a.copy();change=np.zeros_like(a,bool)
 for axis in (0,1):
  d=np.diff(a,axis=axis)!=0
  if axis:change[:,1:]|=d;change[:,:-1]|=d
  else:change[1:]|=d;change[:-1]|=d
 yy,xx=np.where(change)
 tol=0 if categorical else 9
 offsets=[(i,j) for i in range(-r,r+1) for j in range(-r,r+1) if i*i+j*j<=r*r+r//2]
 def gdelta(f,o,c):
  d=np.abs(gc[0][f+o]-c[0])
  for k in range(1,len(gc)):d=np.maximum(d,np.abs(gc[k][f+o]-c[k]))
  return d
 def part(start):
  y=yy[start:start+65536];x=xx[start:start+65536]
  f=(y+pad)*W+(x+pad)
  v=p[f].astype(np.int16)
  keep=np.zeros(len(f),bool)
  for dy,dx in [(1,0),(0,1),(1,1),(1,-1),(2,1),(2,-1),(1,2),(1,-2)]:
   dist=max(1,round((r+1)/max(abs(dy),abs(dx))))
   o=dy*dist*W+dx*dist;o1=dy*W+dx
   keep|=(np.abs(p[f+o]-v)<=tol)&(np.abs(p[f-o]-v)<=tol)&(np.abs(p[f+o1]-v)<=tol)&(np.abs(p[f-o1]-v)<=tol)
  if not categorical:
   # Even a small, high-contrast painted glint can be intentional.
   c=[g[f] for g in gc]
   local=np.maximum.reduce([gdelta(f,o,c) for o in (1,-1,W,-W)])
   support=sum((np.abs(p[f+i*W+j]-v)<10).astype(np.uint8) for i in (-1,0,1) for j in (-1,0,1) if i or j)
   keep|=(local>48)&(support>=3)
  sel=~keep
  if not sel.any():return
  f=f[sel];y=y[sel];x=x[sel]
  c=[g[f] for g in gc]
  # Match neighbouring paint, giving original small colour boundaries a vote.
  vals=np.empty((len(f),len(offsets)),np.uint8);weights=np.empty((len(f),len(offsets)),np.int16)
  for n,(i,j) in enumerate(offsets):
   o=i*W+j
   vals[:,n]=p[f+o]
   delta=gdelta(f,o,c)
   weights[:,n]=1+3*(delta<17)+2*(delta<5)
  if categorical:
   vote=np.stack([(weights*(vals==k)).sum(1) for k in range(8)],1)
   chosen=vote.argmax(1)
  else:
   # weighted median; ties inside equal values cannot change the chosen value, so a stable sort is exact
   order=vals.argsort(axis=1,kind='stable');s=np.take_along_axis(weights,order,1).cumsum(1,dtype=np.int32)
   mid=(2*s>=s[:,-1:]).argmax(1)
   chosen=vals[np.arange(len(f)),order[np.arange(len(f)),mid]]
  out[y,x]=chosen  # chunks touch different pixels and read only the padded input
 import forest
 forest.pmap(part,range(0,len(yy),65536))
 return out

def _rank3(b,fn):
 """3x3 min / max with edge replication: same result as PIL MinFilter(3) / MaxFilter(3), ~20x faster."""
 p=np.pad(b,1,mode='edge')
 r=fn(fn(p[:-2],p[1:-1]),p[2:])
 return fn(fn(r[:,:-2],r[:,1:-1]),r[:,2:])

def clean_ids(k,rgb,opt):
 if opt.get('clean',1)<=0:return k
 r=radius(rgb.size,opt)
 return tidy(tidy(k,np.asarray(rgb),r,True),np.asarray(rgb),1,True)

def finish(out,rgb,opt,edited,regions=None):
 src=np.asarray(rgb);r=radius(rgb.size,opt)
 for n in range(3):
  a=out[:,:,n];b=settle(a,regions) if n else a
  if opt.get('clean',1)>0:
   b=tidy(b,src,r)
   b=tidy(b,src,1)
  # Keep continuous thin source lines even when the larger neighbourhood
  # voted against them. Isolated dots without a matching stroke stay removed.
  if n in (1,2) and opt.get('detail',1)>0:
   y=rgb.convert('L')
   fine=np.asarray(y,dtype=np.int16)-np.asarray(y.filter(ImageFilter.BoxBlur(2)))
   stroke=(abs(fine)>14)&(abs(b.astype(np.int16)-a)>12)
   support=np.zeros_like(stroke)
   pad=np.pad(a,2,mode='edge');h,w=a.shape
   for dy,dx in [(0,1),(1,0),(1,1),(1,-1),(2,1),(2,-1),(1,2),(1,-2)]:
    plus=pad[2+dy:2+dy+h,2+dx:2+dx+w]
    minus=pad[2-dy:2-dy+h,2-dx:2-dx+w]
    support|=(abs(plus.astype(np.int16)-a)<13)&(abs(minus.astype(np.int16)-a)<13)
   b=np.where(stroke&support,a,b)
  # One narrow coverage transition, never interpolate material indices.
  aa=opt.get('aa',1)
  if aa>0:
   soft=blur(b,.63*aa)
   # A narrow source stroke must keep its centre value at near full strength.
   lo=_rank3(b,np.minimum)
   hi=_rank3(b,np.maximum)
   mid=blur(b,1)
   ridge=((hi-lo)>55)&(np.abs(mid.astype(np.int16)-b)>42)
   b=np.where(ridge,(soft.astype(np.uint16)+b.astype(np.uint16))//2,soft).astype(np.uint8)
  a[~edited]=b[~edited]
 return out

def paint_regions(rgb):
 """Connected runs of slowly changing pigment. No wrap across image borders."""
 a=np.asarray(rgb).astype(np.int16)
 def similar(axis):
  d=np.abs(np.diff(a,axis=axis))
  return d.max(2)<=3
 cuts=np.ones(a.shape[:2],bool);cuts[:,1:]=~similar(1)
 runs=np.cumsum(cuts,dtype=np.int32).reshape(cuts.shape)-1
 parent=np.arange(int(runs.max())+1,dtype=np.int32)
 vertical=similar(0)
 # One contact per overlapping run is sufficient.
 vertical[:,1:] &= cuts[1:,1:]|cuts[:-1,1:]|~vertical[:,:-1]
 u,v=runs[1:][vertical],runs[:-1][vertical]
 while len(u):
  np.minimum.at(parent,np.maximum(u,v),np.minimum(u,v))
  while True:
   q=parent[parent]
   if np.array_equal(q,parent):break
   parent=q
  u=parent[u];v=parent[v];m=u!=v;u=u[m];v=v[m]
 regions=parent[runs]
 size=np.bincount(regions.ravel(),minlength=len(parent))
 l=np.asarray(rgb.convert('L'),dtype=np.float32)
 mean=np.bincount(regions.ravel(),l.ravel(),minlength=len(parent))/np.maximum(size,1)
 var=np.bincount(regions.ravel(),(l*l).ravel(),minlength=len(parent))/np.maximum(size,1)-mean**2
 # Do not collapse a whole UV sheet or a broad multi-tone gradient.
 valid=(size>=36)&(size<l.size*.006)&(var<28)
 return regions,valid

def settle(a,regions):
 if regions is None:return a
 ids,valid=regions
 m=valid[ids]
 if not m.any():return a
 # A real observed value wins. Averaging categorical IDs would create new materials.
 code=ids[m].astype(np.int64)*256+a[m]
 key,count=np.unique(code,return_counts=True)
 order=np.argsort(count,kind='stable')
 table=np.zeros(len(valid),np.uint8)
 table[key[order]//256]=(key[order]%256).astype(np.uint8)
 out=a.copy();out[m]=table[ids[m]]
 return out
