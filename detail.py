"""Discrete hair masks and colour/context based garment classification."""
import numpy as np
from PIL import Image,ImageFilter
from pathlib import Path
HAIR=np.array([[254,0,0],[255,100,0],[255,160,50]],np.uint8)
def majority(mask,r):
 # On a binary mask the square median equals a strict majority.
 a=np.pad(mask.astype(np.int32),r,mode='edge')
 a=np.pad(a,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
 n=2*r+1
 return a[n:,n:]-a[:-n,n:]-a[n:,:-n]+a[:-n,:-n]>n*n//2
def cut(rgb,opt):
 a=np.asarray(rgb);r,g,b=a.transpose(2,0,1).astype(np.int16)
 radius=max(2,round(max(rgb.size)*opt.get('median',7)/2048))
 red=np.mean((r>g+55)&(r>b+50))>.35
 if red:
  # The green component separates the red paint from pale pink/white reflections.
  dark=g<round(44+35*(opt.get('shadow',1)-1))
  dark=regions(r,g,dark)
  light=(np.minimum(g,b)>=round(111+85*(1-opt.get('shine',1))))&(r>=181)&(np.abs(g-b)<38)
 else:
  y=np.asarray(rgb.convert('L'));lo,hi=np.percentile(y,[12,86])
  dark=y<lo+(.32+.42*(opt.get('shadow',1)-1))*max(1,hi-lo)
  light=(y>max(165,hi+12+55*(1-opt.get('shine',1))))&(np.ptp(a,axis=2)<84)
 sm=majority(majority(dark,radius),max(1,radius//2))
 # Retain narrow tips at high contrast boundaries, never blur the final palette.
 y=rgb.convert('L');edge=np.asarray(y.filter(ImageFilter.MaxFilter(5)))-np.asarray(y.filter(ImageFilter.MinFilter(5)))
 sm=np.where((edge>24)&(majority(dark,1)==dark),dark,sm)
 result=(~sm).astype(np.uint8)
 result[majority(light,1)|(light&(edge>32))]=2
 return result
def features(rgb):
 a=np.asarray(rgb);y=rgb.convert('L');l=np.asarray(y,dtype=np.int16)
 r,g,b=a.transpose(2,0,1).astype(np.int16)
 fs=[r,g,b,l,r-g,g-b,r-b,np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])]
 for scale in [3,22,86,210]:
  rad=max(1,round(scale*max(rgb.size)/4096))
  avg=np.asarray(y.filter(ImageFilter.BoxBlur(rad)),dtype=np.int16)
  mean=np.asarray(rgb.filter(ImageFilter.BoxBlur(rad)),dtype=np.int16)
  dev=np.asarray(Image.fromarray(np.abs(l-avg).astype('uint8')).filter(ImageFilter.BoxBlur(rad)))
  fs.extend([mean[:,:,0],mean[:,:,2],avg,l-avg,dev,mean[:,:,0]-mean[:,:,1],mean[:,:,1]-mean[:,:,2]])
 for f in fs:yield f
def fit(x,y,seed):
 # Randomized classification trees. Leaves predict a joint material and lighting class.
 rng=np.random.default_rng(seed);forest=[]
 for tree in range(5):
  nodes=[]
  def split(ix,depth):
   pos=len(nodes);target=y[ix];counts=np.bincount(target,minlength=512)
   nodes.append([-1,0,0,0,int(counts.argmax())])
   if depth>=15 or len(ix)<22 or counts.max()>.985*len(ix):return pos
   sub=rng.choice(ix,min(600,len(ix)),replace=False);t=y[sub];best=-1
   for f in rng.choice(x.shape[1],10,replace=False):
    v=x[sub,f];thresholds=np.unique(np.percentile(v,[12,30,50,70,88]).astype(int))
    for q in thresholds:
     m=v<=q;n=int(m.sum())
     if min(n,len(m)-n)<4:continue
     score=0
     for z in (t[m],t[~m]):
      c=np.bincount(z);d=np.bincount(z//64)
      score+=(c@c+2*(d@d))/len(z)
     if score>best:best=score;choice=f,q
   if best<0:return pos
   f,q=choice;m=x[ix,f]<=q
   left=split(ix[m],depth+1);right=split(ix[~m],depth+1)
   nodes[pos]=[f,int(q),left,right,0];return pos
  split(rng.integers(len(y),size=len(y)),0);forest.append(np.array(nodes,np.int32))
 return forest
G=np.array([0,25,60,89,100,110,140,170])
B=np.array([0,33,74,114,130,162,193,219])
def predict(rgb):
 with np.load(Path(__file__).with_name('silver.npz')) as z:trees=[z[k] for k in z.files]
 fs=[f.ravel() for f in features(rgb)];w,h=rgb.size;out=np.empty((h,w),np.int16)
 import forest
 def part(start):  # 0.7.1: strips are independent; fixed-depth walk gives the same leaves as the old recursion
  s=slice(start,start+512);n=out[s].size;rows=np.arange(n)
  XT=np.concatenate([f[start*w:start*w+n].astype(np.int32) for f in fs])
  v=np.stack([tree[forest.leaves(tree,XT,n),4] for tree in trees])
  score=np.stack([2*((v//64)==(u//64)).sum(0)+(v==u).sum(0) for u in v])
  out[s]=v[score.argmax(0),rows].reshape(-1,w)
 forest.pmap(part,range(0,h,512))
 labels=(out//64).astype(np.uint8)
 # Suppress isolated labels only where the source has no sharp edge.
 l=np.asarray(rgb.convert('L'))
 import refine
 edge=refine._rank3(l,np.maximum)-refine._rank3(l,np.minimum)
 clean=labels.copy()
 for i in range(8):
  clean[majority(labels==i,3)&(edge<14)]=i
 return clean,G[(out//8)%8],B[out%8]
def regions(r,g,dark):
 # Join flat paint and gradual shading, stopping at abrupt pigment changes.
 h,w=r.shape
 idx=np.arange(h*w,dtype=np.int32).reshape(h,w)
 l=Image.fromarray(r.astype('uint8'))
 edge=np.asarray(l.filter(ImageFilter.MaxFilter(5)))-np.asarray(l.filter(ImageFilter.MinFilter(5)))>10
 pairs=[]
 for a,b in [(np.s_[:,1:],np.s_[:,:-1]),(np.s_[1:,:],np.s_[:-1,:])]:
  m=(np.abs(r[a]-r[b])<=3)&(np.abs(g[a]-g[b])<=2)
  m &= ~edge[a]&~edge[b]
  pairs.append((idx[a][m],idx[b][m]))
 parent=idx.ravel().copy()
 u,v=map(np.concatenate,zip(*pairs))
 while len(u):
  high=np.maximum(u,v);low=np.minimum(u,v)
  np.minimum.at(parent,high,low)
  while True:
   p=parent[parent]
   if np.array_equal(p,parent):break
   parent=p
  u=parent[u];v=parent[v];m=u!=v;u=u[m];v=v[m]
 size=np.bincount(parent,minlength=h*w)
 votes=np.bincount(parent,weights=dark.ravel(),minlength=h*w)
 return np.where((size[parent]>80)&(size[parent]<h*w*.12),(votes*2>=size)[parent],dark.ravel()).reshape(h,w)

