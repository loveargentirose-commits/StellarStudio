import refine
import detail,hashlib
import hair as hairgen
import decor
import bodyskin,bodygb
import clean,markseg,collections
SPECK=1  # 0.8 default speck cleanup strength (UI slider 0-2)
import io,json,zipfile,secrets,webbrowser,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np
from PIL import Image,ImageFilter
root=Path(__file__).resolve().parent
ids=np.array([16,48,80,112,143,175,207,239],np.uint8)
# 0.5: skin (label 1) is material region 1 at A=5 (about 2 % opacity, official skin uses A 0-6);
# plain cloth (label 0) moves to region 2. Silver profile keeps Argenti's own order.
ids_generic=np.array([48,5,80,112,143,175,207,239],np.uint8)
swap01=np.array([1,0,2,3,4,5,6,7],np.uint8)
palette=np.array([[108,128,177],[251,178,147],[242,195,73],[192,219,235],[169,108,190],[142,83,61],[46,196,179],[184,216,106]],np.uint8)
warm=np.array([[156,145,175],[248,179,164],[205,148,93],[147,164,198],[181,136,182],[156,113,106],[125,152,211],[198,154,174]])
def png(im):
 f=io.BytesIO();im.save(f,'PNG',compress_level=2);return f.getvalue()
# 0.7: shadow ramps fitted to 37 official Festivity characters (353 material groups, 37 hair ramps):
# light lavender-grey shadow, peach skin, change to white between x~0.73 and 0.85.
# Cloth shadow follows the group's albedo a little (leave-one-character-out error 13.1 -> 12.0).
_KX=[0,8,16,24,32,36,38,44,52,60,80,110,150,180,186,190,194,198,202,206,210,212,214,216,218,255]
RAMP_KNOTS={'warm':(_KX,[-.26,.13,.16,.17,.14,-.05,-.21,-.17,-.11,-.08,-.02,0,.02,.05,.07,.11,.2,.29,.36,.46,.54,.64,.75,.89,1,1]),
            'cool':(_KX,[-.29,.13,.15,.15,.14,-.1,-.24,-.21,-.16,-.1,0,0,0,.01,.01,.01,.01,.01,.01,.01,.01,.19,.46,.76,1,1]),
            'hair_warm':([0,10,30,36,38,60,110,190,200,205,210,214,216,220,255],[-.25,.17,.17,-.12,-.26,-.02,0,.11,.27,.38,.47,.65,.84,1,1]),
            'hair_cool':([0,10,30,36,38,60,110,190,210,212,214,216,220,255],[-.25,.18,.18,-.11,-.28,-.02,0,.01,.01,.25,.43,.75,1,1])}
RAMP_SKIN={'warm':[250,229,223],'cool':[251,229,225]}
RAMP_HAIR={'warm':[216,207,218],'cool':[216,212,226]}
HAIR_LUM=174.0;HAIR_CHROMA=np.array([8.2,-6.8,-1.4],np.float32)
# shadow = feats(albedo) @ W ; feats = [1, c-l, l, max-min, (c-l)*(max-min)] on 0..1 colour
RAMP_W={'warm':np.array([[204.2,195.3,204.0],[74.4,-4.1,-35.4],[-31.8,-3.5,-59.5],[-42.6,7.5,94.8],[10.1,9.6,17.2],[-5.5,.4,2.3],[-117.5,-37.0,4.2],[79.9,73.2,94.4],[37.6,-36.2,-98.6]]),
        'cool':np.array([[205.1,203.0,213.3],[47.9,7.7,2.7],[-25.8,-25.8,-27.9],[-22.1,18.2,25.2],[9.4,9.1,18.3],[6.7,6.5,12.3],[-88.6,-44.8,-31.1],[82.4,78.7,60.4],[6.2,-33.9,-29.4]])}
RAMP_CLOTH={'warm':[208,200,214],'cool':[215,213,228]}
# Specular inputs Apply.py writes per material group (group 1 = skin: no highlight).
# 0.7: every official body material in 37 characters uses n=10, roughness .02, intensity 1 (medians);
# colour: group 1 black (skin), group 2 mostly black / dim, other groups ~0.7-0.8 grey.
SPECULAR=[[(0,0,0),10,.02,1],[(.4,.4,.4),10,.02,1]]+[[(.75,.75,.75),10,.02,1] for _ in range(6)]
def apply_specular():return [list(map(lambda v:list(v) if isinstance(v,tuple) else v,r)) for r in SPECULAR]
def apply_params():
 out={}
 for i,(c,n,w,k) in enumerate(SPECULAR,1):out.update({f'Specular Color {i}':list(c),f'Specular Shininess {i}':n,f'Specular Roughness {i}':w,f'Specular Intensity {i}':k})
 return out
def _shadow_feats(c):
 c=np.asarray(c,np.float64)/255;l=c.mean();rng=c.max()-c.min()
 return np.concatenate([[1],c-l,[l],[rng],(c-l)*rng])
def ramp(hair,cool,tint,tones,silver=False):
 kind='cool' if cool else 'warm'
 x=np.arange(256)
 rows=[]
 # silver (Argenti) profile: groups are in natural order and none is skin
 for i in ([4] if hair else (range(8) if silver else swap01)):
  if hair:
   prof=np.interp(x,*RAMP_KNOTS['hair_'+kind])[:,None]
   S=np.array(RAMP_HAIR[kind],np.float32)
   t=np.asarray(tones[0],np.float32) if tones is not None else np.zeros(3)
   if t.max()>0:S=S+.25*((t-t.mean())-HAIR_CHROMA)+.1*(t.mean()-HAIR_LUM)
  else:
   prof=np.interp(x,*RAMP_KNOTS[kind])[:,None]
   t=np.asarray(tones[i],np.float32) if tones is not None else np.zeros(3)
   if i==1 and not silver:S=np.array(RAMP_SKIN[kind],np.float32)
   elif t.max()>0:S=np.clip(_shadow_feats(t)@RAMP_W[kind],140,250).astype(np.float32)
   else:S=np.array(RAMP_CLOTH[kind],np.float32)
  S=255+(S-255)*tint
  row=np.clip(S+(255-S)*prof,0,255).astype('uint8')
  rows.extend([row,row])
 return Image.fromarray(np.array(rows[::-1]))
def ramp_classic(hair,cool,tint,tones,silver=False):
 rows=[]
 for i in ([4] if hair else (range(8) if silver else swap01)):
  style=silverStyle[i] if silver else i
  base=warm[style].copy() if not hair else np.array([170,130,156])
  # Shift shadow hue toward the dominant local colour without baking albedo twice.
  tone=tones[i]
  base=np.clip(base+.21*(tone-tone.mean()),65,250)
  if cool:base=base*[.77,.86,1]+[0,0,22]
  base=255+(base-255)*tint
  x=np.arange(256)/255
  edge=[.55,.47,.61,.59,.52,.58,.62,.51][style]
  a=np.clip((x-edge+.035)/.07,0,1)
  a=.12*x+.88*a*a*(3-2*a)
  row=np.clip(base+(255-base)*a[:,None],0,255).astype('uint8')
  rows.extend([row,row])
 return Image.fromarray(np.array(rows[::-1]))
silverNames=['基础 / 内衬','浅色布料','红布 / 花饰','深色硬质','金属金','深色软料','链饰 / 局部反光','银甲']
silverStyle=[0,7,4,5,2,0,6,3]
memo={}
base_cache={}
hair_memo={}
skin_memo={}
gb_memo={}
regions_memo={}
pre_memo={}
mask_memo={}
color_png={}
decoded={}
_executor=None
def _pool():
 global _executor
 if _executor is None:
  import concurrent.futures,os
  _executor=concurrent.futures.ThreadPoolExecutor(max_workers=max(2,min(4,os.cpu_count() or 2)))
 return _executor
def op_mask(rgb,op,w,h):
 """Selection for one edit. Returns (slice, bool mask within slice).
 brush: circle; match: same colour anywhere; region: connected same colour (click = whole piece);
 similar: every sparkle like the clicked one; decor: all suggested sparkles."""
 tool=op.get('tool','brush');full=np.s_[:,:]
 if tool not in('combo','seg'):x,y0=min(w-1,max(0,int(op['x']*w))),min(h-1,max(0,int(op['y']*h)))
 if tool=='combo':
  # 0.8.2: one material's selection built from ordered add / subtract clicks
  sel=np.zeros((h,w),bool)
  for part in op.get('parts',[]):
   ps,pm=op_mask_cached(rgb,part,w,h,op.get('_key'))
   if part.get('sign',1)<0:sel[ps]&=~pm
   else:sel[ps]|=pm
  return full,sel
 if tool=='seg':
  # 0.8.3: green / red marker points, solved together (markseg)
  return full,markseg.segment(rgb,op.get('points',[]),op.get('tol',16))
 if tool=='rect':
  # 0.8: box selection (x, y) to (x2, y2), fractions of the image size
  x2,y2=min(w-1,max(0,int(op.get('x2',op['x'])*w))),min(h-1,max(0,int(op.get('y2',op['y'])*h)))
  a,b=sorted((x,x2));c,d=sorted((y0,y2));s=np.s_[c:d+1,a:b+1]
  return s,np.ones((d-c+1,b-a+1),bool)
 if tool=='match':
  d=np.abs(rgb.astype(np.int16)-rgb[y0,x].astype(np.int16)).max(2)
  return full,d<=op.get('tol',16)
 if tool=='region':return full,decor.region(rgb,x,y0,op.get('tol',16))
 if tool=='similar':
  m=decor.similar(rgb,x,y0)
  return full,(m if m is not None else np.zeros((h,w),bool))
 if tool=='decor':return full,decor.candidates(rgb)[0]
 radius=max(1,int(op.get('radius',1)*max(w,h)/100))
 a,c=max(0,x-radius),max(0,y0-radius);s=np.s_[c:y0+radius+1,a:x+radius+1]
 yy,xx=np.ogrid[c:min(h,y0+radius+1),a:min(w,x+radius+1)]
 return s,(xx-x)**2+(yy-y0)**2<=radius**2
op_cache={}
def op_mask_cached(rgb,op,w,h,img_key):
 """Each edit's selection is computed once per image; replaying earlier edits is then cheap."""
 k=(img_key,w,h,json.dumps({a:op.get(a) for a in ('tool','x','y','x2','y2','radius','tol','parts','points')},sort_keys=True))
 hit=op_cache.get(k)
 if hit is None:
  s,m=op_mask(rgb,dict(op,_key=img_key) if op.get('tool')=='combo' else op,w,h)
  if len(op_cache)>60:op_cache.clear()
  op_cache[k]=hit=(s,np.packbits(m),m.shape)
 s,p,shape=hit
 return s,np.unpackbits(p,count=shape[0]*shape[1]).reshape(shape).astype(bool)
def generate_hair(im,opt,old=None):
 """0.4 hair: learned shadow / highlight layers, preset channel values, layer edits."""
 rgb=np.asarray(im.convert('RGBA'))[:,:,:3].copy();h,w=rgb.shape[:2]
 if old and old.size!=im.size:raise ValueError('已有贴图尺寸不一致')
 key=(hashlib.sha256(rgb.tobytes()).digest(),rgb.shape)
 if hair_memo.get('key')!=key:hair_memo.clear();hair_memo['key']=key;hair_memo['model']=hairgen.masks(rgb)
 ps,ph=hair_memo['model']
 fixed=hairgen.use_classic(rgb,opt) or hairgen.collapsed(ps,opt);opt['engine_used']='classic' if fixed else 'model'
 if fixed:
  # 0.3 red-hair rule: recomputed when the shadow slider moves, cached per value.
  ck=('classic',opt.get('shadow',1))
  if ck not in hair_memo:hair_memo[ck]=hairgen.classic_shadow(rgb,opt)
  ps=hair_memo[ck]
 dark,hi=hairgen.layers(ps,ph,opt,fixed)
 dark=dark.copy();hi=hi.copy();op_px=[]
 if 'decor' not in hair_memo:hair_memo['decor']=decor.candidates(rgb)[1]
 opt['decor_count']=hair_memo['decor']
 for op in opt.get('ops',[]):
  s,m=op_mask_cached(rgb,op,w,h,key);op_px.append(int(m.sum()))
  if op.get('action'):
   # 0.8 box re-judge on the hair layers: G = shadow layer, B = highlight layer
   for layer,c in ((dark,'G'),(hi,'B')):
    if c not in op.get('ch','GB'):continue
    sub=layer[s]
    if op['action']=='unify':sub[m]=sub[m].mean()>.5
    else:sub[:]=np.where(m,clean.speck(sub.astype(np.uint8)*255,m,clean.radius(w,h),.35,[128])>127,sub)
   continue
  k=int(op.get('id',0))
  if k==0:dark[s][m]=True
  elif k==1:dark[s][m]=False
  elif k==2:hi[s][m]=True
  else:hi[s][m]=False
 p=hairgen.params(opt);opt['hair_values']=p
 out=hairgen.encode(dark,hi,p)
 if old is not None and opt.get('keep',True) and 'A' in old.getbands():out[:,:,3]=np.asarray(old.getchannel('A'))
 labels=np.where(hi,2,np.where(dark,0,1)).astype(np.uint8)
 opt['silver']=False;opt['op_px']=op_px
 return Image.fromarray(out),labels
def _prepass(rgb,w,h):
 """Blurs and first colour-rule labels; depend only on the image (cached per image in 0.7.1)."""
 y=rgb.convert('L');rad=max(2,round(max(w,h)/120))
 near=np.asarray(y.filter(ImageFilter.BoxBlur(2)))
 far=np.asarray(y.filter(ImageFilter.BoxBlur(rad)))
 wide=np.asarray(y.filter(ImageFilter.BoxBlur(rad*2)))
 sq=np.asarray(Image.fromarray((np.asarray(y,dtype='float32')**2/255).astype('uint8')).filter(ImageFilter.BoxBlur(rad*2)))
 contrast=np.sqrt(np.maximum(0,sq.astype('float32')*255-wide.astype('float32')**2))

 src=np.asarray(rgb);labels=np.zeros((h,w),np.uint8)
 # Process strips to keep 4K memory bounded.
 for j in range(0,h,192):
  s=slice(j,j+192);r,g,b=src[s].astype('float32').transpose(2,0,1)
  v=np.maximum.reduce([r,g,b]);sat=v-np.minimum.reduce([r,g,b])
  l=.299*r+.587*g+.114*b;d=far[s]-l;fine=near[s]-l
  k=labels[s]
  k[(v>170)&(sat<35)]=7
  k[(r>b+12)&(r>g)&(g>b-10)&(v<155)&(g>r*.54)]=5
  k[(sat>75)&(v>110)&(b>r+25)&(d<4)]=6
  k[(r>g*1.5)&(r>b*1.4)&(v>75)]=4
  k[(g>r*1.3)&(g>b*1.18)&(g>45)]=6
  k[(b>g+14)&(r>g+10)&(v>90)]=4
  k[(sat<28)&(l>73)&((contrast[s]>20)|((b>=r)&(l<210)))]=3
  k[(r>g+5)&(g>b+16)&(r>110)&(g>78)]=2
  k[(r>175)&(g>116)&(r>=g)&(r>b+4)&(g-b<18)&(r-g>9)&(r-g<70)&(b>126)&(b<=g+6)&(contrast[s]<38)]=1
 return near,far,labels
def generate(im,opt,old=None):
 hair=opt.get('hair',False)
 if hair:return generate_hair(im,opt,old)
 rgb=im.convert('RGB');w,h=im.size
 if old and old.size!=im.size:raise ValueError('已有贴图尺寸不一致')
 imgkey=(hashlib.sha256(rgb.tobytes()).digest(),rgb.size)
 if imgkey not in pre_memo:
  pre_memo.clear();pre_memo[imgkey]=_prepass(rgb,w,h)
 near,far,labels0=pre_memo[imgkey]
 src=np.asarray(rgb);labels=labels0.copy();skin_det=None;gbp=None;gpl=None
 out=np.empty((h,w,4),np.uint8)
 profile=opt.get('profile','auto')
 thumb=np.asarray(rgb.convert('L').resize((12,6),Image.Resampling.BOX))
 bits=np.packbits(thumb>np.median(thumb)).tobytes()
 # Select the character-specific model only when the atlas layout matches.
 signature=1.85<w/h<2.15 and sum((a^b).bit_count() for a,b in zip(bits,bytes.fromhex('fc1f43fc7ec5841043')))<=7
 silver=not hair and (profile=='silver' or (profile=='auto' and signature))
 opt['silver']=bool(silver)
 key=(imgkey[0],rgb.size,hair,silver)
 key=(key,str([opt.get(k) for k in ('shadow','shine','median')]) if hair else '')
 jobs={}
 if not hair and not silver and key not in memo:
  # 0.7.1: material inference, skin, learned G/B and paint regions do not depend on each other;
  # run them side by side (results are identical to running them one after another).
  arr=np.asarray(rgb);bodyskin.load();bodygb.load();bodyskin.cached_features(bodyskin.small(arr))
  ex=_pool()
  jobs['infer']=ex.submit(refine.infer,rgb)
  if opt.get('skin','flat')!='off' and ('skin',key) not in skin_memo:jobs['skin']=ex.submit(bodyskin.probability,arr)
  if opt.get('body_hi','learned')=='learned' and ('gb',key) not in gb_memo:jobs['gb']=ex.submit(bodygb.highlight_maps,arr)
  if ('regions',key) not in regions_memo:jobs['regions']=ex.submit(refine.paint_regions,rgb)
 if key not in memo:
  memo.clear();memo[key]=detail.cut(rgb,opt) if hair else (detail.predict(rgb) if silver else jobs['infer'].result() if 'infer' in jobs else refine.infer(rgb))
 if 'regions' in jobs:regions_memo.clear();regions_memo[('regions',key)]=jobs['regions'].result()
 if 'skin' in jobs:skin_memo.clear();skin_memo[('skin',key)]=jobs['skin'].result()
 if 'gb' in jobs:gb_memo.clear();gb_memo[('gb',key)]=jobs['gb'].result()
 if hair:labels=memo[key].copy()
 elif silver:
  predicted,pg,pb=memo[key];labels=predicted.astype('uint8')
 else:
  learned=memo[key]
  # Require actual specular evidence before tagging bright neutral cloth as silver.
  labels[(labels==3)&(learned[:,:,3]<18)]=7
  labels[(labels==7)&(learned[:,:,3]>59)]=3
  labels[(labels==2)&(learned[:,:,3]<10)&(learned[:,:,2]<18)]=0
  labels[(labels==6)&(learned[:,:,3]<8)]=0
  if opt.get('skin','flat')!='off':
   # Learned skin detector replaces the 0.3 skin colour rule.
   sk=('skin',key)
   if sk not in skin_memo:skin_memo.clear();skin_memo[sk]=bodyskin.probability(np.asarray(rgb))
   thr=np.clip(0.5-0.2*(opt.get('skinamt',1)-1),0.1,0.9)
   if mask_memo.get('k')!=(sk,float(thr)):mask_memo.clear();mask_memo['k']=(sk,float(thr));mask_memo['m']=bodyskin.mask(skin_memo[sk],thr)
   skin=mask_memo['m'].copy()
   labels[labels==1]=0;labels[skin]=1;skin_det=skin
  if opt.get('body_hi','learned')=='learned':
   # 0.6: highlight strength (B) from the learned model, trained on 58 official body maps.
   gk=('gb',key)
   if gk not in gb_memo:gb_memo.clear();gb_memo[gk]=bodygb.highlight_maps(np.asarray(rgb))
   gbp,gpl=gb_memo[gk]
 inherit=old is not None and opt.get('keep',True) and 'A' in old.getbands()
 if inherit:
  alpha=np.asarray(old.getchannel('A'))
  if not hair:labels=np.minimum(alpha//32,7).astype(np.uint8);labels=labels.copy() if silver else swap01[labels]
 cache_key=(key,hashlib.sha256(alpha.tobytes()).digest() if inherit else None,
            tuple(opt.get(k,1) for k in ('shadow','shine','clean','aa','detail','skinamt')),opt.get('speck',SPECK),opt.get('skin','flat'),opt.get('body_hi','learned'),opt.get('body_g','learned'))
 cached=base_cache.get(cache_key)
 if cached is None and opt.get('ops'):
  generate(im,dict(opt,ops=[]),old)
  cached=base_cache[cache_key]
 if cached is None and not hair and opt.get("clean",1)>0:
  if ('regions',key) not in regions_memo:regions_memo.clear();regions_memo[('regions',key)]=refine.paint_regions(rgb)
  regions=regions_memo[('regions',key)]
 else:regions=None
 if cached is not None:
  original,original_ids=cached
  if not opt.get('ops'):return Image.fromarray(original.copy()),original_ids.copy()
  labels=original_ids.copy()
 elif not hair and not inherit:labels=refine.clean_ids(refine.settle(labels,regions),rgb,opt)
 edited=np.zeros((h,w),bool)
 post=[]  # channel values and 0.8 box re-judge, applied in order on the finished map
 op_px=[];opt['op_px']=op_px
 for op in opt.get('ops',[]):
  channel=op.get('channel','ID')
  s,m=op_mask_cached(src,op,w,h,key);op_px.append(int(m.sum()))
  if op.get('action') or channel!='ID':post.append((op,s,m))
  else:labels[s][m]=op['id'];edited[s][m]=True
 for j in range(0,h,192):
  s=slice(j,j+192)
  if cached is not None and not edited[s].any():continue  # untouched strips come from the cached base map
  # 0.7.1: on the cached path only the columns that hold edited pixels are recomputed (every value
  # below is per pixel, so the result is the same as recomputing the whole strip).
  if cached is not None:
   cols=np.nonzero(edited[s].any(0))[0];c0,c1=int(cols[0]),int(cols[-1])+1
  else:c0,c1=0,w
  S2=(s,slice(c0,c1))
  k=labels[S2];l=np.asarray(rgb.crop((c0,j,c1,min(j+192,h))).convert('L'),dtype='float32')
  d=far[S2]-l;fine=near[S2]-l;skin=(k==1)&(not hair)
  line=np.clip((fine-9)/32,0,1)*np.clip((110-l)/80,0,1)
  shade=np.clip((d-10)/55,0,1)*np.where(skin,.12,1)
  bright=np.clip((-d-12)/65,0,1)
  if hair:
   out[s,c0:c1,:3]=detail.HAIR[np.minimum(k,2)]
   out[s,c0:c1,3]=alpha[S2] if inherit else 255
   continue
  else:
   if silver:k=np.take(silverStyle,k);skin=k==1;shade=np.clip((d-10)/55,0,1)*np.where(skin,.12,1)
   base=np.take([0,0,128,118,35,18,115,0],k);gain=np.take([0,0,88,94,70,32,94,0],k)
  strength=opt.get('shadow',1)
  G=100-strength*np.maximum(100*shade,100*line)+12*bright*(~skin)
  B=(base+gain*bright)*opt.get('shine',1)*(1-line)*(1-.45*shade)
  if silver:
   auto=~edited[S2]
   G=np.where(auto,100+(pg[S2]-100)*strength,G)
   B=np.where(auto,pb[S2]*opt.get('shine',1),B)
  else:
   # Separate ink, inset shadows, material body and painted glints.
   metal=np.isin(k,[2,3,6])
   G=np.where(line>.62,0,np.where((d>24)&~skin,25,np.where((d>12)&~skin,65,np.where(metal&(-d>19),130,100))))
   G=100+(G-100)*strength
   B=np.where((line>.52)|(d>29),0,base+gain*np.select([-d>34,-d>13,d>12],[1,.48,-.35],0))*opt.get('shine',1)
   pred=learned[S2].astype(np.float32)
   auto=~edited[S2];prob=pred[:,:,3];dark=pred[:,:,4]
   # Consensus controls broad shadow, while ink and material glints retain priority.
   level=np.select([dark>=75,dark>=51,dark>=36],[10,30,65],100)
   level=np.where((pred[:,:,1]>109)&metal,125,level)
   level=np.where(skin& (line<.5),100,level)
   # Use strong local negative transitions even on coloured seams.
   level=np.where((d>15)&~skin,np.minimum(level,60),level)
   level=np.where((d>24)&~skin,np.minimum(level,25),level)
   level=np.where((line>.48)|((fine>24)&(l<145)),0,level)
   G=np.where(auto,100+strength*(level-100),G)
   glint=np.select([prob>78,prob>53,prob>31,prob>16],[155,120,75,32],0)
   glint=np.where(metal&(prob>=22),np.maximum(glint,.65*base),glint)
   glint=np.where((prob<31)&~metal,0,glint)
   glint=np.where(metal&(prob>18)&(-d>22),np.maximum(glint,185),glint)
   glint=np.where((prob>22)&(-fine>12)&(-d>19),np.maximum(glint,135),glint)
   glint=np.where((line>.52)|(dark>79)|skin,0,glint)
   if gbp is not None:glint=np.where((line>.52)|skin,0,bodygb.b_levels(gbp[S2]))
   B=np.where(auto,glint*opt.get('shine',1),B)
  A=(ids if silver else ids_generic)[labels[S2]]
  if inherit:A=np.where(edited[S2]& (not hair),A,alpha[S2])
  for n,val in enumerate([255*(1-line),G,B,A]):out[s,c0:c1,n]=np.clip(np.rint(val),0,255)
 if cached is not None:
  out[~edited]=original[~edited]
 else:
  if not hair:refine.finish(out,rgb,opt,edited,regions)
  if gpl is not None and not silver and opt.get('body_g','learned')=='learned':
   G=out[:,:,1].copy();st=opt.get('shadow',1)
   fixed=bodygb.shadow_fix(G.astype(np.int16),gpl,~edited&(labels!=1))  # skin keeps its own flat G
   changed=fixed!=G
   out[:,:,1]=np.clip(np.where(changed,100+st*(fixed-100),G),0,255).astype(np.uint8)
  if not hair and not silver:clean.clean_map(out,labels,opt.get('speck',SPECK),mask=labels!=1)  # 0.8 speck cleanup
  base_cache.clear();base_cache[cache_key]=(out.copy(),labels.copy())
 if not hair and not silver and opt.get('skin','flat')!='off':
  S=labels==1
  if inherit:
   # Existing LightMap: group 1 can hold cloth (0.4 exports) or other official materials.
   # Only detected skin inside group 1, plus pixels the user explicitly marked as skin.
   S=S&((skin_det if skin_det is not None else np.zeros_like(S))|edited)
  if S.any():
   ek=(hashlib.sha256(np.packbits(S).tobytes()).digest(),opt.get('skin','flat'))
   if skin_memo.get('enc_key')!=ek:skin_memo['enc_key']=ek;skin_memo['enc']=bodyskin.encode(src,S,'flat' if opt.get('skin')=='flat' else 'gradient')
   region,R,G,B,A=skin_memo['enc']
   # Enclosed tattoos join the skin, but never metal / gems or areas the user set to another material.
   region=region&(S|(~np.isin(labels,[2,3,6])&~edited))
   if inherit:region=region&(S|((labels==1)&~edited))  # tattoo fill stays inside group 1
   for n,val in enumerate([R,G,B,A]):
    if n==3 and inherit:region_a=region&edited
    else:region_a=region
    out[:,:,n][region_a]=val[region_a].astype(np.uint8)
   labels[region]=1
 for op,s,m in ([] if hair else post):
  sub=out[s]
  if not op.get('action'):sub[:,:,'RGB'.index(op['channel'])][m]=op['value'];continue
  keep=sub[:,:,0]>=128  # ink lines keep their values
  for c in (1,2):
   if 'GB'[c-1] not in op.get('ch','GB'):continue
   if op['action']=='unify':sub[:,:,c]=clean.unify(sub[:,:,c],m,labels[s],keep,src[s])
   else:sub[:,:,c]=np.where(m,clean.speck(sub[:,:,c],keep&m,clean.radius(w,h),.35,clean.BANDS[c]),sub[:,:,c])
 return Image.fromarray(out),labels
def overlay(rgb,lm,k,hair):
 """Readable preview on top of the original: what the LightMap will do, not its raw colours.
 Hair: shadow = darkened blue tint, highlight = pink. Body: material colour wash + shadow darkening."""
 base=rgb.astype(np.float32)
 g=lm[:,:,1].astype(np.float32);b=lm[:,:,2].astype(np.float32)
 shade=np.clip((100-g)/100,0,1)[...,None]
 out=base*(1-0.55*shade)+np.array([40,60,140],np.float32)*0.35*shade
 if not hair:out=out*0.6+palette[k].astype(np.float32)*0.4
 hi=np.clip(b/180,0,1)[...,None]*(0.7 if hair else 0.25)
 out=out*(1-hi)+np.array([255,70,200],np.float32)*hi
 return Image.fromarray(np.clip(out,0,255).astype(np.uint8))
def run(files,opt):
 # 0.7.1: the same Color comes with every edit request; decode it once
 fk=hashlib.sha1(files[0]).digest()
 if decoded.get('k')!=fk:
  im0=Image.open(io.BytesIO(files[0]));im0.load();decoded.clear();decoded['k']=fk;decoded['im']=im0
 im=decoded['im'];old=Image.open(io.BytesIO(files[1])) if files[1] else None
 lm,k=generate(im,opt,old);hair=opt.get('hair',False)
 sample=np.asarray(im.convert('RGB'))[::5,::5];groups=k[::5,::5]
 tones=[]
 for i in range(8):
  if hair:
   a=np.asarray(im.convert('RGBA'))[::5,::5,3]
   pixels=sample[a>128] if (a>128).any() else sample.reshape(-1,3)
   l=pixels.mean(1);pixels=pixels[(l>=np.percentile(l,40))&(l<=np.percentile(l,90))]
  else:pixels=sample[groups==i]
  tones.append(np.median(pixels,axis=0) if len(pixels) else np.zeros(3))
 ramps=[ramp(hair,c,opt.get('tint',1),tones,opt['silver']) for c in (False,True)]
 opt['preserved']=bool(old and opt.get('keep',True) and 'A' in old.getbands())
 if not hair:opt['specular']=apply_specular()
 data={'LightMap.png':png(lm),'Warm.png':png(ramps[0]),'Cool.png':png(ramps[1]),'settings.json':json.dumps(dict(opt,hair=bool(opt.get('hair',False))),ensure_ascii=False,indent=2).encode(),'Apply.py':(root/'Apply.py').read_bytes()}
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w') as z:
  for name,b in data.items():z.writestr(name,b)
 views={'zip':buf.getvalue(),'map':data['LightMap.png'],'warm':data['Warm.png'],'cool':data['Cool.png'],'settings':data['settings.json'],'apply':data['Apply.py']}
 # 0.7.1: the preview PNGs are encoded side by side (zlib runs outside the GIL); same bytes.
 rgb3=np.asarray(im.convert('RGBA'))[:,:,:3]
 todo=[('Overlay',lambda:overlay(rgb3,np.asarray(lm),k,hair)),('RGB',lambda:lm.convert('RGB')),('ID',lambda:Image.fromarray(palette[k]))]
 todo+=[(n,(lambda c=c:c)) for n,c in zip('RGBA',lm.split())]
 ck=hashlib.sha256(rgb3.tobytes()).digest()
 if color_png.get('k')!=ck:color_png.clear();color_png['k']=ck;color_png['v']=png(Image.fromarray(rgb3))
 views['Color']=color_png['v']
 for name,b in zip([n for n,_ in todo],_pool().map(lambda f:png(f[1]()),todo)):views[name]=b
 return views,dict(op_px=opt.get('op_px',[]),decor=opt.get('decor_count',0),silver=opt['silver'],names=silverNames if opt['silver'] else None,size=im.size,counts=np.bincount(k.flatten(),minlength=8).tolist(),hair_values=opt.get('hair_values'),engine=opt.get('engine_used'))
def preview(img,opt):
 """0.8: selection preview. Only the selection masks are computed (no LightMap); the result is a
 small transparent PNG drawn over the picture. 0.8.2: several pending materials, each a list of
 add / subtract clicks, drawn in their own colours (later ones on top, as they will be applied)."""
 fk=hashlib.sha1(img).digest()
 if decoded.get('k')!=fk:
  im0=Image.open(io.BytesIO(img));im0.load();decoded.clear();decoded['k']=fk;decoded['im']=im0
 if 'rgb' not in decoded:decoded['rgb']=np.asarray(decoded['im'].convert('RGB'))
 rgb=decoded['rgb'];h,w=rgb.shape[:2]
 groups=opt.get('groups') or [{'parts':opt.get('ops',[]),'color':opt.get('color','7fe0c4')}]
 f=max(1,int(np.ceil(max(w,h)/2048)))  # 0.8.4: sharper preview for zooming in
 out=None;px=[];union=np.zeros((h,w),bool)
 for g in groups:
  parts=[dict(p,sign=p.get('sign',1)) for p in g.get('parts',[])]
  if not parts:px.append(0);continue
  s_,m=op_mask_cached(rgb,{'tool':'combo','parts':parts},w,h,('pv',fk));px.append(int(m.sum()));union|=m
  im=Image.fromarray(m.astype(np.uint8)*255);small=im.reduce(f) if f>1 else im
  a=np.asarray(small)>0
  if out is None:out=np.zeros(a.shape+(4,),np.uint8)
  edge=a&~(np.asarray(small.filter(ImageFilter.MinFilter(3)))>0)
  c=[int(g.get('color','7fe0c4')[i:i+2],16) for i in (0,2,4)]
  out[a,:3]=c;out[a,3]=150;out[edge]=(255,255,255,255)
 if out is None:out=np.zeros(((h+f-1)//f,(w+f-1)//f,4),np.uint8)
 b=io.BytesIO();Image.fromarray(out).save(b,'PNG',compress_level=1)
 return b.getvalue(),dict(px=px,total=int(union.sum()),size=[w,h])
results=collections.OrderedDict()
def run_cached(files,opt):
 """0.9: batch mode switches between pictures; the last few finished results are kept, so going
 back to a picture (same options and edits) shows it at once instead of generating it again."""
 k=hashlib.sha1(files[0]).hexdigest()+hashlib.sha1(files[1]).hexdigest()+json.dumps(opt,sort_keys=True,default=str)
 if k in results:results.move_to_end(k);return results[k]
 r=run(files,opt);results[k]=r
 while len(results)>4:results.popitem(last=False)
 return r
token=secrets.token_hex(20);cache={}
class Handler(BaseHTTPRequestHandler):
 def send(self,b,m='image/png',status=200):
  self.send_response(status);self.send_header('Content-Type',m);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def valid(self):return self.headers.get('Host')=='127.0.0.1:'+str(self.server.server_port) and self.path.startswith('/'+token+'/')
 def do_GET(self):
  if not self.valid():return self.send_error(404)
  key=self.path.split('?')[0].split('/')[-1]
  if not key:return self.send((root/'index.html').read_bytes(),'text/html; charset=utf-8')
  if key not in cache:return self.send_error(404)
  self.send(cache[key],{'zip':'application/zip','settings':'application/json','apply':'text/x-python'}.get(key,'image/png'))
 def do_POST(self):
  if not self.valid() or self.headers.get('X-Studio')!='1':return self.send_error(403)
  try:
   n=int(self.headers['Content-Length']);a=int(self.headers['X-Options']);b=int(self.headers['X-Image'])
   if n>250000000:raise ValueError('文件过大')
   opt=json.loads(self.rfile.read(a))
   if self.headers.get('X-Preview')=='1':
    img=self.rfile.read(b);self.rfile.read(n-a-b);png_b,info=preview(img,opt)
    self.send_response(200);self.send_header('Content-Type','image/png');self.send_header('Cache-Control','no-store')
    self.send_header('X-Info',json.dumps(info));self.send_header('Content-Length',str(len(png_b)));self.end_headers();self.wfile.write(png_b);return
   views,info=run_cached([self.rfile.read(b),self.rfile.read(n-a-b)],opt)
   cache.clear();cache.update(views);self.send(json.dumps(info).encode(),'application/json')
  except Exception as e:self.send(str(e).encode(),'text/plain',400)
if __name__=='__main__':
 server=HTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/{token}/'
 print(url,flush=True);webbrowser.open(url);server.serve_forever()


