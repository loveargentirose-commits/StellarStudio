# Run from Blender Text Editor after opening this file from the extracted folder.
import bpy,json
from pathlib import Path
p=Path(bpy.path.abspath(__file__)).resolve().parent
space=getattr(bpy.context,'space_data',None)
text=getattr(space,'text',None)
if text and text.filepath:p=Path(bpy.path.abspath(text.filepath)).resolve().parent
opt=json.loads((p/'settings.json').read_text(encoding='utf8'))
hair=bool(opt.get('hair',False));kind='Hair' if hair else 'Body'
obj=bpy.context.active_object
if not obj or not obj.active_material:raise RuntimeError('请先选择目标物体和对应材质槽')
src=obj.active_material
def matches(n,label):
 return n.type=='GROUP' and n.node_tree and n.node_tree.name.split('.')[0]==label
group='StellarToon - '+('Hair' if hair else 'Base')
if not src.node_tree or not any(matches(n,group) for n in src.node_tree.nodes):raise RuntimeError('当前材质与导出的 Hair / Body 类型不匹配')
images={}
for key in ['LightMap','Warm','Cool']:
 im=bpy.data.images.load(str(p/(key+'.png')),check_existing=False)
 im.colorspace_settings.name='Non-Color' if key=='LightMap' else 'sRGB'
 im.alpha_mode='CHANNEL_PACKED';im.pack();images[key]=im
mat=src.copy();mat.name=src.name+' · Studio'
seen={};found=set()
def install(tree):
 for n in tree.nodes:
  if n.type=='TEX_IMAGE':
   key=next((k for k in images if n.name in ([kind+'_Lightmap_UV0',kind+'_Lightmap_UV1'] if k=='LightMap' else [kind+'_'+k+'_Ramp'])),None)
   if key:n.image=images[key];found.add(key)
  if any(matches(n,x) for x in [group,kind+' Warm Shadow Ramp',kind+' Cool Shadow Ramp']):
   old=n.node_tree
   if old not in seen:
    seen[old]=old.copy();install(seen[old])
   n.node_tree=seen[old]
install(mat.node_tree)
if found!=set(images):raise RuntimeError('缺少标准节点 '+str(set(images)-found)+'，未替换材质槽')
for slot in obj.material_slots:
 # 0.7.1: keep the slot's own link. Forcing an object-level link turned bodies grey in Goo Engine,
 # because Festivity's outline geometry nodes assign materials through the mesh data.
 if slot.material==src:slot.material=mat
print('Stellar Studio',mat.name)
# Keep user edits isolated in the copied node tree.
if not hair and not opt.get('preserved',False) and not opt.get('silver',False):
 node=next(n for n in mat.node_tree.nodes if matches(n,group))
 table=opt.get('specular') or [[None,10,.02,1],[None,10,.02,1],[None,15,.06,1.2],[None,12,.06,1.2],[None,10,.04,.8],[None,10,.05,.7],[None,8,.08,1.3],[None,10,.03,.7]]
 for i,(color,power,width,intensity) in enumerate(table,1):
  for label,value in [('Shininess',power),('Roughness',width),('Intensity',intensity)]:
   b=node.inputs.get('Specular '+label+' '+str(i))
   if b and not b.is_linked:b.default_value=value
  # 0.6: many characters keep Specular Color black for some groups, which hid our highlights.
  b=node.inputs.get('Specular Color '+str(i))
  if color is not None and b and not b.is_linked:b.default_value=list(color)+[1.0]
# Retarget only the active object's matching geometry-node material inputs.
oldmaps={n.image for n in src.node_tree.nodes if n.type=='TEX_IMAGE' and n.name.startswith(kind+'_Lightmap_') and n.image}
copies={}
for mod in obj.modifiers:
 if mod.type!='NODES':continue
 keys=[k for k in mod.keys() if isinstance(mod[k],bpy.types.Material)]
 if not any(mod[k]==src for k in keys):continue
 for key in keys:
  old=mod[key]
  if old==src:mod[key]=mat;continue
  if not old.node_tree or not any(matches(n,'StellarToon - Outlines') for n in old.node_tree.nodes):continue
  if not any(n.type=='TEX_IMAGE' and n.image in oldmaps for n in old.node_tree.nodes):continue
  if old not in copies:
   copy=old.copy()
   for n in copy.node_tree.nodes:
    if n.type=='TEX_IMAGE' and n.image in oldmaps:n.image=images['LightMap']
   copies[old]=copy
  mod[key]=copies[old]
obj.update_tag()
