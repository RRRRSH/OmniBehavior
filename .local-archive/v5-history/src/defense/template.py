"""Preserve the original BUPT template and embed the editable artifacts and their workbooks."""
from lxml import etree as E
from pathlib import Path
from copy import deepcopy
from decimal import Decimal
import json,zipfile,io,re,posixpath
from openpyxl import Workbook
from openpyxl.styles import Font
d=Path('.cache/v4')
import sys
src=zipfile.ZipFile(sys.argv[1])
w=zipfile.ZipFile(d/'content.pptx')
rows=json.loads((d/'meta.json').read_text('utf8'))
chap=[r['title'] for r in rows if r['role']=='divider']
out={}
P='{http://schemas.openxmlformats.org/presentationml/2006/main}'
A='{http://schemas.openxmlformats.org/drawingml/2006/main}'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
C='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
def xml(e):return E.tostring(e,encoding='UTF-8',xml_declaration=True,standalone=True)
def read(p,f=src):return E.fromstring(f.read(p))
def rm(e):e.getparent().remove(e)
def clean(e):
 for x in e.findall('.//'+P+'custDataLst')+e.findall('.//'+A+'hlinkClick'):rm(x)
def rel(e,i,t,f):E.SubElement(e,e.tag[:-1],Id=i,Type=R+'/'+t,Target=f)
def xf(s):return s.find('.//'+A+'xfrm')
def move(o,x=None,y=None,b=None,h=None):
 for k,v in zip(['x','y','cx','cy'],[x,y,b,h]):
  if v!=None:xf(o).find(A+('ext' if k.startswith('c') else 'off')).set(k,str(round(v*9525)))
def settext(e,t,size=None):
 body=e.find(P+'txBody')
 pa=body.find(A+'p');run=pa.find(A+'r')
 if run is None:run=body.find('.//'+A+'r')
 r=deepcopy(run);p=deepcopy(pa)
 for x in list(body.findall(A+'p')):rm(x)
 for x in list(p):
  if x.tag!=A+'pPr':rm(x)
 for l in t.split('\n'):
  par=deepcopy(p);rr=deepcopy(r);rr.find(A+'t').text=l
  if size:rr.find(A+'rPr').set('sz',str(round(size*100)))
  par.append(rr);body.append(par)
def getid(e):return int(e.find('.//'+P+'cNvPr').get('id'))
def content(i,rr,tr):
 tree=read(f'ppt/slides/slide{i}.xml',w).find('.//'+P+'spTree')
 for no,obj in enumerate(tree[2:],1000):
  obj.find('.//'+P+'cNvPr').set('id',str(no))
  tr.append(obj)
 for re1 in read(f'ppt/slides/_rels/slide{i}.xml.rels',w):
  if not re1.get('Type').endswith('chart'):continue
  rr.append(re1);path=re1.get('Target')[1:]; cx=read(path,w)
  fileid=Path(path).stem;wb=Workbook();ws=wb.active;ws.title='Data';ws.cell(1,1,'类别')
  for j,ser in enumerate(cx.findall('.//'+C+'ser'),2):
   col=chr(64+j)
   tx=ser.find(C+'tx');vv=tx[0];ws.cell(1,j,vv.text);rm(vv)
   st=E.SubElement(tx,C+'strRef');E.SubElement(st,C+'f').text='Data!$'+col+'$1'
   sc=E.SubElement(st,C+'strCache');E.SubElement(sc,C+'ptCount',val='1');E.SubElement(sc,C+'pt',idx='0').append(vv)
   for k,kind,ci,co in [('cat','str',1,'A'),('val','num',j,col)]:
    item=ser.find(C+k);lit=item[0];pts=lit.findall(C+'pt')
    for q,pt in enumerate(pts,2):
     v=pt.find(C+'v').text;cell=ws.cell(q,ci,v if ci==1 else Decimal(v))
     if ci!=1:cell.number_format=lit.findtext(C+'formatCode','General')
    ref=E.SubElement(item,C+kind+'Ref');E.SubElement(ref,C+'f').text=f'Data!${co}$2:${co}$'+str(len(pts)+1)
    lit.tag=C+kind+'Cache';ref.append(lit)
  for key in 'BCD':ws.column_dimensions[key].width=30
  for row in ws:
   for cell in row:cell.font=Font(name='微软雅黑',size=12)
  ws.cell(ws.max_row+2,1,'来源  '+rows[i-1]['source']).font=Font(name='微软雅黑',size=12);ws.column_dimensions['A'].width=46
  buf=io.BytesIO();wb.save(buf);buf.seek(0)
  backup=io.BytesIO()
  with zipfile.ZipFile(buf) as srcbook,zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED) as book:
   for path1 in srcbook.namelist():
    content=srcbook.read(path1)
    if path1.endswith('sheet1.xml'):
     sheet=E.fromstring(content)
     for point in sheet.findall('.//{*}c[@t="n"]/{*}v'):point.text=str(round(float(point.text),6))
     content=xml(sheet)
    book.writestr(path1,content)
  out[f'ppt/embeddings/data_{fileid}.xlsx']=backup.getvalue()
  a=E.Element(rr.tag,nsmap=rr.nsmap);rel(a,'rIdData','package',f'../../embeddings/data_{fileid}.xlsx')
  out[posixpath.dirname(path)+'/_rels/'+posixpath.basename(path)+'.rels']=xml(a)
  ex=E.SubElement(cx,C+'externalData',{'{'+R+'}id':'rIdData'});E.SubElement(ex,C+'autoUpdate',val='0')
  if len(cx.findall('.//'+C+'ser'))==1:
   for x in cx.findall('.//'+C+'legend'):rm(x)
  out[path]=xml(cx)
pres=read('ppt/presentation.xml');pr=read('ppt/_rels/presentation.xml.rels')
for x in list(pr):
 if x.get('Type').split('/')[-1] not in ['theme','slideMaster','notesMaster','tableStyles']:rm(x)
for x in list(pres):
 if E.QName(x).localname in ('embeddedFontLst','extLst','custDataLst'):rm(x)
lst=pres.find(P+'sldIdLst');lst.clear()
for x in src.namelist():
 if x.startswith(('ppt/slideMasters/','ppt/slideLayouts/','ppt/theme/','ppt/notesMasters/','ppt/tableStyles')) and not x.endswith('/'):out[x]=src.read(x)
base=read('_rels/.rels')
for x in list(base)[1:]:rm(x)
out['_rels/.rels']=xml(base)
page=0
for i,row in enumerate(rows,1):
 ch,n,title=row['chapter'],row['role'],row['title']
 sn=i if i<=2 else 3 if n=='divider' else 7
 s=read(f'ppt/slides/slide{sn}.xml');rr=read(f'ppt/slides/_rels/slide{sn}.xml.rels')
 tr=s.find('.//'+P+'spTree');objs={getid(o):o for o in tr[2:]}
 def put(k,t,sz=None):settext(objs[k],t,sz)
 def keep(ids):
  for k,o in objs.items():
   if k not in ids:rm(o)
 if sn==1:
  put(22,title)
  put(24,'以快手 OmniBehavior 长周期多场景行为数据为例')
  title_style=objs[24].find('.//'+A+'rPr')
  if title_style.find(A+'ea') is None:E.SubElement(title_style,A+'ea',typeface='微软雅黑')
  for num,role in [(22,'Title'),(24,'Subtitle')]:objs[num].find('.//'+P+'cNvPr').set('name',role)
  put(25,'大数据实训期末汇报');move(objs[25],b=390)
  put(26,'OmniBehavior');move(objs[26],x=560,b=480)
 elif sn==2:
  keep([2,6,13,45,46,5,27,70,24])
  for j,k in enumerate([45,46,5,27]):
   move(objs[k],y=136+j*184)
   settext([x for x in objs[k].iter(P+'sp') if x.find('.//'+A+'t') is not None][-1],chap[j],36)
 elif sn==3:
  for k,v in [(19,f'{ch:02}'),(20,title)]:
   o=next(e for e in objs[17].iter(P+'sp') if getid(e)==k);settext(o,v,43 if k==20 else 150)
 else:
  keep([2,3,23,29,30,33]);put(29,f'{ch}. '+chap[ch-1]);put(30,title,41);put(33,f'{i:02}')
  objs[30].find('.//'+P+'cNvPr').set('name','Title')
  pg=objs[33].find('.//'+A+'r');pg.tag=A+'fld';pg.set('type','slidenum');pg.set('id','{00000000-0000-4000-8000-%012d}'%i)
  content(i,rr,tr)
 for x in s.iter(A+'latin'):
  if x.get('typeface','').startswith('Arial'):x.set('typeface','微软雅黑')
 clean(s)
 for a in list(rr):
  typ=a.get('Type').split('/')[-1]
  if '/media/' in a.get('Target') and a.get('Id') in [v for e in s.iter() for v in e.attrib.values()]:
   f='ppt/'+a.get('Target')[3:];out[f]=src.read(f)
  elif typ not in ('slideLayout','chart'):rm(a)
 rel(rr,'rNote','notesSlide',f'../notesSlides/notesSlide{i}.xml')
 out[f'ppt/slides/slide{i}.xml']=xml(s);out[f'ppt/slides/_rels/slide{i}.xml.rels']=xml(rr)
 for f in [f'ppt/notesSlides/notesSlide{i}.xml',f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels']:out[f]=w.read(f)
 rel(pr,'slide'+str(i),'slide',f'slides/slide{i}.xml')
 E.SubElement(lst,P+'sldId',{'id':str(255+i),'{'+R+'}id':'slide'+str(i)})
out['ppt/presentation.xml']=xml(pres);out['ppt/_rels/presentation.xml.rels']=xml(pr)
ct=read('[Content_Types].xml')
for a in list(ct):
 if 'PartName' in a.attrib and a.get('PartName')[1:] not in out:rm(a)
for a in read('[Content_Types].xml',w):
 if 'PartName' in a.attrib and a.get('PartName')[1:] in out and not any(x.get('PartName')==a.get('PartName') for x in ct):ct.append(a)
if not any(x.get('Extension')=='xlsx' for x in ct):E.SubElement(ct,ct[0].tag.split('}')[0]+'}Default',Extension='xlsx',ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
for name in out:
 if name.startswith('ppt/slides/charts/chart') and not any(x.get('PartName')=='/'+name for x in ct): raise ValueError(name)
out['[Content_Types].xml']=xml(ct)
with zipfile.ZipFile(d/'new.pptx','w',zipfile.ZIP_DEFLATED) as f:
 for x,v in out.items():f.writestr(x,v)

