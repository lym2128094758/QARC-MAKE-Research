"""Editable Office Math and native tables from both Markdown files; no flattening equations."""
import re,sys,subprocess as sp,zipfile
from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
H=Path(__file__).resolve().parent; P=H.parents[1]/'paper/internal-v2';B=H/'_build';B.mkdir(exist_ok=True)
s=(P/'README.md').read_text('utf8').split('[数学证明附录]')[0].strip()+'\n\n'+(P/'appendix.md').read_text('utf8')
s=re.sub(r'!\[.*?\]\(figures/(\w+)\.svg\)',r'![](figures/\1.png){width=6.22in}',s)
s=re.sub(r'\\tag\{(\d+)\}',r'\\qquad (\1)',s)
s=s.replace(r'\mathbf1',r'\mathbf{1}').replace(r'\lvert',r'|').replace(r'\rvert',r'|')
tmp=B/'edit.docx'
sp.run(['pandoc','-f','markdown+tex_math_dollars-smart','-t','docx','-o',str(tmp)],input=s.encode(),cwd=P,check=True)
d=Document(tmp);section=d.sections[0];section.page_width=Cm(21);section.page_height=Cm(29.7)
section.left_margin=section.right_margin=Cm(2.35);section.top_margin=Cm(2.15);section.bottom_margin=Cm(2.1)
def font(st,name,size):
    st.font.name='Times New Roman';st.font.size=Pt(size)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),name)
for st in d.styles:
    if st.type==1:
        head=st.name.startswith('Heading')
        font(st,'Microsoft YaHei' if head else 'SimSun',{'Heading 1':18,'Heading 2':15,'Heading 3':12}.get(st.name,10.5))
        fmt=st.paragraph_format;fmt.line_spacing=1.17;fmt.space_after=Pt(4);fmt.widow_control=True
        if head:
            fmt.keep_with_next=True;st.font.color.rgb=RGBColor.from_string('163550')
            fmt.space_before=Pt(9);fmt.space_after=Pt(6)
h=section.header.paragraphs[0];h.text='QARC     层级预测的联合审计                                        内部研究稿  02'
f=section.footer.paragraphs[0];f.alignment=Align.CENTER
e=OxmlElement('w:fldSimple');e.set(qn('w:instr'),'PAGE');f._p.append(e)
for p in d.paragraphs:
    fmt=p.paragraph_format
    if p.text.strip() in ['参考文献','数学证明与验证附录']:fmt.page_break_before=True
    if p._p.xpath('.//w:drawing'):
        fmt.keep_with_next=True;p.alignment=Align.CENTER
    if p.text.startswith(('表 ','图 ')):
        fmt.keep_together=True;fmt.keep_with_next=p.text.startswith('表 ')
    if p._p.xpath('.//m:oMathPara'):fmt.keep_together=True
    if re.match(r'^\[\d+\]',p.text):fmt.keep_together=True
for i,t in enumerate(d.tables):
    t.autofit=False
    widths=[[3.6,3.4,2.4,3,3.7],[5.3,3.1,2.1,5.6],[5.4,3.1,2.6,2.5,2.5],[2.3,3.1,3.3,3.6,3.8],[3.6,3.2,2,2.6,2.7,2],[1.6,3.1,3.1,2.1,6.2],[4.4,4.2,1.8,2.8,2.9]][i]
    for col,w in zip(t.columns,widths,strict=True):col.width=Cm(w)
    for j,row in enumerate(t.rows):
        prop=row._tr.get_or_add_trPr();prop.append(OxmlElement('w:cantSplit'))
        if j==0:prop.append(OxmlElement('w:tblHeader'))
        for col,(c,w) in enumerate(zip(row.cells,widths,strict=True)):
            c.width=Cm(w)
            if j==0 or j%2==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DDEBF0' if j==0 else 'F1F5F6');c._tc.get_or_add_tcPr().append(sh)
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next=j<len(t.rows)-1
                p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2);p.paragraph_format.line_spacing=1.08
                for r in p.runs:r.font.size=Pt(8.4 if i in (0,6) else 9);r.bold=j==0
d.core_properties.author='';d.core_properties.last_modified_by='';d.core_properties.title='层级多标签预测的联合审计、冲突证书与共享层级简化'
dest=P/'QARC-018-zh.docx';d.save(dest)
eq=len(d.element.xpath('.//m:oMath'));print('tables',len(d.tables),'editable math',eq,'figures',len(d.inline_shapes))
assert len(d.inline_shapes)==9 and len(d.tables)==7 and eq>100
