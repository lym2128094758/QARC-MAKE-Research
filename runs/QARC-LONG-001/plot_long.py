"""Editable matplotlib source for the four audit figures."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from io_long import atomic,digest,read

NAMES=('calibration','siglip-transitions','audio-edges','m5-estimability')
COLORS={'vit':'#166c72','siglip':'#ba5a24','oidv2':'#284e8c'}


def render(r,path):
    path.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'svg.hashsalt':'qarc-long-001','svg.fonttype':'none','font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    cells=[x for x in r['cells'] if x['status']=='PASS' and (x['dataset'],x['track'],x['tau'])==('OI','fixed',.20)]
    for i,x in enumerate(cells):
        c=COLORS[x['model']]
        for ax,rate in zip(axes,('D_N','K_D'),strict=True):
            v=x[rate]
            if v is not None:
                lo,hi=x[rate+'_CI']
                ax.errorbar(100*v,i,xerr=[[100*max(0,v-lo)],[100*max(0,hi-v)]],fmt='o',color=c,capsize=2)
    labels=[f"{x['model']} {x['recipe']}   {x['K']}/{x['D']}" for x in cells]
    for ax,label in zip(axes,('Eligible / all images (%)','Events / eligible images (%)'),strict=True):
        ax.set_yticks(range(len(cells)),labels if ax==axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('Open Images fixed query, tau .20, Wilson 95% intervals')
    save(fig,path,NAMES[0])
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,t in zip(axes,(.15,.2,.30),strict=True):
        rec=next((x for x in r['paired'] if x['label']=='SigLIP_transition' and x['left_key'][-1]==t),None)
        if rec:
            data=np.asarray(rec['states_3x3'])
            ax.imshow(np.log1p(data),cmap='Blues')
            for i,j in np.ndindex(data.shape):
                ax.text(j,i,str(data[i,j]),ha='center',va='center',color='white' if data[i,j]>500 else '#13191d')
            ax.set_xticks(range(3),['Out','No event','Event'])
            ax.set_yticks(range(3),['Out','No event','Event'])
            ax.set_xlabel('Native sigmoid')
            ax.set_ylabel('Five-fold')
        ax.set_title(f'tau={t:.2f} · N=3000' if rec else f'tau={t:.2f} · pending')
    fig.suptitle('SigLIP eligibility and event transitions, matched images')
    save(fig,path,NAMES[1])
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    if r['audio']:
        ab=[x for x in r['audio']['variants'] if x['variant']]
        for i,t in enumerate((.15,.20,.30)):
            x=[v for v in ab if v['tau']==t]
            y=np.arange(len(x))+(i-1)*.18
            n=[v['gain_common']-v['loss_common'] for v in x]
            ax.scatter(y,n,label=f'tau={t:.2f}',s=20)
        ax.set_xticks([0,4,9,14,19,24,27],['1','5','10','15','20','25','28'])
        ax.legend()
    ax.set_ylabel('Gained minus lost events on common eligible groups')
    ax.set_xlabel('Edge variant index (see audio-conditions.csv; 219 groups repeated)')
    ax.axhline(0,color='#666',lw=.7)
    ax.grid(alpha=.2)
    fig.suptitle('FSD50K exact edge sensitivity, descriptive counts')
    save(fig,path,NAMES[2])
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    if r['m5']:
        groups=r['m5']['groups']
        labels=[f"{x['dataset']} {x['model']} δ={x['delta']}" for x in groups]
        y=np.arange(len(labels))
        ax.barh(y-.17,[x['masks']['det']['cells'] for x in groups],.32,label='Deterministic intersection')
        ax.barh(y+.17,[x['masks']['full']['cells'] for x in groups],.32,label='All 50 random + deterministic')
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.legend()
    ax.set_xlabel('Potential label cells (structural mask; no confidence interval)')
    fig.suptitle('M5 retention support and estimability')
    save(fig,path,NAMES[3])


def save(fig,path,name):
    vector=path/f'{name}.svg'
    fig.savefig(vector,metadata={'Date':None})
    atomic(vector,b'\n'.join(line.rstrip() for line in vector.read_bytes().splitlines())+b'\n')
    fig.savefig(path/f'{name}.png',dpi=160,metadata={'Software':'QARC LONG-001'})
    plt.close(fig)


def checks(first,second):
    info=[]
    for name in NAMES:
        for ext in ('svg','png'):
            file=first/f'{name}.{ext}'
            if digest(file)!=digest(second/file.name):
                raise ValueError(f'fresh figure differs: {file.name}')
            if ext=='png':
                with Image.open(file) as img:
                    assert img.width>600 and img.height>300
                    box=Image.eval(img.convert('L'),lambda z:255-z).getbbox()
                    if not box or min(box[0],box[1],img.width-box[2],img.height-box[3])<1:
                        raise ValueError(f'plot bounds touch image edge: {file.name}')
            else:
                root=ET.parse(file).getroot()
                if 'viewBox' not in root.attrib:
                    raise ValueError('SVG canvas missing')
            info.append(dict(file=file.name,sha256=digest(file)))
    return dict(method='programmatic only, SVG canvas and PNG ink bounds, isolated redraw',verified=info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('json',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    render(read(a.json),a.out)
