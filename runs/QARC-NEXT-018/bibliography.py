"""BibTeX records for the exact cited versions, parsed from the paper with no speculative DOIs."""
import re
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'paper/internal-v2'
s=(P/'README.md').read_text('utf8').split('## 参考文献')[1]
venue=['Machine Learning','IEEE Transactions on Knowledge and Data Engineering','NeurIPS','Artificial Intelligence','COLT','arXiv','arXiv','Electronic Journal of Statistics','arXiv','ICML','arXiv','Artificial Intelligence','arXiv','ICML','Journal of the American Statistical Association','ICCV','CVPR','IEEE/ACM Transactions on Audio, Speech, and Language Processing','Interspeech','Global WordNet Conference']
out=[]
for j,line in enumerate(re.findall(r'(?m)^\[\d+\].+$',s),1):
    author,title,url,tail=re.match(r'^\[\d+\] (.+?)\. \[(.+?)\]\((https?://.+?)\)\. (.*)$',line).groups()
    parts=author.replace('et al.','others').replace('et al','others').split(', ')
    a=' and '.join(['others' if x=='others' else '{'+x+'}' for x in parts])
    y=re.search(r'\b(?:19|20)\d{2}\b',tail)[0]
    kind='misc' if venue[j-1]=='arXiv' else 'article' if j in [1,2,4,8,12,15,18] else 'inproceedings'
    fields={'author':a,'title':'{'+title+'}','year':y,'url':url,{'article':'journal','inproceedings':'booktitle','misc':'howpublished'}[kind]:venue[j-1]}
    if 'doi.org' in url:fields['doi']=url.split('doi.org/')[1]
    if 'DOI ' in tail:fields['doi']=tail.split('DOI ')[1].rstrip('.')
    if '/abs/' in url:fields.update(archivePrefix='arXiv',eprint=url.split('/abs/')[-1])
    if j==13:fields['note']='Official V4 documentation: https://storage.googleapis.com/openimages/web/download\\_v4.html'
    pages=re.search(r'(\d+)–(\d+)',tail)
    if pages:fields['pages']='--'.join(pages.groups())
    out.append('@'+kind+'{QARC%02d,\n'%j+',\n'.join('  '+k+' = {'+v+'}' for k,v in fields.items())+'\n}')
assert len(out)==20
(P/'references.bib').write_bytes(('\n\n'.join(out)+'\n').encode())
