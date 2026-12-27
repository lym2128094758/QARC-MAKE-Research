"""Additional ontology check only. Counts unique direct internal asserted rdfs:subClassOf parents."""
from fetch import *
import xml.etree.ElementTree as et,collections
def run():
    url='https://downloads.dbpedia.org/2015-10/dbpedia_2015-10.owl'
    p=A/'dbpedia.owl'
    if not p.exists():
        with urllib.request.urlopen(url,timeout=45) as r:p.write_bytes(r.read())
    root=et.parse(p).getroot()
    rdf='{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
    classes=collections.defaultdict(set)
    for e in root:
        if e.tag=='{http://www.w3.org/2002/07/owl#}Class' and e.get(rdf+'about'):
            classes[e.get(rdf+'about')].update(c.get(rdf+'resource') for c in e if c.tag=='{http://www.w3.org/2000/01/rdf-schema#}subClassOf')
    inc={k:sorted(v&classes.keys()) for k,v in classes.items()}
    info=dict(source=url,sha=sha(p),classes=len(inc),edges=sum(map(len,inc.values())),indegree=dict(collections.Counter(map(len,inc.values()))),multi={k:v for k,v in inc.items() if len(v)>1})
    print(info);save(H/'dbpedia.json',info)
if __name__=='__main__':run()
