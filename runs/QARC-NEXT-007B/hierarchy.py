"""Use the publisher's MATLAB edges; independently trace the publisher's raster hierarchy."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from acquire import hash_file, output_json

PUBLISHER = "5ca37b5a352cf8a4cd1fa39eaf5e2e36c00595db"
TREE_REV = "5fe3850d547ae4b21d73307dd156dfc5c5c61c5c"
TREE_URI = f"https://github.com/nightrome/cocostuff10k/blob/{TREE_REV}/dataset/code/CocoStuffClasses.m"
PNG_URI = f"https://github.com/nightrome/cocostuff10k/blob/{TREE_REV}/dataset/cocostuff-labelhierarchy.png"
UNANNOTATED = {12,26,29,30,45,66,68,69,71,83,91}
# Keep semantically defensible published groups; same word/sense food and
# furniture share a node while each edge retains its own publisher origin.
GROUPS = {
    "vehicle-things": ("vehicle","vehicle"),
    "animal-things": ("animal","animal"),
    "accessory-things": ("accessory","personal accessory"),
    "sports-things": ("sports","sports equipment"),
    "kitchen-things": ("kitchen","kitchenware"),
    "food-things": ("food","food"),
    "food-stuff": ("food","food"),
    "furniture-things": ("furniture","furniture"),
    "furniture-stuff": ("furniture","furniture"),
    "electronic-things": ("electronic","electronic device"),
    "appliance-things": ("appliance","household appliance"),
    "rawmaterial-stuff": ("rawmaterial","raw material"),
    "wall-stuff": ("wall","wall"),
    "ceiling-stuff": ("ceiling","ceiling"),
    "floor-stuff": ("floor","floor"),
    "textile-stuff": ("textile","textile"),
    "building-stuff": ("building","building"),
    "plant-stuff": ("plant","plant"),
    "water-stuff": ("water","water"),
}
AMBIGUOUS_MEMBERS = {
    "sports-things": {"kite"},
    "furniture-things": {"potted plant","toilet"},
    "furniture-stuff": {"door-stuff","mirror-stuff","counter","light","stairs"},
    "appliance-things": {"sink"},
    "floor-stuff": {"carpet"},
    "textile-stuff": {"mat","banner","napkin","pillow"},
    "building-stuff": {"bridge","tent","roof"},
    "plant-stuff": {"leaves","flower","branch","straw"},
    "water-stuff": {"fog"},
}
GLOSS = {
    "orange":"orange fruit","mouse":"computer mouse","remote":"remote control",
    "tv":"television","light":"light fixture","counter":"countertop","desk-stuff":"desk",
    "door-stuff":"door","mirror-stuff":"mirror","waterdrops":"water droplets","window-blind":"window blind",
    "wall-brick":"brick wall","wall-concrete":"concrete wall","wall-panel":"paneled wall",
    "wall-stone":"stone wall","wall-tile":"tiled wall","wall-wood":"wooden wall",
    "floor-marble":"marble floor","floor-stone":"stone floor","floor-tile":"tiled floor",
    "floor-wood":"wooden floor","ceiling-tile":"tiled ceiling","hair drier":"hair dryer",
    "playingfield":"playing field","skis":"pair of skis",
}
PNG_THINGS = """tennis racket|surfboard|skateboard|baseball glove|baseball bat|kite|sports ball|snowboard|skis|frisbee
suitcase|tie|handbag|eye glasses|shoe|umbrella|backpack|hat
giraffe|zebra|bear|elephant|cow|sheep|horse|dog|cat|bird
bench|parking meter|stop sign|street sign|fire hydrant|traffic light
boat|truck|train|bus|airplane|motorcycle|car|bicycle
person
hair brush|toothbrush|hair drier|teddy bear|scissors|vase|clock|book
blender|refrigerator|sink|toaster|oven|microwave
cell phone|keyboard|remote|mouse|laptop|tv
door|toilet|desk|window|dining table|mirror|bed|potted plant|couch|chair
cake|donut|pizza|hot dog|carrot|broccoli|orange|sandwich|apple|banana
bowl|spoon|knife|fork|cup|wine glass|plate|bottle"""
PNG_STUFF = """water-other|waterdrops|sea|river|fog
ground-other|playingfield|platform|railroad|pavement|road|gravel|mud|dirt|snow|sand
solid-other|hill|mountain|stone|rock|wood
sky-other|clouds
plant-other|straw|moss|branch|flower|leaves|bush|tree|grass
structural-other|railing|net|cage|fence
building-other|roof|tent|bridge|skyscraper|house
food-other|vegetable|salad|fruit
textile-other|banner|pillow|blanket|curtain|cloth|clothes|napkin|towel|mat|rug
furniture-other|stairs|light|counter|mirror-stuff|cupboard|cabinet|shelf|table|desk-stuff|door-stuff
window-other|window-blind
floor-other|floor-stone|floor-marble|floor-wood|floor-tile|carpet
ceiling-other|ceiling-tile
wall-other|wall-concrete|wall-stone|wall-brick|wall-wood|wall-panel|wall-tile
metal|plastic|paper|cardboard"""
PNG_PARENT_THINGS = {
    "sports":61,"accessory":162,"animal":263,"outdoor":352,"vehicle":431,"person":481,
    "indoor":532,"appliance":610,"electronic":677,"furniture":766,"food":878,"kitchen":979,
}
PNG_PARENT_STUFF = {
    "water":33,"ground":123,"solid":218,"sky":263,"plant":324,"structural":403,"building":465,
    "food":521,"textile":605,"furniture":728,"window":801,"floor":845,"ceiling":890,"wall":940,"rawmaterial":1002,
}


def raster_check(path, parent_of):
    red_pixels = np.asarray(Image.open(path).convert("RGB"))
    if red_pixels.shape != (1030,1010,3):
        raise ValueError("Unexpected publisher raster")
    red = (red_pixels[:,:,0] > 190) & (red_pixels[:,:,1] < 160) & (red_pixels[:,:,2] < 160)
    findings = []
    for side, layout, yparents, xp, xl in (
        ("things",PNG_THINGS,PNG_PARENT_THINGS,270,387),
        ("stuff",PNG_STUFF,PNG_PARENT_STUFF,775,892),
    ):
        leaves = layout.replace("\n","|").split("|")
        # The right tip of every leaf node generates two consecutive red pixels.
        peak = np.where(red[:,xl+4])[0]
        yl = peak[::2]
        if len(leaves) != 91 or len(peak) != 182 or not np.all(peak[1::2]-yl == 1):
            raise ValueError(f"Raster leaf lane is not the publisher tree for {side}")
        x = np.arange(xp+10,xl-10)
        for label,y in zip(leaves,yl,strict=True):
            scores = {}
            for parent, midpoint in yparents.items():
                path_y = np.rint(midpoint+(x-xp)*(int(y)-midpoint)/(xl-xp)).astype(int)
                scores[parent] = float(np.stack([red[path_y+i,x] for i in (-1,0,1)]).any(axis=0).mean())
            ranked = sorted(scores,key=lambda p:(-scores[p],p))
            expected = parent_of[label]
            if ranked[0]+"-"+side != expected or scores[ranked[0]] < .9 or scores[ranked[0]] == scores[ranked[1]]:
                raise ValueError(f"Raster/MATLAB conflict {label}: {expected}, {ranked[:2]}, {scores}")
            findings.append(dict(label=label,parent=expected,
                                 source_point=[xp,yparents[ranked[0]]],
                                 target_point=[xl,int(y)],red_trace_fraction=scores[ranked[0]],
                                 next_candidate_fraction=scores[ranked[1]]))
    return {r["label"]:r for r in findings}


def build(root, run):
    src = root/"source"
    checkout = src/"cocostuff"
    version = subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if version != PUBLISHER:
        raise ValueError("Unexpected COCO-Stuff publisher checkout")
    index = checkout/"labels.txt"
    code, figure = src/"CocoStuffClasses.m", src/"cocostuff-labelhierarchy.png"
    if (hash_file(figure) != "45bfa27143d4dbf92dc83476d37338d60050fc061890c99d74ccf0852af54737"
            or hash_file(code) != CODE_SHA256):
        raise ValueError("Unrecognized official hierarchy source bytes")
    labels = {int(i):v for line in index.read_text(encoding="utf-8-sig").splitlines()
              if line.strip() for i,v in [line.split(": ",1)]}
    if set(labels) != set(range(183)) or len(set(labels.values())) != len(labels):
        raise ValueError("Wrong COCO-Stuff label IDs")
    raw = [(i,c,p) for i,line in enumerate(code.read_text(encoding="utf-8-sig").splitlines(),1)
           if (match:=re.match(r"\s*'([^']+)',\s*'([^']+)'",line)) for c,p in [match.groups()]]
    leaf_lines = {child:(line,parent) for line,child,parent in raw if child in set(labels.values())-{"unlabeled"}}
    if len(leaf_lines) != 182:
        raise ValueError("Publisher's machine-readable labels do not match official release")
    raster = raster_check(figure,{k:p for k,(_,p) in leaf_lines.items()})
    if set(raster) != set(leaf_lines):
        raise ValueError("PNG label coverage changed")
    exclusions, edges, source_rows = [], [], []
    nodes = {}
    for iid,name in sorted(labels.items()):
        if iid == 0 or iid in UNANNOTATED or name.endswith("-other"):
            reason = ("void" if iid == 0 else "publisher unannotated thing placeholder"
                      if iid in UNANNOTATED else "open-ended -other residual class")
            exclusions.append(dict(label_id=iid,label=name,reason=reason))
            if iid:
                line,parent = leaf_lines[name]
                source_rows.append(dict(label_id=iid,label=name,publisher_parent=parent,code_line=line,
                                        keep_edge=False,reason=reason,**{k:v for k,v in raster[name].items()
                                                                       if k not in ("label","parent")}))
            continue
        child = f"leaf:{iid:03d}"
        nodes[child] = dict(id=child,label=name,prompt_name=GLOSS.get(name,name),label_id=iid,kind="annotated_leaf")
        line,parent = leaf_lines[name]
        reason = ""
        if parent not in GROUPS:
            reason = "publisher contextual, artificial, self-duplicate or ambiguous grouping"
        elif name in AMBIGUOUS_MEMBERS.get(parent,()):
            reason = "compound, material, part-of or ambiguous grouping; independent leaf retained"
        else:
            stable,gloss = GROUPS[parent]
            pid = "super:"+stable
            nodes[pid] = dict(id=pid,label=stable,prompt_name=gloss,label_id=None,kind="publisher_supercategory")
            edges.append(dict(parent=pid,child=child,label=name,publisher_parent=parent,code_line=line,
                              source=f"{TREE_URI}#L{line}"))
        source_rows.append(dict(label_id=iid,label=name,publisher_parent=parent,code_line=line,
                                keep_edge=not reason,reason=reason,**{k:v for k,v in raster[name].items()
                                                                   if k not in ("label","parent")}))
    if len({r["prompt_name"] for r in nodes.values()}) != len(nodes):
        raise ValueError("Duplicate model prompts would duplicate the query candidates")
    edge_pairs = {(e["parent"],e["child"]) for e in edges}
    if len(edge_pairs) != len(edges) or any(a==b for a,b in edge_pairs):
        raise ValueError("Nonunique or self edge")
    graph = dict(nodes=[nodes[k] for k in sorted(nodes)],edges=sorted(edges,key=lambda e:(e["parent"],e["child"])),
                 annotations_all_labels=labels,unannotated_thing_ids=sorted(UNANNOTATED),
                 exclusions=exclusions,
                 source=dict(cooc_stuff_164k_commit=version,hierarchy_commit=TREE_REV,
                             hierarchy_matlab=TREE_URI,hierarchy_png=PNG_URI,
                             sha256=dict(labels_txt=hash_file(index),hierarchy_matlab=hash_file(code),
                                         hierarchy_png=hash_file(figure),labels_md=hash_file(checkout/"labels.md"),
                                         readme=hash_file(checkout/"README.md"))),
                 source_overlap=dict(leaf_names_checked=182,raster_edges_checked=len(raster),
                                     minimum_red_agreement=min(v["red_trace_fraction"] for v in raster.values())),
                 dropped_internal_groups=sorted({p for _,p in leaf_lines.values()}-set(GROUPS)),
                 policy="publisher-only edges; no contractions through contextual roots; keep clear isolated leaves")
    out = run/"evidence"
    out.mkdir(parents=True,exist_ok=True)
    output_json(out/"graph.json",graph)
    output_json(out/"publisher-edge-audit.json",source_rows)
    with (out/"edges.csv").open("w",encoding="utf8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(edges[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(graph["edges"])
    print(f"Reconciled {len(raster)} publisher leaf edges using both sources; {len(nodes)} nodes and {len(edges)} retained edges")


CODE_SHA256 = "8acda56288125da9caece0c254b71f04fa94281a0f0e7ea79430ba0ab7d2444b"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    build(a.out,a.run)
