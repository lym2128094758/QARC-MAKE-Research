"""Isolated workflow regression. All sample answers are simulated only in TemporaryDirectory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, csv, hashlib, sys, tkinter as tk
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import Store,load,P,GUIDE,subset
from blind import Viewer
from PIL import Image
def reject(f):
    try:f()
    except ValueError:return
    raise AssertionError('expected rejection')
def run():
    data=load();tasks=subset(data)
    assert len(tasks)==30
    assert len({x['image_id'] for x in data})==20
    assert len({x['token'] for x in data})==34
    assert len({(x['dataset'],x['u']) for x in data})==22
    assert all(x['name'] in GUIDE for x in data)
    for r in data:
        with Path(r['file']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
        with Image.open(r['file']) as im:im.verify()
    with TemporaryDirectory(dir=P) as tmp:
        out=Path(tmp);db=out/'sandbox.db'
        a=Store(db,data)
        reject(lambda:a.login('C','arb','secret'))
        a.login('A','a00','secret')
        pending,n=a.pending();assert n==30
        a.save(pending[0],'1','simulated')
        reject(lambda:a.save(pending[0],'0','simulated'))
        a.db.close();a=Store(db,data)
        reject(lambda:a.login('A','a00','wrongpw'))
        a.login('A','a00','secret');assert len(a.pending()[0])==29
        for k in a.pending()[0]:a.save(k,'1','simulated')
        assert a.export(out)['slots_filled']==5 and not (out/'disputes.csv').exists()
        b=Store(db,data);reject(lambda:b.login('B','a00','secret'));b.login('B','b00','secret')
        assert len(b.pending()[0])==30
        for i,k in enumerate(b.pending()[0]):b.save(k,'0?X1'[min(i,3)],'simulated')
        c=Store(db,data);c.login('C','arb','secret')
        assert len(c.pending()[0])==3
        for k in c.pending()[0]:c.save(k,'0','simulated')
        result=c.export(out)
        assert result['disagreements']==3 and result['uncertain_or_unreadable']==2 and result['remaining']==0
        for o in (a,b,c):o.db.close()
        # Exercise real GUI callbacks without opening visible windows or saving into live data.
        app=tk.Tk();app.withdraw();s=Store(out/'ui.db',data);view=Viewer(app,s)
        view.name.insert(0,'QA0');view.pin.insert(0,'tester');view.start()
        app.update_idletasks();view.paint(1.25);view.paint(.8);view.paint(0)
        view.choice.set('?');view.why.insert('1.0','simulated');view.submit()
        assert len(s.pending()[0])==29
        app.destroy();s.db.close()
    print('PASS workflow simulation only. 38 slots, 20 images, 34 distinct concepts by image, 30 pending tasks.')
    print('PASS source JPEG digest+decode, Tk load/zoom/save, resume, anonymous role binding, early adjudication denied, arbitration, conflict export. No human judgments generated.')
if __name__=='__main__':run()
