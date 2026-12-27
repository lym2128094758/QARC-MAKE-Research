"""Windows/offline Tk application. No network, no model output, no image metadata visible."""
from pathlib import Path
import sys, tkinter as tk, hashlib
from tkinter import ttk,messagebox
from PIL import Image,ImageTk,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import Store,load,P,GUIDE,CHOICES
class Viewer:
    def __init__(self,root,store):
        self.root=root;self.store=store
        root.title('图像类别核对');root.geometry('1100x760');root.minsize(820,540)
        root.option_add('*Font',('Microsoft YaHei UI',11))
        base=ttk.Frame(root,padding=35);base.pack(expand=True);self.base=base
        ttk.Label(base,text='图像类别核对',font=('Microsoft YaHei UI',22,'bold')).pack(anchor='w',pady=10)
        ttk.Label(base,text='请独立判断，不与他人讨论。首次登入会登记席位，恢复时请使用相同编号和口令。\n不要填写真实姓名或个人信息。第三人仅处理分歧或未决项。',wraplength=610).pack(anchor='w',pady=8)
        self.role=ttk.Combobox(base,state='readonly',values=['A 独立核对','B 独立核对','C 第三人裁决']);self.role.current(0);self.role.pack(fill='x',pady=7)
        ttk.Label(base,text='匿名编号').pack(anchor='w');self.name=ttk.Entry(base);self.name.pack(fill='x',pady=5)
        ttk.Label(base,text='个人口令（至少六位）').pack(anchor='w');self.pin=ttk.Entry(base,show='*');self.pin.pack(fill='x',pady=5)
        ttk.Button(base,text='开始或继续',command=self.start).pack(fill='x',pady=15)
    def start(self):
        try:self.store.login(self.role.get()[0],self.name.get(),self.pin.get())
        except ValueError as e:return messagebox.showwarning('请检查',str(e))
        self.base.destroy();body=ttk.Frame(self.root,padding=16);body.pack(fill='both',expand=True)
        body.columnconfigure(0,weight=1);body.rowconfigure(1,weight=1)
        self.count=ttk.Label(body);self.count.grid(row=0,column=0,sticky='w',pady=7)
        self.cv=tk.Canvas(body,bg='#12202b',highlightthickness=0);self.cv.grid(row=1,column=0,sticky='nsew')
        self.cv.bind('<ButtonPress-1>',lambda e:self.cv.scan_mark(e.x,e.y));self.cv.bind('<B1-Motion>',lambda e:self.cv.scan_dragto(e.x,e.y,gain=1))
        self.cv.bind('<MouseWheel>',lambda e:self.paint(1.25 if e.delta>0 else .8))
        foot=ttk.Frame(body);foot.grid(row=2,column=0,sticky='ew',pady=7)
        for name,size in [('缩小',.8),('适合窗口',0),('放大',1.25)]:ttk.Button(foot,text=name,command=lambda v=size:self.paint(v)).pack(side='left')
        ttk.Label(foot,text='  滚轮缩放，按住拖动').pack(side='left')
        right=ttk.Frame(body,padding=(18,0,0,0),width=310);right.grid(row=0,column=1,rowspan=3,sticky='ns')
        self.category=ttk.Label(right,font=('Microsoft YaHei UI',16,'bold'),wraplength=290);self.category.pack(anchor='w',pady=10)
        self.definition=ttk.Label(right,wraplength=290);self.definition.pack(anchor='w',pady=5)
        ttk.Label(right,text='以画面中可识别的内容为准。证据不足请保留疑问，不因没有看清而选择不存在。',wraplength=290,foreground='#30586e').pack(anchor='w',pady=8)
        self.choice=tk.StringVar()
        for c,v in CHOICES.items():ttk.Radiobutton(right,variable=self.choice,value=c,text=v).pack(anchor='w',pady=3)
        ttk.Label(right,text='请简述依据或无法判断的原因').pack(anchor='w',pady=8)
        self.why=tk.Text(right,width=26,height=4,wrap='word');self.why.pack(fill='x')
        ttk.Button(right,text='确认并自动保存，进入下一项',command=self.submit).pack(fill='x',pady=10)
        ttk.Label(right,text='已提交的判断会锁定，关闭窗口即可暂停。',wraplength=290).pack(anchor='w')
        self.root.update_idletasks();self.next()
    def paint(self,mult=0):
        w,h=self.cv.winfo_width(),self.cv.winfo_height()
        self.zoom=max(.15,min(6,self.zoom*mult)) if mult else min(w/self.img.width,h/self.img.height)
        scaled=self.img.resize((max(1,int(self.img.width*self.zoom)),max(1,int(self.img.height*self.zoom))),Image.Resampling.LANCZOS)
        self.photo=ImageTk.PhotoImage(scaled)
        self.cv.delete('all');self.cv.create_image(max(w,scaled.width)//2,max(h,scaled.height)//2,image=self.photo)
        self.cv.config(scrollregion=(0,0,max(w,scaled.width),max(h,scaled.height)))
        self.cv.xview_moveto(.5-w/(2*max(w,scaled.width)));self.cv.yview_moveto(.5-h/(2*max(h,scaled.height)))
    def next(self):
        tasks,n=self.store.pending()
        if not tasks:
            messagebox.showinfo('已保存','本席位的全部任务已完成。感谢参与。');self.root.destroy();return
        self.current=tasks[0];r=self.store.tasks[self.current]
        self.count.config(text=f'第 {n-len(tasks)+1} 项，共 {n} 项')
        self.choice.set('');self.why.delete('1.0','end')
        self.category.config(text=r['name']);self.definition.config(text=GUIDE[r['name']])
        try:
            path=Path(r['file'])
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=r['sha256']:raise ValueError
            with Image.open(path) as image:self.img=ImageOps.exif_transpose(image).convert('RGB')
        except (OSError,ValueError):
            messagebox.showerror('无法加载','原图缺失或校验不符。已暂停，未写入本项。');self.root.destroy();return
        self.paint()
    def submit(self):
        try:self.store.save(self.current,self.choice.get(),self.why.get('1.0','end').strip())
        except ValueError as e:return messagebox.showwarning('请检查',str(e))
        self.next()
if __name__=='__main__':
    root=tk.Tk()
    try:Viewer(root,Store(P/'review.sqlite',load()))
    except Exception as e:
        messagebox.showerror('加载失败','请让本机管理员核对数据与环境。');raise
    root.mainloop()
