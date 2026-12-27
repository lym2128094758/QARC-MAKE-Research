"""Pandoc + XeLaTeX. Generate a paginated PDF from the same two Markdown sources."""
import re,subprocess as sp,sys,os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parents[1]/'paper/internal-v2'
B=H/'_build'
B.mkdir(exist_ok=True)
def run(args,inp=None):
    z=sp.run(args,cwd=P,input=inp,stdout=sp.PIPE,stderr=sp.STDOUT)
    if z.returncode:
        print(z.stdout.decode('utf8',errors='replace')[-1800:])
        raise RuntimeError(args[0])
    return z.stdout.decode('utf8',errors='replace').replace('\r\n','\n')
print(run(['pandoc','--version']).splitlines()[0],run(['xelatex','--version']).splitlines()[0])
md=(P/'README.md').read_text(encoding='utf8').split('[数学证明附录]')[0].strip()+'\n\n'+(P/'appendix.md').read_text(encoding='utf8')
def tb(m):
    rows=[line.strip('|').split('|') for line in m[0].strip().splitlines()]
    n=len(rows[0])
    code=[r'\begin{center}\small\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}l'+'r'*(n-1)+r'@{}}\toprule']
    for j,cols in enumerate(rows):
        assert len(cols)==n
        if j==1: code.append(r'\midrule');continue
        code.append(' & '.join(c.replace('%',r'\%').replace('−',r'$-$') for c in cols)+r' \\')
    return '\n~~~{=latex}\n'+'\n'.join(code)+r'\bottomrule\end{tabular}\end{adjustbox}\end{center}'+'\n~~~\n\n'
md=re.sub(r'(?m)(?:^\|[^\n]+\|\n)+',tb,md+'\n')
def fig(m):
    return '\n~~~{=latex}\n'+r'\begin{center}\includegraphics[width=.98\linewidth,height=.34\textheight,keepaspectratio]{figures/'+m[1]+'.pdf}'+r'\end{center}'+'\n~~~\n'
md=re.sub(r'!\[.*?\]\(figures/(\w+)\.svg\)',fig,md)
md=md.replace('−',r'$-$')
tex=run(['pandoc','-f','markdown+tex_math_dollars+raw_tex+raw_attribute-smart','-t','latex','--wrap=none'],md.encode())
tex=tex.replace(r'\section{数学证明与验证附录}',r'\clearpage\section{数学证明与验证附录}').replace(r'\subsection{参考文献}',r'\clearpage\subsection{参考文献}')
tex=re.sub(r'(?m)^\\textbf\{表 ([A1-6])',r'\\Needspace{11\\baselineskip}\\textbf{表 \1',tex)
tex=tex.replace(r'\textbf{图 ',r'\small\textbf{图 ')
tex=re.sub(r'(?m)^(\\small\\textbf\{图 [^\n]+)$',r'\1\\par\\normalsize',tex)
tex=re.sub(r'(?m)^\\section\{单个标签',r'\\section{单个标签',tex)

tex=re.sub(r'(?s)(\\begin\{center\}\\includegraphics.*?\\normalsize)',lambda m:r'\par\noindent\begin{minipage}{\linewidth}'+m[1]+r'\end{minipage}\par',tex)
tex=tex.replace(r'\subsection{5　数据、计算与报告约定}',r'\clearpage\subsection{5　数据、计算与报告约定}')
assert r'\$' not in tex

pre=r"""\documentclass[UTF8,zihao=5,fontset=fandol,a4paper]{ctexart}
\usepackage[inner=24mm,outer=24mm,top=23mm,bottom=22mm,headheight=16pt]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,adjustbox,xcolor,needspace,fancyhdr,hyperref}
\setmainfont{TeX Gyre Termes}
\setCJKmainfont{SimSun}[BoldFont=Microsoft YaHei Bold,ItalicFont=KaiTi]
\setCJKsansfont{Microsoft YaHei}
\setCJKfamilyfont{hei}{Microsoft YaHei Bold}
\definecolor{ink}{HTML}{163550}\definecolor{deep}{HTML}{006C67}
\hypersetup{colorlinks=true,urlcolor=deep,linkcolor=ink,pdftitle={层级多标签预测的联合审计与冲突证书}}
\setcounter{secnumdepth}{0}
\ctexset{section={format=\raggedright\bfseries\LARGE\color{ink},beforeskip=0pt,afterskip=8pt},
subsection={format=\raggedright\bfseries\Large\color{ink},beforeskip=14pt,afterskip=6pt},
subsubsection={format=\raggedright\bfseries\large\color{deep},beforeskip=10pt,afterskip=4pt}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small\color{ink}QARC\quad 层级预测的联合审计}
\fancyhead[R]{\small\color{deep}内部研究稿\quad 02}\fancyfoot[C]{\color{ink}\thepage}
\newcommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt plus 1pt}
\setlength{\emergencystretch}{3em}\renewcommand{\arraystretch}{1.16}
\clubpenalty=9000\widowpenalty=9000\raggedbottom
\begin{document}
"""
(B/'main.tex').write_text(pre+tex+'\n\\end{document}\n',encoding='utf8')
for i in range(2):
    s=run(['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(B),str(B/'main.tex')])
issues=[x for x in s.splitlines() if any(t in x for t in ['Missing character','Overfull','Undefined control','undefined references','LaTeX Warning:'])]
print('diagnostics',len(issues),*issues[:16],sep='\n')
print('tables',tex.count(r'\begin{tabular}'),'figures',tex.count(r'\includegraphics'),'tags',tex.count(r'\tag{'))
assert tex.count(r'\begin{tabular}')==7 and tex.count(r'\includegraphics')==9 and tex.count(r'\tag{')==8
if issues: raise ValueError('see TeX diagnostics')
shutil.copyfile(B/'main.tex',P/'main.tex')
shutil.copyfile(B/'main.pdf',P/'QARC-018-zh.pdf')
print('OK: compiled manuscript and appendix', (B/'main.pdf').stat().st_size,'bytes')
