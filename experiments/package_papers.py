"""Build each manuscript in isolation. Rebuild source ZIPs and verify typeset text."""
import re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf'

def run(folder,*args):
    r=subprocess.run(args,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(r.stdout.decode(errors='replace')[-1500:])
    return r.stdout.decode('utf-8',errors='replace')

def package(paper,name,limit):
    p=ROOT/('variational_'+paper)
    src=(p/'main.tex').read_text(encoding='utf8')
    if paper=='curve':
        words=len(src.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].split())
        assert 75<=words<=100,words
        print('Letter abstract:',words)
    figures=re.findall(r'\\includegraphics(?:\[.*?\])?\{(.*?)\}',src)
    assert len(figures)==4 and len(set(figures))==4 and all(f.endswith('.pdf') for f in figures)
    keys={k.strip() for group in re.findall(r'\\cite\{([^}]*)\}',src) for k in group.split(',')}
    bib=(p/'ref.bib').read_text(encoding='utf8')
    refs={}
    for k in keys:
        m=re.search(r'(?im)^@\w+\s*\{\s*'+re.escape(k)+',',bib)
        assert m,k
        i=m.end()
        level=1
        while level:
            level+=(bib[i]=='{')-(bib[i]=='}')
            i+=1
        refs[k]=bib[m.start():i]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        (w/'figures').mkdir()
        files=['main.tex','IEEEtran.cls','IEEEtran.bst','IEEEabrv.bib',*figures]
        for f in files:
            shutil.copy2(p/f,w/f)
        (w/'ref.bib').write_text('\n\n'.join(refs[k] for k in sorted(keys))+'\n',encoding='utf8')
        tex=['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']
        run(w,*tex)
        blg=run(w,'bibtex','main')
        run(w,*tex)
        run(w,*tex)
        log=(w/'main.log').read_text(errors='replace')
        print([s for s in (blg+'\n'+log).splitlines() if 'Warning' in s or 'Overfull' in s])
        assert 'Overfull' not in log and 'undefined' not in log and 'Warning--' not in blg
        assert run(p,'pdftotext','-layout','build/main.pdf','-')==run(w,'pdftotext','-layout','main.pdf','-')
        count=int(re.search(r'Pages:\s+(\d+)',run(w,'pdfinfo','main.pdf'))[1])
        assert count==limit,(paper,count)
        for f in ['main.pdf',*figures]:
            fonts=run(w,'pdffonts',f).splitlines()[2:]
            assert all('Type 3' not in row and row.split()[-5]=='yes' for row in fonts)
            if f!='main.pdf':
                assert len(run(w,'pdfimages','-list',f).splitlines())==2
        print(name,count,'pages',len(keys),'references')
        shutil.copyfile(w/'main.bbl',p/'build/main.bbl')
        shutil.copyfile(p/'build/main.pdf',OUT/(name+'.pdf'))
        with zipfile.ZipFile(OUT/(name+'-source.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in [*files,'ref.bib','main.bbl']:
                z.write(w/f,f)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for paper,name,limit in [('curve','02-Metric-Mismatch',5),('topology','03-Received-Topology',6)]:
        package(paper,name,limit)
