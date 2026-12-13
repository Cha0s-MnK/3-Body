"""Rebuild the circular-loss and phase-error panels from archived results."""
from pathlib import Path
import csv, statistics,sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

def read(name):
    with Path(__file__).with_name(name).open() as f:
        return list(csv.DictReader(f))

hist = read("phase_history.csv")
scores = read("phase_scores.csv")
c = Canvas(sys.argv[1],pagesize=(250,206),invariant=True)
c.setTitle("Independent binary phase supervision")
dark,blue,red,green,grid = map(HexColor,("#17283A","#006DA8","#C35100","#20775D","#CED7DC"))

def label(x,y,s,b=False,align="left",color=dark):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if b else "Helvetica",8.5 if b else 7.5)
    {"left":c.drawString,"right":c.drawRightString,"mid":c.drawCentredString}[align](x,y,s)

def line(x,y,X,Y,color=grid,w=.4):
    c.setStrokeColor(color)
    c.setLineWidth(w)
    c.line(x,y,X,Y)

label(2,197,"a   Phase loss",True)
for x,col,name in [(122,blue,"Training"),(178,red,"Validation")]:
    line(x,200,x+10,200,col,1.3)
    label(x+13,197,name)
def ya(t):
    return 121+(t-.28)*390
for v in (.30,.35,.40,.45):
    line(26,ya(v),239,ya(v))
    label(22,ya(v)-2.5,f"{v:.2f}",align="right")
for key,col in (("phase",blue),("val_phase",red)):
    last=None
    for ep in (1,10,20,30,40,50,60):
        x=29+(ep-1)*3.5
        values=[float(r[key]) for r in hist if int(r["epoch"])==ep and r["weight"]=="1"]
        assert len(values)==3
        y=ya(statistics.median(values))
        if last:
            line(*last,x,y,col,1.15)
        c.setFillColor(col)
        c.circle(x,y,1.9,fill=1,stroke=0)
        last=x,y
        if key=="phase":
            label(x,113,str(ep),align="mid")
label(132,103,"Epoch",align="mid")
label(2,89,"b   Median phase error (degrees)",True)
for v in (30,35,40,45):
    y=18+4*(v-30)
    line(25,y,238,y)
    label(21,y-2.5,str(v),align="right")
for j,(mode,title,col) in enumerate([("control","Control",blue),("joint","Joint state",red),
                                      ("rotated","Phase head",green)]):
    x=51+81*j
    label(x,5,title,align="mid",color=col)
    vals=[float(r["phase_true_pair_deg"]) for r in scores if r["split"]=="iid" and r["mode"]==mode]
    for i,v in enumerate(vals):
        old=lasts[i] if j else None
        y=18+4*(v-30)
        if old:
            line(old[0]+3,old[1],x-3,y,HexColor("#8D9BA6"),.65)
        c.setFillColor(col)
        if i==0:
            c.circle(x,y,2.15,stroke=0,fill=1)
        elif i==1:
            c.rect(x-2,y-2,4,4,stroke=0,fill=1)
        else:
            p=c.beginPath()
            p.moveTo(x,y+2.5)
            p.lineTo(x-2.5,y-1.9)
            p.lineTo(x+2.5,y-1.9)
            p.close()
            c.drawPath(p,stroke=0,fill=1)
    lasts=[(x,18+4*(v-30)) for v in vals]
c.save()
