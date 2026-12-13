"""Generate the full-state learning curve with ReportLab."""
import csv, math, statistics, sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

with Path(__file__).with_name('million_fit.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['split']=='iid']
sizes = sorted({int(r['train']) for r in rows})
assert len(sizes)==4 and len(rows)==12
c = Canvas(sys.argv[1], pagesize=(250,164), invariant=True)
c.setTitle("Binary-single validation of training-set scaling")
ink = HexColor('#17283A')
blue = HexColor('#006DA8')
orange = HexColor('#C35100')

def x(n):
    return 35+195*math.log(n/sizes[0])/math.log(sizes[-1]/sizes[0])

for key,base,low,high,ticks,title,color in [
        ('dr',95,5,9.5,[5,7,9],'a   Position error',blue),
        ('dv',25,.52,.64,[.52,.56,.60,.64],'b   Velocity error',orange)]:
    c.setFont('Helvetica-Bold',8.5)
    c.setFillColor(ink)
    c.drawString(5,base+59,title)
    c.setFont('Times-Italic',10)
    c.drawRightString(232,base+59,'a' if key=='dr' else 'v')
    c.setFont('Times-Roman',7)
    c.drawString(232,base+57,'0')
    def y(v):
        assert low <= v <= high
        return base+51*(v-low)/(high-low)
    c.setFont('Helvetica',7.5)
    for v in ticks:
        c.drawRightString(26,y(v)-2.5, str(v) if key=='dr' else f'{v:.2f}')
        c.setStrokeColor(HexColor('#CED7DC'))
        c.setLineWidth(.35)
        c.line(30,y(v),236,y(v))
    prev = None
    for n in sizes:
        values = [float(r[key]) for r in rows if int(r['train'])==n]
        assert len(values)==3
        mid = y(statistics.median(values))
        c.setStrokeColor(color)
        c.setFillColor(color)
        c.setLineWidth(.85)
        if prev:
            c.line(*prev,x(n),mid)
        prev = x(n),mid
        c.line(x(n),y(min(values)),x(n),y(max(values)))
        for v in min(values),max(values):
            c.line(x(n)-3,y(v),x(n)+3,y(v))
        c.circle(x(n),mid,2.15,stroke=0,fill=1)
c.setFillColor(ink)
for n in sizes:
    c.drawCentredString(x(n),13,f'{n:,}')
c.setFont('Helvetica',8)
c.drawCentredString(132,2,'Training endpoints (log scale)')
c.save()
