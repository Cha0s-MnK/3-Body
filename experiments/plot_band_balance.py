"""Generate the one-column vector figure from the paired validation scores."""
import csv
import sys
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

with Path(__file__).with_name("band_balance.csv").open() as stream:
    runs = {(int(r["draw"]), int(r["seed"]), r["arm"]): r
            for r in csv.DictReader(stream) if r["group"] == "all"}
assert len(runs) == 33
c = canvas.Canvas(sys.argv[1], pagesize=(248, 153), invariant=True)
c.setTitle("Effect of equal pericenter counts on validation errors")
ink = HexColor("#17283A")
colors = [HexColor(h) for h in ["#006DA8", "#C35100", "#20775D"]]


def point(j, x, y):
    c.setFillColor(colors[j])
    if j == 0:
        c.circle(x, y, 2.15, stroke=0, fill=1)
    elif j == 1:
        c.rect(x-1.95, y-1.95, 3.9, 3.9, stroke=0, fill=1)
    else:
        p = c.beginPath()
        p.moveTo(x, y+2.65)
        p.lineTo(x-2.5, y-1.9)
        p.lineTo(x+2.5, y-1.9)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


for j, seed in enumerate((42, 73, 104)):
    point(j, 48+j*58, 6)
    c.setFillColor(ink)
    c.setFont("Helvetica", 8)
    c.drawString(54+j*58, 3, f"Seed {seed}")

for key, left, step, title, unit in [
        ("dr", 23, .2, "a   Position", "a"), ("dv", 153, .005, "b   Velocity", "v")]:
    c.setFont("Helvetica-Bold", 9)
    c.drawString(left, 142, title)
    c.setFont("Times-Italic", 10)
    c.drawRightString(left+87, 142, unit)
    c.setFont("Times-Roman", 7)
    c.drawString(left+87, 140, "0")
    c.setFont("Helvetica", 7.5)
    for i in range(-4, 5):
        y = 82 + 12*i
        c.setStrokeColor(ink if i == 0 else HexColor("#CED7DC"))
        c.setLineWidth(.7 if i == 0 else .35)
        c.line(left, y, left+90, y)
        if i % 2 == 0:
            c.drawRightString(left-3, y-2.5, f"{i*step:g}" if key == "dr" else f"{i*step:.2f}")
    for draw in range(5):
        x = left+9+18*draw
        c.setFillColor(ink)
        c.drawCentredString(x, 24, str(draw+1))
        for j, seed in enumerate((42,73,104)):
            delta = (float(runs[draw,seed,"equal"][key]) -
                     float(runs[draw,seed,"proportional"][key]))
            assert abs(delta) < 4*step
            point(j, x+(j-1)*5, 82+12*delta/step)
    c.setFillColor(ink)
    c.setFont("Helvetica", 8)
    c.drawCentredString(left+45, 14, "Subsample draw")
c.save()
