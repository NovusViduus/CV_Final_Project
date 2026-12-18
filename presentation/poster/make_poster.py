"""Run from this folder with Python, ReportLab, pypdf and the Lato fonts."""
import io
import shutil
import subprocess
from pathlib import Path
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle

def font(style):
    name = f"Lato-{style}.ttf"
    if Path(name).is_file():
        return name
    if shutil.which("kpsewhich"):
        return subprocess.check_output(["kpsewhich",name], text=True).strip()
    return name

for f, style in [('R','Regular'),('B','Bold'),('I','Italic')]:
    pdfmetrics.registerFont(TTFont(f, font(style)))

W,H = 2592,1728
title = "Reading Exoplanet Atmospheres from Transit Spectra"
authors = "Graeme Huntley, Shreya Sundaram, Jayasimha Shivanna, Wenqi Hao"
mem=io.BytesIO()
c=Canvas(mem,pagesize=(W,H))
black="#101113"
red="#bd1230"
def text(x,baseline,s,pt=32,f="R",color=black,center=False):
    c.setFillColor(colors.HexColor(color))
    c.setFont(f,pt)
    (c.drawCentredString if center else c.drawString)(x,H-baseline,s)
def heading(x,y,s):
    text(x,y+38,s,47,"B")
    return y+57
def para(x,y,width,s,pt=32,lead=42,f="R",color=black):
    lines=[]
    for word in s.split():
        if not lines or pdfmetrics.stringWidth(lines[-1]+' '+word,f,pt)>width:
            lines.append(word)
        else: lines[-1]+=' '+word
    for line in lines:
        text(x,y+pt*.81,line,pt,f,color)
        y+=lead
    return y
for b,s,size,f in [
    (86,title,57,"B"),
    (135,"Does turning a spectrum into an image help us identify gases?",36,"R"),
    (178,authors,33,"R"),
    (217,"CS 5330   •   Pattern Recognition and Computer Vision   •   Prof. Bruce Maxwell",30,"B")]:
    text(W/2,b,s,size,f,"#ffffff",True)

x,w=49,621
y=heading(x,274,"Measuring a transit")
y=para(x,y,w,"A planet looks larger where its atmosphere absorbs light. We tracked the star in simulated Ariel images using optical flow. We fit transit depths at 283 wavelengths for 1,100 planets.")
figs=[("infrared.pdf", x, y+17, w)]
y=para(x,y+302,w,"On 165 test planets, the CNN cut median error by 46.6%. PCA had lower RMSE. One planet caused 88.3% of the CNN’s squared error.")
y=heading(x,y+24,"Spectra or images?")
y=para(x,y,w,"We split 91,392 ABC spectra by star system. A 1D CNN read each spectrum in order. A vision transformer saw wavelength pairs as pixels.")
y=heading(x,y+24,"Missing wavelengths")
y=para(x,y,w,"The 34 Ariel bins miss the main carbon monoxide band. With only those bins, carbon monoxide R² fell from 0.65 to 0.17 in validation. Methane stayed near 0.93.")
print("left", y)
x,w=721,905
y=heading(x,274,"One transit, two ways to read it")
figs.append(("spectrum.pdf",x,347,w))
y=para(x,978,w,"WASP-39 b observed with JWST. Each pixel below the spectrum pairs two wavelengths in µm. Gray marks missing data.",29,36,"I")
y=heading(x,y+20,"Gas estimates on simulated planets (R²)")
y=para(x,y,w,"The CNN scored highest for all five gases on 13,142 spectra.",30,38)
data=[["Gas","MLP","Vision transformer","1D CNN"],
      ["Water","0.868","0.870","0.879"],["Carbon dioxide","0.934","0.932","0.942"],
      ["Carbon monoxide","0.600","0.550","0.635"],["Methane","0.929","0.928","0.935"],
      ["Ammonia","0.794","0.793","0.820"]]
table=Table(data,colWidths=[310,130,295,170],rowHeights=[53]+[47]*5)
table.setStyle(TableStyle([
    ("FONTNAME",(0,0),(-1,-1),"R"),("FONTSIZE",(0,0),(-1,-1),30),
    ("LEADING",(0,0),(-1,-1),36),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ("ALIGN",(1,0),(-1,-1),"CENTER"),("LEFTPADDING",(0,0),(0,-1),15),
    ("FONTNAME",(-1,0),(-1,-1),"B"),("FONTNAME",(0,0),(-1,0),"B"),
    ("TEXTCOLOR",(-1,1),(-1,-1),colors.HexColor(red)),
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(red)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f1f1f1"),colors.white])]))
y+=table.wrap(0,0)[1]+11
table.drawOn(c,x,H-y)
print("center",y)

x,w=1680,863
y=heading(x,274,"Four planets in the NASA archive")
figs.append(("temperatures.pdf",x,347,w))
y=para(x,774,w,"Bars show ±1 predicted standard deviation. For K2-18 b, the estimate moved from 1,522 K to 1,504 K. The catalog gives 284 K.",29,36,"I")
y=heading(x,y+23,"What transferred to JWST?")
y=para(x,y,w,"In our first run, the encoder matched 62.6% of simulated spectra to a second view, up from 44.9% using the raw shape. For JWST we found the same planet in 25 of 33 searches using raw spectra and 20 using the encoder.",31,40)
y=para(x,y+14,w,"We learned to reverse the changes our generator made to simulated spectra. For 27 real planets, median absolute temperature error rose from 386.6 K to 391.5 K. Only two fell inside the error bars either way. We couldn’t verify the gas amounts.",31,40)
y=heading(x,y+22,"Unusual spectra")
y=para(x,y,w,"We added anomalies to 3,848 simulated spectra. Our detector caught 34.2% and flagged 0.8% of unchanged spectra. It caught 62.5% of haze cases but only 9.3% of cloud cases.",31,40)
print("right", y)
text(49,1552,"Data   Ariel Data Challenge 2025   •   Atmospheric Big Challenge (Changeat & Yip, 2023)   •   NASA Exoplanet Archive",25,"R","#42454b")
text(1822,1552,"github.com/NovusViduus/CV_Final_Project",25,"B",red)
c.linkURL("https://github.com/NovusViduus/CV_Final_Project",(1822,H-1560,2475,H-1523),relative=0,thickness=0)
c.showPage()
c.save()
writer=PdfWriter()
page=writer.add_page(PdfReader("letterhead.pdf").pages[0])
page.merge_page(PdfReader(mem).pages[0])
for fn,x,y,w in figs:
    plot=PdfReader(fn).pages[0]
    scale=w/float(plot.mediabox.width)
    page.merge_transformed_page(plot,Transformation().scale(scale).translate(x,H-y-scale*float(plot.mediabox.height)))
writer.add_metadata({"/Title":title,"/Author":authors,"/Subject":"CS 5330 | Northeastern University"})
writer.write("CS5330-Poster.pdf")
