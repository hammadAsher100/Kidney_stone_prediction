"""Display native high-score distractors and reference-matching candidates after scoring."""
from PIL import Image,ImageDraw,ImageOps
from cyst_review import font
from cyst_regions import ROOT,read

base = ROOT/"outputs/cyst_supervision"


def main():
    examples = [r for f in range(4) for r in read(base/f"cases{f}.json") if "contrast" in r]
    examples.sort(key=lambda r:r["contrast"][0]["native"]-r["contrast"][1]["native"])
    sheet = Image.new("RGB",(1100,1190),"#f6f9fa")
    pen = ImageDraw.Draw(sheet)
    pen.text((16,10),"Native rank errors   /   cyan matches automatic box, amber is a competing region",
             font=font(22),fill="#11364b")
    for i,r in enumerate(examples[:6]):
        x,y = i%2*550+12,i//2*376+60
        with Image.open(ROOT/"project_data"/r["name"]) as image:
            frame = image.convert("RGB")
        draw = ImageDraw.Draw(frame)
        for c,color in zip(r["contrast"],("#2eeaff","#ffa32c")):
            l,t,u,v = c["box"]
            draw.rectangle((l,t,u-1,v-1),outline=color,width=3)
        a,b = r["contrast"]
        pen.text((x,y),f'{r["name"].split("/")[-1]}   {r["source"]}   {a["native"]:.3f} vs {b["native"]:.3f}',
                 font=font(17),fill="#11364b")
        sheet.paste(ImageOps.pad(frame,(530,338),color="black"),(x,y+25))
    sheet.save(base/"rank_errors.png")


if __name__=="__main__":
    main()
