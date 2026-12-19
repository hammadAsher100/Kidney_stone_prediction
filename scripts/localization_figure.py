"""Plot selected validation examples as separate reference and prediction layers."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from localization_cases import validation, OUT
from localization_score import consensus


def main():
    # Cases illustrate mechanisms after scoring. They are unrelated to gallery selection.
    examples = {
        "cyst_01242": "Disjoint prediction",
        "cyst_01539": "Prompt disagreement",
        "tumor_02249": "Rescued overlap",
        "tumor_02201": "False rescue",
        "stone_00812": "Lost at 768",
    }
    fig,axes = plt.subplots(5,4,figsize=(11,13),facecolor="#fafbf9")
    fig.subplots_adjust(left=.03,right=.97,bottom=.045,top=.905,hspace=.30,wspace=.04)
    fig.text(.03,.965,"Where the predictions change",size=19,weight="bold",color="#123d32")
    fig.text(.03,.938,"Validation slices   /   Green automated reference   /   Blue kidney prompt   /   Amber prediction",size=11)
    for row,im,y,a,_ in validation():
        stem = Path(row["image"]).stem
        if stem not in examples:
            continue
        i = list(examples).index(stem)
        k = int(y.max())
        with np.load(OUT/"predictions"/(stem+".npz")) as z:
            candidate = consensus(z["rescue"],z["mirror"]) if k==2 else z["large"]
        with Image.open(OUT/"kidney_proxy"/(stem+".png")) as source:
            region = np.asarray(source)>0
        if k==3:
            yy,xx = np.nonzero(y)
            cy,cx = int(yy.mean()),int(xx.mean())
            window = np.s_[max(0,cy-70):cy+70,max(0,cx-70):cx+70]
        else:
            window = np.s_[:,:]
        def layer(ax,m,color):
            if m[window].any():
                ax.contour(m[window].astype(float),levels=[.5],colors=[color],linewidths=1.2)
        titles = [stem.replace("_"," ").title(), "Reference + prompt","E0",
                  "Stable rescue" if k==2 else "768 input"]
        for j,ax in enumerate(axes[i]):
            ax.imshow(np.asarray(im)[window])
            ax.set_title(titles[j],size=10,color="#13382e",weight="bold")
            ax.axis("off")
            if j==1:
                layer(ax,region,"#5ab7ff")
                layer(ax,y==k,"#52ffc0")
            if j>=2:
                pred = a if j==2 else candidate
                layer(ax,pred==k,"#ffb63e")
                if not (pred[window]==k).any():
                    ax.text(.03,.06,"No contour in view",transform=ax.transAxes,color="#ffb63e",size=9)
        axes[i,0].text(.5,-.11,examples[stem],transform=axes[i,0].transAxes,
                       ha="center",size=9,color="#275343")
    fig.text(.035,.012,"Stone shown at 140-pixel crop. All other views are full frames. Neither reference nor kidney prompt is independently verified.",size=9)
    fig.savefig(OUT/"examples.png",dpi=122)
    plt.close(fig)


if __name__=="__main__":
    main()
