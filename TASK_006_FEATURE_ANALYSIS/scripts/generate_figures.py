"""Render independent 300 dpi figures from the permitted exploratory data."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extract_features import BASES, image_and_representations, representations
from prepare_subset import MANIFESTS, OUT, RESULTS, ROOT, isolated_path, read_csv
from statistical_analysis import HEALTHY, load, pairs

INK, MUTED, GRID = "#17273b", "#435770", "#dce5ee"
COLORS = ("#006d9c", "#b84d17", "#478443", "#845b9e", "#207e7a")
WIDTH, HEIGHT = 1560, 960
REPS = ("gray_raw", "gray_minmax", "gray_robust")


@lru_cache
def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def figure(number, title, subtitle):
    picture = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, WIDTH, 14), fill=COLORS[0])
    draw.text((72, 48), f"DATASET {number}  /  EXPLORATORY ANALYSIS", font=font(24, True), fill=COLORS[0])
    draw.text((72, 87), title, font=font(48, True), fill=INK)
    draw.text((74, 155), subtitle, font=font(25), fill=MUTED)
    return picture, draw


def bars(draw, entries, maximum, axis, baseline=None):
    x0, x1 = 390, 1435
    draw.text((x0, 213), axis, font=font(23, True), fill=INK)
    step = min(57, 625 / len(entries))
    for index, (label, value, display, color) in enumerate(entries):
        y = 258 + index * step
        draw.text((x0-18, y+17), label, anchor="rm", font=font(24), fill=INK)
        draw.rectangle((x0,y,x1,y+34), fill="#f0f4f8")
        end = x0+(x1-x0)*value/maximum
        if value > 0:
            draw.rectangle((x0,y,end,y+34), fill=color)
        draw.text((x1+10, y+17), display, anchor="lm", font=font(23, True), fill=INK)
        if baseline is not None:
            marker = x0+(x1-x0)*baseline/maximum
            draw.line((marker,y,marker,y+34), fill=INK, width=2)


def axes(draw, xlabel, ylabel, ymax=1., bounds=(135, 258, 1085, 800), xmax=1.):
    x0,y0,x1,y1 = bounds
    for index in range(6):
        x, y = x0+(x1-x0)*index/5, y1-(y1-y0)*index/5
        draw.line((x,y0,x,y1), fill=GRID, width=2)
        draw.line((x0,y,x1,y), fill=GRID, width=2)
        draw.text((x,y1+13), f"{index*xmax/5:.2g}", anchor="mt", font=font(23), fill=MUTED)
        draw.text((x0-14,y), f"{index*ymax/5:.2g}", anchor="rm", font=font(23), fill=MUTED)
    draw.text((x0,y0-38), ylabel, font=font(23,True), fill=INK)
    draw.text(((x0+x1)/2,y1+55), xlabel, anchor="mt", font=font(24,True), fill=INK)
    return lambda x,y: (x0+(x1-x0)*x/xmax,y1-(y1-y0)*y/ymax)


def series(draw, project, xs, ys, color):
    points = [project(float(x),float(y)) for x,y in zip(xs,ys)]
    if len(points) > 1:
        draw.line(points, fill=color, width=5, joint="curve")


def legend(draw, entries):
    for index,(label,color) in enumerate(entries):
        y = 281+index*43
        draw.line((1115,y+13,1145,y+13), fill=color, width=5)
        draw.text((1158,y), label, font=font(19), fill=INK)


def thumb(picture, raw, box):
    image = Image.fromarray(raw)
    x,y,width,height = box
    image.thumbnail((width,height), Image.Resampling.NEAREST)
    factor = min(width/image.width, height/image.height)
    if factor > 1:
        image = image.resize((int(image.width*factor),int(image.height*factor)), Image.Resampling.NEAREST)
    picture.paste(image,(x+(width-image.width)//2,y+(height-image.height)//2))


def gallery(picture, draw, samples, sub):
    columns = 4
    for idx,(raw,title,detail) in enumerate(samples):
        x,y = 74 + (idx % columns)*357, 220+(idx//columns)*sub
        height = sub-60
        draw.rectangle((x,y,x+327,y+height),fill="#edf2f6")
        thumb(picture,raw,(x+4,y+4,319,height-8))
        draw.text((x+3,y+height+3),title,font=font(19,True),fill=INK)
        draw.text((x+3,y+height+26),detail,font=font(16),fill=MUTED)


def diverging(value):
    if not np.isfinite(value):
        return (211,215,223)
    end = np.array((22,95,145) if value >= 0 else (169,68,29))
    return tuple((255+(end-255)*abs(np.clip(value,-1,1))).astype(int))


def display_feature(value):
    return value.replace("_minus_", " − ").replace("_", " ")


def main():
    ranks = read_csv(RESULTS / "feature_ranking.csv")
    threshold = read_csv(RESULTS / "threshold_results.csv")
    difficult = read_csv(RESULTS / "difficult_examples.csv")
    trigger = read_csv(RESULTS / "fault_trigger_rates.csv")
    correlations = read_csv(RESULTS / "feature_correlations.csv")
    curves = json.loads((RESULTS / "threshold_curves.json").read_text(encoding="utf-8"))
    for number in (0, 2):
        dataset = str(number)
        ids, labels, features = load(number)
        subset = read_csv(MANIFESTS / ("dataset_0_training_ids.csv" if number == 0 else "dataset_2_exploratory_ids.csv"))
        members = {row["image_id"]: row for row in subset}
        base = ROOT / ("dataset/New folder/PVF-10/PVF_10_Ori/train" if number == 0 else "dataset/New folder (2)/InfraredSolarModules/images")
        plots = OUT / "figures" / f"dataset_{number}"
        plots.mkdir(parents=True, exist_ok=True)
        classes = Counter(labels)
        comparisons = list(pairs(number, labels, primary=True))
        primary, candidate, healthy = comparisons[0]
        bests = [max((row for row in threshold if row["dataset"] == dataset and row["comparison"] == name),
                     key=lambda row: float(row["f1"])) for name, _, _ in comparisons]
        best = bests[0]
        pos_legend = ["Hot cell"] if number == 0 else ["A: Hot-Spot family", "B: Cell family", "C: All four"]

        def save(image, name):
            image.save(plots / (name+".png"), dpi=(300,300), optimize=True)

        @lru_cache(maxsize=32)
        def raw_for(image_id):
            path = isolated_path(members[image_id]["path"], base)
            return image_and_representations(number, path.read_bytes())

        image, draw = figure(number,"Class distribution","Original labels; counts refer to analyzed images only.")
        bars(draw, [(label,count,f"{count:,}",COLORS[int(label in candidate)]) for label,count in sorted(classes.items())],
             max(classes.values()),"Images")
        save(image,"01_class_distribution")

        image, draw = figure(number,"Representative labels","Examples from the permitted subset; nearest-neighbor scaling for display only.")
        selected_labels = [healthy,*candidate,*[label for label in sorted(classes) if label not in {*candidate,healthy}]]
        examples = []
        for label in selected_labels:
            locations = np.flatnonzero(labels == label)
            values = features["gray_raw"]["p99_minus_median"][locations]
            distances = np.abs(values-np.nanmedian(values))
            image_id = ids[locations[np.nanargmin(distances)]]
            examples.append((raw_for(image_id),label,image_id))
        gallery(image,draw,examples,235)
        save(image,"02_sample_comparison")

        image, draw = figure(number,"Preprocessing comparison","Same crops across columns; display scale is fixed within each representation.")
        samples, histograms = [], []
        for label in (healthy,candidate[0]):
            example = next(item for item in examples if item[1] == label)
            raw = example[0]
            mask, versions = representations(number,raw)
            samples.append((raw,f"{label}: source",example[2]))
            for tag, values in versions[:3]:
                render = np.where(mask,values,0)*(1 if tag=="gray_raw" else 255)
                samples.append((np.uint8(np.clip(render,0,255)),tag.replace("gray_",f"{label}: "),"masked outside foreground" if number==0 else "native crop"))
                if tag == "gray_raw":
                    histograms.append((np.histogram(values[mask],32,(0,255),density=False)[0]/mask.sum(),label))
        gallery(image,draw,samples,345)
        save(image,"03_preprocessing_comparison")

        image,draw=figure(number,"Native grayscale intensity histograms","Foreground pixel distributions for the two crops in Figure 03; illustrative only.")
        peak=max(hist.max() for hist,_ in histograms)
        project=axes(draw,"Native intensity (0–255)","Fraction per bin",ymax=round(float(peak)+.02,2),xmax=255)
        for index,(hist,_) in enumerate(histograms):
            series(draw,project,(np.arange(32)+.5)*255/32,hist,COLORS[index])
        legend(draw,[(label,COLORS[index]) for index,(_,label) in enumerate(histograms)])
        save(image,"04_intensity_histograms")

        image,draw=figure(number,"Feature distributions by class",f"Median, IQR and 5th–95th percentiles: {best['representation']} / {display_feature(best['feature'])}.")
        values=features[best["representation"]][best["feature"]]
        finite=values[np.isfinite(values)]
        lo,hi=np.percentile(finite,[.2,99.8])
        x0,x1=390,1445
        def value_x(value):
            return x0+float(np.clip((value-lo)/(hi-lo or 1),0,1))*(x1-x0)
        for index,label in enumerate(selected_labels):
            group=values[(labels==label)&np.isfinite(values)]
            if not len(group):
                continue
            y=257+index*48
            draw.text((365,y),label,anchor="rm",font=font(24),fill=INK)
            q05,q25,q50,q75,q95=map(value_x,np.percentile(group,[5,25,50,75,95]))
            color=COLORS[int(label in candidate)]
            draw.line((q05,y,q95,y),fill=color,width=3)
            draw.rectangle((q25,y-14,q75,y+14),fill="#e1edf4",outline=color,width=2)
            draw.line((q50,y-14,q50,y+14),fill=color,width=4)
        for value in np.linspace(lo,hi,6):
            draw.text((value_x(value),850),f"{value:.3g}",anchor="mt",font=font(21),fill=MUTED)
        save(image,"05_feature_boxplots")

        image,draw=figure(number,"Correlation of threshold features","Spearman rank correlation; raw grayscale; pairwise finite images.")
        keys=("max_minus_median","p99_minus_median","max_local3_minus_median","max_local5_minus_median",
              "bright_ratio_k1","bright_ratio_k2","bright_ratio_k3","local_contrast")
        table={}
        for row in correlations:
            if row["dataset"]==dataset and row["representation"]=="gray_raw" and row["spearman_rho"]:
                first,second=row["feature_1"],row["feature_2"]
                table[first,second]=table[second,first]=float(row["spearman_rho"])
        for i,first in enumerate(keys):
            y=260+72*i
            draw.text((492,y+33),display_feature(first),anchor="rm",font=font(22),fill=INK)
            draw.text((542+i*99,242),str(i+1),anchor="mb",font=font(22,True),fill=INK)
            for j,second in enumerate(keys):
                x=500+j*99
                value=1 if first==second else table.get((first,second),np.nan)
                draw.rectangle((x,y,x+85,y+66),fill=diverging(value))
                draw.text((x+42,y+33),f"{value:.2f}" if np.isfinite(value) else "NA",anchor="mm",
                          font=font(22,True),fill="white" if abs(value)>.72 else INK)
        draw.text((502,855),"Columns follow the same order as rows.",font=font(21),fill=MUTED)
        save(image,"06_feature_correlation")

        image,draw=figure(number,"Single-feature separability","Candidate versus healthy reference; AUC is oriented toward the more discriminative direction.")
        chosen=[row for row in ranks if row["dataset"]==dataset and row["comparison"]==primary and row["auc_oriented"]
                and min(int(row["n_pos_defined"])/int(row["n_pos_total"]),int(row["n_neg_defined"])/int(row["n_neg_total"]))>=.95][:10]
        entries=[]
        for index,row in enumerate(chosen):
            label=f"{index+1:02d}  {display_feature(row['feature'])}"
            entries.append((label,float(row["auc_oriented"]),f"{float(row['auc_oriented']):.3f}",COLORS[REPS.index(row["representation"])] if row["representation"] in REPS else COLORS[3]))
        bars(draw,entries,1.,"Oriented ROC-AUC",.5)
        draw.text((74,869),"Blue: raw   •   Orange: min–max   •   Green: robust   •   Purple: raw RGB channel",font=font(22),fill=MUTED)
        save(image,"07_feature_separability")

        for is_pr in (False,True):
            title="Precision–recall curves" if is_pr else "Receiver operating characteristic"
            image,draw=figure(number,title,"Held-out exploratory fold scores for the highest-F1 tested rule per comparison.")
            project=axes(draw,"Recall" if is_pr else "Healthy false positive rate","Precision" if is_pr else "True positive rate")
            if not is_pr:
                series(draw,project,[0,1],[0,1],"#9aa8b8")
            descriptions=[]
            for index,row in enumerate(bests):
                curve=curves["|".join(row[key] for key in ("dataset","comparison","representation","feature"))]
                if is_pr:
                    xs,ys=curve["recall"],curve["precision"]
                    prior=(int(row["tp"])+int(row["fn"]))/sum(int(row[key]) for key in ("tp","fp","tn","fn"))
                    series(draw,project,[0,1],[prior,prior],diverging(.22+index*.16))
                else:
                    xs,ys=curve["fpr"],curve["recall"]
                series(draw,project,xs,ys,COLORS[index])
                descriptions.append((f"{pos_legend[index]}: {float(row['pr_auc' if is_pr else 'roc_auc']):.3f}",COLORS[index]))
            legend(draw,descriptions)
            save(image,"09_precision_recall_curves" if is_pr else "08_roc_curves")

        image,draw=figure(number,"Confusion matrices","Pooled held-out classifications; negatives are healthy examples only.")
        for index,row in enumerate(bests):
            x=120+index*495
            draw.text((x,255),pos_legend[index],font=font(26,True),fill=INK)
            for j,text in enumerate(("Predicted −","Predicted +")):
                draw.text((x+53+j*152,323),text,font=font(20),fill=MUTED)
            for j,(name,key) in enumerate((("TN","tn"),("FP","fp"),("FN","fn"),("TP","tp"))):
                left=x+30+(j%2)*152
                top=365+(j//2)*135
                draw.rectangle((left,top,left+147,top+130),fill="#d3e9f3" if j in (0,3) else "#f8e2d6")
                draw.text((left+73,top+35),name,anchor="mm",font=font(23,True),fill=INK)
                draw.text((left+73,top+83),f"{int(row[key]):,}",anchor="mm",font=font(34,True),fill=INK)
            draw.text((x+30,666),f"Exploratory F1: {float(row['f1']):.3f}",font=font(23),fill=MUTED)
        save(image,"10_confusion_matrices")

        image,draw=figure(number,"Competing fault trigger rates","Highest-F1 primary rule; a trigger on another fault class may be a true hotspot.")
        chosen=[row for row in trigger if all(row[k]==best[k] for k in ("dataset","comparison","representation","feature"))]
        chosen.sort(key=lambda row:-float(row["trigger_rate"]))
        bars(draw,[(row["fault_label"],float(row["trigger_rate"]),f'{float(row["trigger_rate"]):.0%}',COLORS[1]) for row in chosen],
             1.,"Out-of-fold trigger fraction")
        save(image,"11_fault_trigger_rates")

        image,draw=figure(number,"Difficult held-out examples","Primary rule; displayed values are fold-relative scores, not probabilities.")
        chosen=[row for row in difficult if row["dataset"]==dataset and row["comparison"]==primary]
        gallery(image,draw,[(raw_for(row["image_id"]),f"{row['example_type']}: {row['label']}",
                            f"{row['image_id']} · score {float(row['oof_score']):.2f}") for row in chosen],235)
        save(image,"12_difficult_examples")
        print(f"Dataset {number}: {len(list(plots.glob('*.png')))} figures",flush=True)


if __name__ == "__main__":
    main()
