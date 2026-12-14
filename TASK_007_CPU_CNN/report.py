"""Aggregate complete folds, verify the classical baseline and package deliverables."""
import json
import sys
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from preflight import BINARY, OUT, RESULTS, classical_check, freeze, keyed, require, rows, save
from train import CLASSES, sha, write_csv

METRICS = OUT/"metrics"
PREDICTIONS = OUT/"predictions"
FIGURES = OUT/"figures"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(numerator,denominator):
    return float(numerator/denominator) if denominator else 0.


def ap(truth,score):
    order = np.argsort(-score,kind="stable")
    truth,score = truth[order],score[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]),len(score)-1]
    tp = truth.cumsum()[ends]
    return ratio(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1)),truth.sum())


def evaluate_binary(truth,pred,score):
    tp,fp,fn,tn = (int(expression.sum()) for expression in (truth&pred,~truth&pred,truth&~pred,~truth&~pred))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn),average_precision=ap(truth,score))


def render_confusions(dataset, classes, matrix):
    image = Image.new("RGB",(1120,660),"white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",21)
    big = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",32)
    draw.text((50,34),f"Dataset {dataset} | pooled out-of-fold confusion",fill="#1a3044",font=big)
    draw.text((50,85),"Rows: true classes    Columns: predicted classes    Counts and row percentages",fill="#435971",font=font)
    cell=165
    start_x, start_y = 238, 165
    for index,label in enumerate(classes):
        draw.text((start_x+index*cell+cell//2,145),label,anchor="mm",font=font,fill="#1a3044")
        draw.text((start_x-12,start_y+index*102+49),label,anchor="rm",font=font,fill="#1a3044")
    for row_idx,row in enumerate(matrix):
        for column_idx,count in enumerate(row):
            left,top=start_x+column_idx*cell,start_y+row_idx*102
            share=ratio(count,row.sum())
            color=tuple(int(246*(1-share)+shade*share) for shade in (25,98,150))
            draw.rectangle((left,top,left+cell-5,top+97),fill=color)
            draw.text((left+cell//2,top+32),f"{count:,}",anchor="mm",font=big,fill="white" if share>.6 else "#1a3044")
            draw.text((left+cell//2,top+69),f"{share:.1%}",anchor="mm",font=font,fill="white" if share>.6 else "#1a3044")
    image.save(FIGURES/f"dataset_{dataset}_confusion.png",dpi=(240,240))


def render_loss(dataset, logs):
    image = Image.new("RGB",(1120,675),"white")
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",21)
    big=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",32)
    draw.text((50,34),f"Dataset {dataset} | training loss",fill="#1a3044",font=big)
    draw.text((50,85),"Weighted cross-entropy; each line is a fresh model trained on four folds.",fill="#435971",font=font)
    maximum=max(float(row["weighted_training_loss"]) for row in logs)*1.06
    left,top,right,bottom=110,160,895,555
    point=lambda epoch,loss:(left+(right-left)*(epoch-1)/14,bottom-(bottom-top)*loss/maximum)
    for tick in range(6):
        loss=maximum*tick/5
        _,position=point(1,loss)
        draw.line((left,position,right,position),fill="#dce6ef",width=2)
        draw.text((left-10,position),f"{loss:.2f}",anchor="rm",font=font,fill="#435971")
    for epoch in (1,3,5,7,9,11,13,15):
        position,_=point(epoch,0)
        draw.text((position,bottom+30),str(epoch),anchor="mm",font=font,fill="#435971")
    draw.text(((left+right)//2,615),"Training epoch",anchor="mm",font=font,fill="#1a3044")
    colors=("#126a9a","#b44914","#27824c","#8258a2","#9c2862")
    for fold,color in enumerate(colors,1):
        values=[point(int(row["epoch"]),float(row["weighted_training_loss"])) for row in logs if row["fold"]==str(fold)]
        require(len(values)==15,"Incomplete loss trace")
        draw.line(values,fill=color,width=4)
        draw.line((930,205+fold*48,965,205+fold*48),fill=color,width=4)
        draw.text((978,205+fold*48),f"Fold {fold}",anchor="lm",font=font,fill="#1a3044")
    image.save(FIGURES/f"dataset_{dataset}_training_loss.png",dpi=(240,240))


def pack(stem,paths):
    zip_path=OUT/f"TASK_007_{stem}.zip"
    names=[path.relative_to(OUT).as_posix() for path in sorted(paths)]
    require(names and len(names)==len(set(names)) and all(
        name.endswith((".py",".md",".json",".csv",".png",".log")) and not name.startswith((".venv/","tmp/"))
        for name in names),"Unexpected ZIP member")
    with ZipFile(zip_path,"w",ZIP_DEFLATED,compresslevel=6) as package:
        for name in names:
            package.write(OUT/name,name)
    with ZipFile(zip_path) as package:
        require(package.testzip() is None and package.namelist()==names,"ZIP integrity failure")
    return dict(archive=str(zip_path),bytes=zip_path.stat().st_size,sha256=sha(zip_path),members=len(names))


def main():
    merged,features,audit=freeze()
    prior=load_json(OUT/"preflight.json")
    config=load_json(OUT/"config.json")
    elapsed=load_json(OUT/"elapsed.json")
    require(audit["input_sha256"]==prior["input_sha256"]==config["input_sha256"],"Frozen artifacts changed")
    require(elapsed["experiment_hash"]==config["experiment_hash"],"Runtime hash mismatch")
    classical=classical_check(merged,features)
    thresholds=keyed(rows(RESULTS/"threshold_folds.csv"),
                     ("dataset","comparison","representation","feature","fold"),"thresholds")
    predictions,performance,multi,per_class,confusion,subtypes,trigger,errors,binary,conflict=[],[],[],[],[],[],[],[],[],[]
    fold_logs=[]
    for folder in (METRICS,PREDICTIONS,FIGURES):
        folder.mkdir(exist_ok=True)
    for dataset,classes in CLASSES.items():
        local,logs=[],[]
        folders=[OUT/"runs"/f"dataset_{dataset}"/f"fold_{fold}" for fold in range(1,6)]
        for fold,folder in enumerate(folders,1):
            artifact=load_json(folder/"complete.json")
            require(artifact["experiment_hash"]==config["experiment_hash"],"Fold config mismatch")
            for name,checksum in artifact["sha256"].items():
                require(sha(folder/name)==checksum,f"Fold output hash mismatch: {name}")
            performance.append(dict(dataset=dataset,fold=fold,**artifact))
            fold_rows=list(rows(folder/"oof.csv"))
            require(len(fold_rows)==artifact["n_held"],"Wrong held fold record count")
            for row in fold_rows:
                key=(row["dataset"],row["image_id"])
                info=merged[key]
                probabilities=np.array([float(row[f"p_{label}"]) for label in classes])
                require(row["dataset"]==dataset and row["fold"]==str(fold)==info["fold"]
                        and row["cv_group"]==info["cv_group"] and row["original_label"]==info["label"]
                        and row["true_class"]==row["mapped_label"]==info["mapped_label"]
                        and row["predicted_class"]==classes[probabilities.argmax()]
                        and np.isfinite(probabilities).all() and np.all((probabilities>=0)&(probabilities<=1))
                        and abs(probabilities.sum()-1)<1e-6,f"Invalid OOF data: {key}")
            local.extend(fold_rows)
            logs.extend(rows(folder/"loss.csv"))
            fold_logs.append(folder/"loss.csv")
        keys=keyed(local,("dataset","image_id"),"OOF")
        require(keys.keys()=={key for key in merged if key[0]==dataset},"Missing OOF IDs")
        write_csv(PREDICTIONS/f"dataset_{dataset}_oof.csv",local)
        predictions.extend(local)
        render_loss(dataset,logs)
        for scope in ("pooled","1","2","3","4","5"):
            subset=[row for row in local if scope=="pooled" or row["fold"]==scope]
            matrix=np.zeros((len(classes),len(classes)),dtype=int)
            for row in subset:
                matrix[classes.index(row["true_class"]),classes.index(row["predicted_class"])]+=1
            scores=[]
            for idx,label in enumerate(classes):
                tp=int(matrix[idx,idx])
                actual,pred=int(matrix[idx,:].sum()),int(matrix[:,idx].sum())
                score=dict(dataset=dataset,scope=scope,label=label,precision=ratio(tp,pred),recall=ratio(tp,actual),
                           f1=ratio(2*tp,actual+pred),support=actual)
                per_class.append(score)
                scores.append(score)
                for col,predicted in enumerate(classes):
                    confusion.append(dict(dataset=dataset,scope=scope,true_class=label,predicted_class=predicted,
                                          count=int(matrix[idx,col]),row_fraction=ratio(matrix[idx,col],actual)))
            multi.append(dict(dataset=dataset,scope=scope,n=len(subset),accuracy=ratio(np.trace(matrix),len(subset)),
                              balanced_accuracy=float(np.mean([item["recall"] for item in scores])),
                              macro_f1=float(np.mean([item["f1"] for item in scores]))))
            if scope=="pooled":
                render_confusions(dataset,classes,matrix)
        for label in sorted({row["original_label"] for row in local}):
            group=[row for row in local if row["original_label"]==label]
            mapped=group[0]["true_class"]
            counts=Counter(row["predicted_class"] for row in group)
            if mapped not in ("Healthy","OtherFault","OtherAnomaly"):
                subtypes.append(dict(dataset=dataset,original_label=label,target=mapped,support=len(group),
                                     argmax_recall=ratio(counts[mapped],len(group)),correct=counts[mapped]))
            for predicted in classes:
                if predicted!=mapped:
                    errors.append(dict(dataset=dataset,original_label=label,mapped_label=mapped,predicted_class=predicted,
                                       count=counts[predicted],support=len(group),rate=ratio(counts[predicted],len(group))))
            for _,comparison,targets,healthy,feature,_ in [item for item in BINARY if item[0]==dataset]:
                if label in (*targets,healthy):
                    continue
                target_labels=sorted({info["mapped_label"] for info in merged.values() if info["label"] in targets})
                fixed=sum(sum(float(row[f"p_{kind}"]) for kind in target_labels)>=.5 for row in group)
                argmax=sum(counts[kind] for kind in target_labels)
                trigger.append(dict(dataset=dataset,comparison=comparison,original_label=label,n=len(group),
                                    argmax_trigger=argmax,argmax_rate=ratio(argmax,len(group)),
                                    probability_trigger=fixed,probability_rate=ratio(fixed,len(group))))
        if dataset=="2":
            for image_id in ("3915","7027"):
                conflict.append(keys[dataset,image_id])
        for _,comparison,targets,healthy,feature,expected in [item for item in BINARY if item[0]==dataset]:
            subset=[row for row in local if row["original_label"] in (*targets,healthy)]
            mapped=sorted({row["true_class"] for row in subset if row["original_label"] in targets})
            true=np.array([row["original_label"] in targets for row in subset])
            cnn_score=np.array([sum(float(row[f"p_{label}"]) for label in mapped) for row in subset])
            classical_score=np.full(len(subset),-1.)
            classical_pred=np.zeros(len(subset),dtype=bool)
            for fold in ("1","2","3","4","5"):
                threshold=thresholds[dataset,comparison,"gray_raw",feature,fold]
                sign=int(threshold["sign"])
                reference=np.sort([sign*float(features[dataset,row["image_id"]][feature]) for row in subset
                                   if row["fold"]!=fold and features[dataset,row["image_id"]][feature]
                                   and np.isfinite(float(features[dataset,row["image_id"]][feature]))])
                require(len(reference)>0,"Empty reference")
                for idx,row in enumerate(subset):
                    value=features[dataset,row["image_id"]][feature]
                    if row["fold"]!=fold or not value or not np.isfinite(float(value)):
                        continue
                    oriented=sign*float(value)
                    classical_pred[idx]=oriented>=float(threshold["oriented_threshold"])
                    classical_score[idx]=(np.searchsorted(reference,oriented,"left")+np.searchsorted(reference,oriented,"right"))/(2*len(reference))
            for method,condition,score in (("CNN",cnn_score>=.5,cnn_score),("TASK-006",classical_pred,classical_score)):
                for fold in ("pooled","1","2","3","4","5"):
                    kept=np.array([fold=="pooled" or row["fold"]==fold for row in subset])
                    result=evaluate_binary(true[kept],condition[kept],score[kept])
                    if method=="TASK-006" and fold=="pooled":
                        require(result["tp"]==expected and all(result[k.lower()]==v for k,v in classical[comparison].items()),
                                f"TASK-006 confusion mismatch: {comparison}")
                    binary.append(dict(dataset=dataset,comparison=comparison,scope=fold,method=method,n=int(kept.sum()),**result))
    require(len(predictions)==11025,"Not full CV")
    for name,data in (("multiclass",multi),("per_class",per_class),("confusion",confusion),("original_subtype_recall",subtypes),
                      ("competing_fault_trigger_rates",trigger),("original_label_errors",errors),
                      ("matched_binary_comparisons",binary),("conflicting_labels_oof",conflict)):
        write_csv(METRICS/f"{name}.csv",data)
    save("model_performance.json",performance)
    training=sum(row["training_seconds"] for row in performance)
    overview=["# TASK-007 — CPU CNN feasibility", "",
              f"Complete exploratory out-of-fold predictions: {len(predictions):,} (D0: 5,025; D2: 6,000), in separate models. No formal test or reserved image entered this experiment.",
              f"Total training time: {training:.1f} s; training command wall time including input validation, smoke checks, caching and held-fold inference: {elapsed['this_execution_seconds']:.1f} s.",
              "", "## Multiclass argmax", "", "| Dataset | Accuracy | Balanced accuracy | Macro F1 |", "|---|---:|---:|---:|"]
    for row in multi:
        if row["scope"]=="pooled":
            overview.append(f"| {row['dataset']} | {row['accuracy']:.3f} | {row['balanced_accuracy']:.3f} | {row['macro_f1']:.3f} |")
    overview+=["","### Recall by original candidate subtype","",
               *[f"- D{row['dataset']} {row['original_label']}: {row['correct']}/{row['support']} ({row['argmax_recall']:.1%})"
                 for row in subtypes],
               "","## Matched binary comparisons","",
               "| Comparison | Method | TP / FP / FN / TN | Precision | Recall | F1 | AP |","|---|---|---|---:|---:|---:|---:|"]
    for row in binary:
        if row["scope"]=="pooled":
            overview.append(f"| {row['comparison']} | {row['method']} | {row['tp']} / {row['fp']} / {row['fn']} / {row['tn']} | "
                            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['average_precision']:.3f} |")
    overview+=["","### Dominant multiclass errors by original class",""]
    for dataset in CLASSES:
        biggest=sorted((row for row in errors if row["dataset"]==dataset and row["count"]>0),key=lambda row:-row["count"])[:5]
        overview.extend(f"- D{dataset} {row['original_label']} → {row['predicted_class']}: {row['count']}/{row['support']} ({row['rate']:.1%})"
                        for row in biggest)
    overview+=["","### Conflicting Dataset 2 duplicate","",
               *[f"- {row['image_id']}, fold {row['fold']}: {row['original_label']} → {row['predicted_class']}."
                 for row in conflict],
               "Same pixels under different targets make at least one of these two argmax cases wrong under identical predictions. Both stayed together. Their label conflict also gives contradictory supervision in the four training partitions that contain them. No deletion or change was applied; their effect on model fitting was not estimated.","",
               "## Desktop resource use","",
               "| Dataset | Parameters | Fold 5 state bytes | Time for 5 folds (s) | Batch-1 median / p95 (ms) |",
               "|---|---:|---:|---:|---:|"]
    for row in performance:
        if row["fold"]==5:
            total=sum(item["training_seconds"] for item in performance if item["dataset"]==row["dataset"])
            overview.append(f"| {row['dataset']} | {row['trainable_parameters']:,} | {row['state_dict_bytes']:,} | {total:.1f} | "
                            f"{row['inference']['median_ms']:.3f} / {row['inference']['p95_ms']:.3f} |")
    overview+=["","Fold 5 model, 20 warmups plus 200 timed inference-mode calls; preprocessing excluded; not Raspberry Pi timing.",
               "","## Protocol and limits","",
               "- Dataset-specific gray_raw decode was verified against TASK-006 on 22 crops. Both inputs are divided by 255; D0 uses bilinear fitting to 64×64 with centered edge padding, retaining original crop pixels (the TASK-006 padding mask is only used for verification of feature statistics). D2 uses stored H40 × W24 orientation. No source images are included in reports.",
               "- Five frozen folds per dataset; group isolation uses available filename and exact-duplicate metadata and cannot establish physical independence. No held-fold fitting, epoch selection, threshold tuning or normalization. Each fold used final epoch 15.",
               "- Zero-denominator precision, recall and F1 return zero. Balanced accuracy is macro recall over fixed mapped classes. Confusion rows normalize by true class count. Subtype recall and competing-fault argmax triggers use multiclass argmax, separate from binary recall.",
               "- Binary comparisons filter on true labels and use the sum of target softmax probabilities at 0.5 with all other probability mass retained. Classical fixed decisions use the original fold thresholds and directions. Classical AP uses oriented, fold-training empirical percentiles as in TASK-006. Both APs integrate tied-score precision steps, independent of their threshold.",
               "- CNN and classical rules use different supervision. Classical features were selected during TASK-006 exploration of these same folds. Fixed operating points and prior exploratory use preclude an unbiased superiority claim. OtherFault/OtherAnomaly do not prove the absence of a physical hotspot; predictions are crop labels and cannot establish localization or temperature.",
               "","See README.md for commands and the metrics CSVs for full tables."]
    (OUT/"REPORT.md").write_text("\n".join(overview)+"\n",encoding="utf-8")
    report_files=[OUT/name for name in ("README.md","REPORT.md","preflight.py","train.py","report.py","preflight.json",
                                       "config.json","environment.json","smoke.json","elapsed.json","model_performance.json","training.log",
                                       "install.log")]
    report_files+=sorted(METRICS.glob("*.csv"))+fold_logs
    for path in FIGURES.glob("*.png"):
        with Image.open(path) as image:
            image.load()
    archives=[pack("REPORTS",report_files),pack("PREDICTIONS",list(PREDICTIONS.glob("*.csv"))),pack("FIGURES",list(FIGURES.glob("*.png")))]
    save("archive_checksums.json",archives)
    print(json.dumps(dict(archives=archives,multiclass=[row for row in multi if row["scope"]=="pooled"],
                          binary=[row for row in binary if row["scope"]=="pooled"],runtime=elapsed,
                          training_seconds=training,inference=[row for row in performance if row["fold"]==5]),indent=2))


if __name__=="__main__":
    main()
