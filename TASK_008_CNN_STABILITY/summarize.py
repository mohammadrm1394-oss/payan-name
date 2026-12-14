"""Verify complete runs, analyze paired results and package artifacts."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stability as task

import json
from collections import Counter, defaultdict
from itertools import product
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, OLD, CLASSES = task.OUT, task.OLD, task.CLASSES
read, rows, write, require = task.read_json, task.rows, task.write_csv, task.require
METRICS, PRED, FIGURES = (OUT/name for name in ("metrics","predictions","figures"))
PRIOR_METRICS=("macro_f1","accuracy","balanced_accuracy")
TARGETS={"0":("HotCell",),"2":("CellFamily","HotSpotFamily")}
COLORS={"R":"#15678b","S":"#b04d22"}


def mean_sd(values):
    return float(np.mean(values)),float(np.std(values,ddof=1)) if len(values)>1 else 0.


def checked_run(dataset,outer,role,seed,lr,epochs,protocol,selection_sha):
    folder=OUT/"runs"/f"d{dataset}_fold{outer}"/f"{role}_{seed}_{lr}_{epochs}"
    item=read(folder/"complete.json")
    expected=(dataset,outer,role,seed,lr,epochs,protocol,selection_sha)
    require(tuple(item["key"][name] for name in ("dataset","outer","role","seed","lr","epochs","protocol_sha256","selection_sha256"))==expected,
            f"Run configuration mismatch: {folder}")
    require(all(task.sha(folder/name)==value for name,value in item["files"].items()),f"Damaged run: {folder}")
    logs=list(rows(folder/"loss.csv"))
    require([int(line["epoch"]) for line in logs]==list(range(1,epochs+1))
            and all(line["bn_finite"]=="True" and np.isfinite(float(line["loss"])) for line in logs),"Invalid loss or BN record")
    return folder,item,logs


def collect():
    finished=read(OUT/"finished.json")
    protocol=read(OUT/"protocol.json")["protocol_sha256"]
    selection=read(OUT/"selection.json")
    selection_sha=task.sha(OUT/"selection.json")
    require(selection_sha==finished["selection_sha256"]==read(OUT/"selection_hash.json")["sha256"] and
            protocol==finished["protocol_sha256"]==selection["protocol_sha256"],"Final protocol or selection hash mismatch")
    datasets,old_outputs,rechecked=task.precheck()
    require(rechecked==protocol,"Preflight changed")
    original={key:item for members in datasets.values() for key,item in members}
    opts={(row["dataset"],row["outer"],row["lr"],row["epochs"]):row for row in selection["options"]}
    chosen={(row["dataset"],row["outer"]):row for row in selection["selected"]}
    require(len(opts)==40 and len(chosen)==10,"Incomplete selection")
    oof,loss,runinfo,selection_table,archive_paths,counts=defaultdict(list),[],[],[],[],Counter()

    def log(dataset,outer,role,seed,lr,epochs,folder,item,logs,provenance):
        for val in logs:
            loss.append(dict(dataset=dataset,outer=outer,role=role,seed=seed,lr=lr,final_epoch=epochs,
                             provenance=provenance,epoch=int(val["epoch"]),
                             loss=float(val["loss"] if "loss" in val else val["weighted_training_loss"]),seconds=float(val["seconds"]),
                             bn_finite=val.get("bn_finite","not logged in TASK-007")))
        runinfo.append(dict(dataset=dataset,outer=outer,role=role,seed=seed,lr=lr,epochs=epochs,provenance=provenance,
                            seconds=item.get("elapsed_seconds",item.get("training_seconds")),
                            fit_counts=json.dumps(item.get("fit_counts",item.get("training_counts")),sort_keys=True),
                            class_weights=json.dumps(item.get("weights",item.get("class_weights")),sort_keys=True)))
        if folder.is_relative_to(OUT):
            archive_paths.append(folder/"complete.json")

    for dataset in task.KIND:
        source=task.prior_data.keyed(old_outputs[dataset],("fold","image_id"),"verified prior OOF")
        for outer in task.FOLDS:
            pick=chosen[dataset,outer]
            options=[]
            for lr in task.LRS:
                checkpoints=defaultdict(dict)
                for seed in task.SEEDS:
                    folder,item,logs=checked_run(dataset,outer,"inner",seed,lr,30,protocol,None)
                    counts["inner"]+=1
                    log(dataset,outer,"inner",seed,lr,30,folder,item,logs,"TASK-008 inner holdout")
                    for epoch in task.EPOCHS:
                        checkpoints[epoch][str(seed)]=item["inner_metrics"][str(epoch)]["macro_f1"]
                for epoch,observed in checkpoints.items():
                    option=opts[dataset,outer,lr,epoch]
                    require(option["inner"]==task.inner_fold(outer) and option["macro_f1_by_seed"]==observed
                            and abs(option["mean_inner_macro_f1"]-np.mean(list(observed.values())))<1e-12,"Selection evidence mismatch")
                    options.append(option)
                    selection_table.append(dict(dataset=dataset,outer=outer,inner=option["inner"],lr=lr,epochs=epoch,
                        **{f"seed_{seed}":observed[str(seed)] for seed in task.SEEDS},mean_inner_macro_f1=option["mean_inner_macro_f1"],
                        selected=option==pick))
            best=max(row["mean_inner_macro_f1"] for row in options)
            winner=min((row for row in options if best-row["mean_inner_macro_f1"]<=1e-8),key=lambda row:(row["epochs"],-row["lr"]))
            require(winner==pick,"Chosen pair mismatch")
            held=[key for key,item in datasets[dataset] if item["fold"]==str(outer)]
            for seed in task.SEEDS:
                if seed==42:
                    reference=[source[str(outer),key[1]] for key in held]
                    counts["R_reused_TASK007"]+=1
                    provenance="TASK-007 verified reference"
                    folder=OLD/"runs"/f"dataset_{dataset}"/f"fold_{outer}"
                    log(dataset,outer,"R",seed,*task.REF,folder,read(folder/"complete.json"),list(rows(folder/"loss.csv")),provenance)
                else:
                    folder,item,logs=checked_run(dataset,outer,"R",seed,*task.REF,protocol,selection_sha)
                    reference=list(rows(folder/"oof.csv"))
                    counts["R_refit"]+=1
                    provenance="TASK-008 reference refit"
                    log(dataset,outer,"R",seed,*task.REF,folder,item,logs,provenance)
                selected=(pick["lr"],pick["epochs"])
                if selected==task.REF:
                    best_preds=reference
                    counts["S_reused_R"]+=1
                    best_source=f"exact R reuse ({provenance})"
                else:
                    folder,item,logs=checked_run(dataset,outer,"S",seed,*selected,protocol,selection_sha)
                    counts["S_refit"]+=1
                    best_preds=list(rows(folder/"oof.csv"))
                    best_source="TASK-008 selected refit"
                    log(dataset,outer,"S",seed,*selected,folder,item,logs,best_source)
                for procedure,settings,records,details in (("R",task.REF,reference,provenance),("S",selected,best_preds,best_source)):
                    require([(line["dataset"],line["image_id"]) for line in records]==held,"Held OOF order or coverage changed")
                    for row in records:
                        task.verify_prediction(row,dataset,original[dataset,row["image_id"]])
                        oof[dataset].append(dict(**row,seed=seed,procedure=procedure,lr=settings[0],epoch=settings[1],provenance=details))
    for dataset in task.KIND:
        identities={(row["image_id"],row["procedure"],row["seed"]) for row in oof[dataset]}
        require(identities==set(product((key[1] for key,_ in datasets[dataset]),("R","S"),task.SEEDS)) and
                len(identities)==len(oof[dataset]),"Incomplete OOF identities")
    require(dict(counts)==finished["completed_counts"],"Recorded versus reconstructed run count differs")
    return oof,loss,runinfo,selection_table,archive_paths,counts,finished


def analyze(oof):
    multi,per_class,confusions,subtypes,triggers,binary,errors=([] for _ in range(7))
    for dataset in task.KIND:
        classes=CLASSES[dataset]
        for procedure,seed in product(("R","S"),task.SEEDS):
            selected=[row for row in oof[dataset] if (row["procedure"],row["seed"])==(procedure,seed)]
            for scope in ("pooled",*map(str,task.FOLDS)):
                subset=[row for row in selected if scope=="pooled" or row["fold"]==scope]
                labels=np.array([row["original_label"] for row in subset])
                actual=np.array([classes.index(row["true_class"]) for row in subset])
                predicted=np.array([classes.index(row["predicted_class"]) for row in subset])
                prob=np.array([[float(row[f"p_{name}"]) for name in classes] for row in subset])
                matrix,scores=task.matrix_metrics(actual,predicted,len(classes))
                key=dict(dataset=dataset,procedure=procedure,seed=seed,scope=scope)
                multi.append(dict(**key,n=len(subset),**scores))
                ratio=task.prior_report.ratio
                for idx,label in enumerate(classes):
                    tp,actual_n,pred_n=int(matrix[idx,idx]),int(matrix[idx,:].sum()),int(matrix[:,idx].sum())
                    per_class.append(dict(**key,label=label,precision=ratio(tp,pred_n),recall=ratio(tp,actual_n),
                                          f1=ratio(2*tp,actual_n+pred_n),support=actual_n,predicted_count=pred_n,
                                          predicted_fraction=ratio(pred_n,len(subset))))
                    for col,name in enumerate(classes):
                        confusions.append(dict(**key,true_class=label,predicted_class=name,count=int(matrix[idx,col]),
                                               row_fraction=ratio(int(matrix[idx,col]),actual_n)))
                original=task.prior_data.D0 if dataset=="0" else task.prior_data.D2
                for label in sorted(original):
                    mask=labels==label
                    group=original[label]
                    index=classes.index(group)
                    if group in TARGETS[dataset]:
                        hits=int((mask&(predicted==index)).sum())
                        subtypes.append(dict(**key,original_label=label,target=group,n=int(mask.sum()),correct=hits,
                                             argmax_recall=ratio(hits,mask.sum())))
                    for col,name in enumerate(classes):
                        error_count=int((mask&(predicted==col)).sum())
                        errors.append(dict(**key,original_label=label,mapped_label=group,predicted_class=name,
                                           n=int(mask.sum()),count=error_count,fraction=ratio(error_count,mask.sum())))
                for _,name,positive,healthy,_,_ in (item for item in task.prior_data.BINARY if item[0]==dataset):
                    positive_ids=[classes.index(value) for value in sorted({original[label] for label in positive})]
                    score=prob[:,positive_ids].sum(1)
                    truth=np.isin(labels,positive)
                    argmax=np.isin(predicted,positive_ids)
                    fixed=score>=.5
                    for negative,mask in (("healthy only",truth|(labels==healthy)),("all other dataset labels",np.ones(len(labels),dtype=bool))):
                        for rule,decisions in (("multiclass argmax",argmax),("p(target)>=0.5",fixed)):
                            result=task.prior_report.evaluate_binary(truth[mask],decisions[mask],score[mask])
                            binary.append(dict(**key,comparison=name,negative_set=negative,rule=rule,
                                               positive_n=int(truth[mask].sum()),negative_n=int((~truth[mask]).sum()),**result))
                    for label in sorted(set(original)-set(positive)-{healthy}):
                        mask=labels==label
                        n=int(mask.sum())
                        ac,fc=int((mask&argmax).sum()),int((mask&fixed).sum())
                        triggers.append(dict(**key,comparison=name,original_label=label,n=n,
                                             argmax_triggers=ac,argmax_rate=ratio(ac,n),p05_triggers=fc,p05_rate=ratio(fc,n)))
    return dict(multiclass=multi,per_class=per_class,confusion=confusions,original_subtype_recall=subtypes,
                competing_fault_trigger_rates=triggers,binary_metrics=binary,original_class_predictions=errors)


def summarize_grids(tables):
    values={ (row["dataset"],"macro_f1",row["procedure"],row["scope"],row["seed"]):row["macro_f1"]
             for row in tables["multiclass"]}
    values.update({(row["dataset"],row["label"]+"_argmax_recall",row["procedure"],row["scope"],row["seed"]):row["recall"]
                   for row in tables["per_class"] if row["label"] in TARGETS[row["dataset"]]})
    grids,stability,paired=[],[],[]
    for dataset in task.KIND:
        for metric in ("macro_f1",*(target+"_argmax_recall" for target in TARGETS[dataset])):
            for procedure in ("R","S"):
                fold_means={}
                for scope in (*map(str,task.FOLDS),"pooled"):
                    scores=[values[dataset,metric,procedure,scope,seed] for seed in task.SEEDS]
                    average,spread=mean_sd(scores)
                    grids.append(dict(dataset=dataset,metric=metric,procedure=procedure,scope=scope,
                                      **dict(zip((f"seed_{seed}" for seed in task.SEEDS),scores)),mean=average,sample_sd=spread))
                    if scope!="pooled":
                        fold_means[scope]=average
                    else:
                        worst=min(fold_means,key=fold_means.get)
                        stability.append(dict(dataset=dataset,metric=metric,procedure=procedure,pooled_seed_mean=average,
                                        pooled_seed_sample_sd=spread,fold_mean_sample_sd=mean_sd(list(fold_means.values()))[1],
                                        worst_fold=worst,worst_fold_seed_mean=fold_means[worst]))
            for scope in (*map(str,task.FOLDS),"pooled"):
                for seed in task.SEEDS:
                    left,right=(values[dataset,metric,procedure,scope,seed] for procedure in ("R","S"))
                    paired.append(dict(dataset=dataset,metric=metric,scope=scope,seed=seed,R=left,S=right,S_minus_R=right-left))
    return grids,stability,paired


def hardware():
    result={}
    for dataset,(height,width) in (("0",(64,64)),("2",(40,24))):
        net=task.prior_model.network(dataset)
        parameters=sum(weight.numel() for weight in net.parameters())
        expected={"0":97779,"2":97908}[dataset]
        require(parameters==expected,f"Parameter mismatch D{dataset}")
        stages=[]
        for layer in net:
            if isinstance(layer,task.nn.Conv2d):
                macs=height*width*layer.out_channels*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1]
                stages.append(dict(name=f"conv_{len(stages)+1}",output_hw=[height,width],macs=macs))
            elif isinstance(layer,task.nn.MaxPool2d):
                height,width=height//2,width//2
            elif isinstance(layer,task.nn.Linear):
                stages.append(dict(name="linear",macs=layer.in_features*layer.out_features))
        result[dataset]=dict(trainable_parameters=parameters,conv_linear_macs=sum(stage["macs"] for stage in stages),layers=stages)
    return result


def canvas(title,note,size=(1280,710)):
    picture=Image.new("RGB",size,"white")
    draw=ImageDraw.Draw(picture)
    fonts={n:ImageFont.truetype("C:/Windows/Fonts/"+("arialbd.ttf" if n>=29 else "arial.ttf"),n) for n in (19,22,26,29,37)}
    draw.rectangle((0,0,size[0],8),fill="#184964")
    draw.text((48,37),title,font=fonts[37],fill="#173349")
    draw.text((50,95),note,font=fonts[22],fill="#435e70")
    return picture,draw,fonts


def tile(v):
    return tuple(round((1-v)*245+v*end) for end in (27,108,152))


def figures(grids,tables,loss):
    for dataset in task.KIND:
        classes=CLASSES[dataset]
        metrics=["macro_f1",*(name+"_argmax_recall" for name in TARGETS[dataset])]
        for metric in metrics:
            title=metric.replace("_"," ")
            image,draw,font=canvas(f"Dataset {dataset} | {title}","Shared 0–1 color scale; mean and sample SD are across the three paired seeds.")
            for pane,procedure in enumerate(("R","S")):
                left=80+pane*625
                draw.text((left,160),f"{procedure} | {'Fixed reference' if procedure=='R' else 'Training-selected'}",font=font[29],fill="#173349")
                for col,label in enumerate(("42","123","2026","Mean","SD")):
                    draw.text((left+120+col*91,222),label,font=font[22],anchor="mm",fill="#173349")
                data=[row for row in grids if (row["dataset"],row["metric"],row["procedure"])==(dataset,metric,procedure)]
                for idx,row in enumerate(data):
                    top=247+idx*63
                    draw.text((left+64,top+27),row["scope"],font=font[22],anchor="rm",fill="#173349")
                    for col,value in enumerate([row["seed_42"],row["seed_123"],row["seed_2026"],row["mean"],row["sample_sd"]]):
                        x=left+77+col*91
                        draw.rectangle((x,top,x+86,top+54),fill=tile(value) if col<4 else "#eef3f6")
                        draw.text((x+43,top+27),f"{value:.3f}",font=font[22],anchor="mm",fill="white" if col<4 and value>.6 else "#173349")
            image.save(FIGURES/f"d{dataset}_{metric}_grid.png",dpi=(240,240))
        for procedure in ("R","S"):
            image,draw,font=canvas(f"Dataset {dataset} | {procedure} pooled confusion by seed",
                    "Rows: true class; columns: predicted class. One matrix per seed; no pooling of predictions across seeds.",
                    size=(1480,690))
            for panel,seed in enumerate(task.SEEDS):
                left=188+panel*420
                draw.text((left,166),f"Seed {seed}",font=font[29],fill="#173349")
                subset={(row["true_class"],row["predicted_class"]):row for row in tables["confusion"]
                        if (row["dataset"],row["procedure"],row["seed"],row["scope"])==(dataset,procedure,seed,"pooled")}
                for idx,label in enumerate(classes):
                    if panel==0:
                        draw.text((left-13,260+idx*86),label,font=font[19],anchor="rm",fill="#173349")
                    draw.text((left+idx*92+43,218),str(idx+1),font=font[22],anchor="mm",fill="#173349")
                    for col,predicted in enumerate(classes):
                        row=subset[label,predicted]
                        value=row["row_fraction"]
                        x,y=left+col*92,237+idx*86
                        draw.rectangle((x,y,x+87,y+80),fill=tile(value))
                        color="white" if value>.6 else "#173349"
                        draw.text((x+43,y+25),str(row["count"]),font=font[26],anchor="mm",fill=color)
                        draw.text((x+43,y+57),f"{value:.1%}",font=font[19],anchor="mm",fill=color)
            draw.text((49,631),"Columns: "+"   ".join(f"{i+1} {name}" for i,name in enumerate(classes)),font=font[22],fill="#173349")
            image.save(FIGURES/f"d{dataset}_{procedure}_confusion.png",dpi=(240,240))
        image,draw,font=canvas(f"Dataset {dataset} | inner training loss",
                    "Average over 5 outer partitions × 3 seeds; shaded area shows ±1 sample SD.")
        local=[row for row in loss if row["dataset"]==dataset and row["role"]=="inner"]
        high=max(row["loss"] for row in local)*1.05
        left,top,right,bottom=108,188,1040,606
        point=lambda epoch,value:(left+(right-left)*(epoch-1)/29,bottom-(bottom-top)*value/high)
        for tick in np.linspace(0,high,6):
            _,yy=point(1,tick)
            draw.line((left,yy,right,yy),fill="#e1eaf0",width=2)
            draw.text((left-11,yy),f"{tick:.2f}",font=font[19],anchor="rm",fill="#173349")
        for idx,lr in enumerate(task.LRS):
            color=list(COLORS.values())[idx]
            series=[mean_sd([row["loss"] for row in local if row["lr"]==lr and row["epoch"]==epoch]) for epoch in range(1,31)]
            upper=[point(epoch,mid+sd) for epoch,(mid,sd) in enumerate(series,1)]
            lower=[point(epoch,max(0,mid-sd)) for epoch,(mid,sd) in enumerate(series,1)]
            draw.polygon(upper+lower[::-1],fill=("#d9eaf2","#f6e4dc")[idx])
            draw.line([point(epoch,mid) for epoch,(mid,_) in enumerate(series,1)],fill=color,width=4)
            draw.text((1065,244+idx*42),f"LR {lr}",font=font[22],fill=color)
        for epoch in (1,5,10,15,20,25,30):
            xx,_=point(epoch,0)
            draw.text((xx,638),str(epoch),font=font[22],anchor="mm",fill="#173349")
        draw.text(((left+right)//2,678),"Epoch",font=font[22],anchor="mm",fill="#173349")
        image.save(FIGURES/f"d{dataset}_inner_training_loss.png",dpi=(240,240))


def markdown(stability,paired,selection,finished,hardware,tables,loss):
    checks=read(OUT/"checks.json")
    d0=checks["prior_confusion_by_original"]["0"]["matrix"]
    chosen=[row for row in selection if row["selected"]]
    content=["# TASK-008 — CPU CNN stability", "",
        "Two independent datasets; three paired seeds and five locked outer folds per dataset. No reserved or formal test pixels were accessed. Prior experiments informed the predeclared design.",
        f"Verified TASK-007 D0 pooled confusion (Healthy, HotCell, OtherFault): `{d0}`. Counts were rebuilt from original-label OOF rows and matched the saved numeric tables.",
        f"Completed or reused: `{finished['completed_counts']}`. Actual desktop training invocation: {finished['this_invocation_seconds']/60:.2f} minutes; "
        f"peak process working set: {finished['desktop_peak_working_set_bytes']} bytes. This is host RAM usage, not a Pi benchmark.",
        "", "## Paired stability", "",
        "| Dataset | Metric | Procedure | Pooled mean ± SD | Across-fold SD | Worst seed-averaged fold |",
        "|---|---|---|---:|---:|---|"]
    for row in stability:
        content.append(f"| {row['dataset']} | {row['metric']} | {row['procedure']} | {row['pooled_seed_mean']:.4f} ± {row['pooled_seed_sample_sd']:.4f} "
                       f"| {row['fold_mean_sample_sd']:.4f} | {row['worst_fold']} ({row['worst_fold_seed_mean']:.4f}) |")
    content+=["","Pooled paired S−R changes by seed (42, 123, 2026):",""]
    for dataset in task.KIND:
        for metric in ["macro_f1",*(name+"_argmax_recall" for name in TARGETS[dataset])]:
            group=[row["S_minus_R"] for row in paired if (row["dataset"],row["metric"],row["scope"])==(dataset,metric,"pooled")]
            content.append(f"- D{dataset} {metric}: "+", ".join(f"{delta:+.4f}" for delta in group))
    content+=["","## Fixed inner selections","",
              *[f"- D{row['dataset']} outer {row['outer']} / inner {row['inner']}: LR {row['lr']} × {row['epochs']} epochs, "
                f"mean inner macro-F1 {row['mean_inner_macro_f1']:.4f}." for row in chosen],
              "","## Fold checks","",
              "Entries are mean across seeds for training loss at the fitted final epoch, predicted fractions and argmax recall. Reuse keeps the reference trace exactly.",""]
    for dataset,scopes in (("0",("2","5")),("2",("2","3"))):
        for scope in scopes:
            baseline=[row for row in tables["per_class"] if (row["dataset"],row["scope"],row["procedure"],row["seed"])==(dataset,scope,"R",42)]
            content.append(f"- D{dataset} fold {scope}, true counts: "+", ".join(f"{row['label']} {row['support']}" for row in baseline)+".")
            for procedure in ("R","S"):
                source=[row for row in tables["per_class"] if (row["dataset"],row["scope"],row["procedure"])==(dataset,scope,procedure)]
                target_pieces=[]
                for label in CLASSES[dataset]:
                    class_rows=[row for row in source if row["label"]==label]
                    fraction=np.mean([row["predicted_fraction"] for row in class_rows])
                    if label in TARGETS[dataset]:
                        recall=[row["recall"] for row in class_rows]
                        target_pieces.append(f"{label}: predicted {fraction:.1%}, recall seeds "+"/".join(f"{value:.3f}" for value in recall))
                    else:
                        target_pieces.append(f"{label}: predicted {fraction:.1%}")
                for seed in task.SEEDS:
                    assert any(row["seed"]==seed for row in source)
                pick=next(row for row in chosen if (row["dataset"],str(row["outer"]))==(dataset,scope))
                trace="R" if procedure=="R" or (pick["lr"],pick["epochs"])==task.REF else "S"
                train_end=[row["loss"] for row in loss if (row["dataset"],str(row["outer"]),row["role"])==(dataset,scope,trace)
                           and row["epoch"]==row["final_epoch"]]
                content.append(f"  - {procedure}: "+"; ".join(target_pieces)+f"; mean final training loss {np.mean(train_end):.3f}.")
    content+=["","## Desktop resources and limits","",
               *[f"- Dataset {dataset}: {value['trainable_parameters']:,} trainable parameters, {value['conv_linear_macs']:,} Conv+Linear MACs / input."
                 for dataset,value in hardware.items()],
               "- New-run elapsed totals by stage: "+", ".join(f"{stage} {seconds/60:.2f} min" for stage,seconds in finished["cumulative_run_seconds"].items())+".",
               "- A multiply paired with its accumulate counts as one MAC. Pooling, BN, activations, bias addition, softmax and input transforms are excluded. Reported desktop run timings include fitting and the scheduled validation/evaluation; no Raspberry Pi 4 speed, RAM or real-time claims.",
               "- Both conflicting D2 IDs 3915/7027 remained in the same fold, with labels unchanged. Exact hashes and filename groups cannot establish physical independence. Other labels do not establish absence of a physical hotspot.",
               "- R is fixed at 15 epochs and LR 0.001. S compares four candidates on one fixed inner holdout per outer fold, using mean inner macro-F1 across seeds. This is not full nested inner cross-validation. Refits use all four permitted outer training folds; selections are frozen before new outer evaluation.",
               "- Accuracy and class metrics use argmax. Binary analyses explicitly state negative-set denominators (healthy only or all other dataset labels); the fixed alternate decision uses summed target probability ≥0.5 without renormalization. Zero denominators yield zero; AP uses the tied-score precision step area.",
               "- Variability estimates are descriptive sample SDs. Outer training sets overlap; variation does not establish a cause, significance or general superiority. Seeds are paired and predictions are never pooled as independent images. No post-hoc winner or final model was selected.",""]
    (OUT/"REPORT.md").write_text("\n".join(content),encoding="utf-8")


def pack(name,files):
    path=OUT/f"TASK_008_{name}.zip"
    members=sorted({file.relative_to(OUT).as_posix() for file in files})
    require(len(members)==len(files) and members and not any(member.endswith((".pt",".pth",".pyc")) for member in members),"Invalid archive membership")
    with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for member in members:
            archive.write(OUT/member,member)
    with ZipFile(path) as archive:
        require(archive.testzip() is None and archive.namelist()==members,"Archive validation failed")
    return dict(path=str(path),bytes=path.stat().st_size,sha256=task.sha(path),members=len(members))


def main():
    for folder in (METRICS,PRED,FIGURES):
        folder.mkdir(exist_ok=True)
    oof,loss,runinfo,selection,evidence,counts,finished=collect()
    tables=analyze(oof)
    grids,stability,paired=summarize_grids(tables)
    resource=hardware()
    task.atomic_json(OUT/"hardware.json",resource)
    for dataset,records in oof.items():
        write(PRED/f"dataset_{dataset}_oof.csv",records)
    conflict=[{key:row[key] for key in ("image_id","fold","seed","procedure","original_label","true_class","predicted_class")}
              for row in oof["2"] if row["image_id"] in ("3915","7027")]
    require(len(conflict)==12 and all(row["fold"]=="2" for row in conflict),"Conflicting labels no longer grouped")
    metrics=dict(**tables,training_loss=loss,run_details=runinfo,selection=selection,fold_seed_grids=grids,
                 stability_summary=stability,paired_deltas=paired,conflicting_duplicate_outcomes=conflict)
    for name,records in metrics.items():
        write(METRICS/f"{name}.csv",records)
    figures(grids,tables,loss)
    pngs=sorted(FIGURES.glob("*.png"))
    require(len(pngs)==11,"Missing figures")
    for png in pngs:
        with Image.open(png) as image:
            image.load()
    markdown(stability,paired,selection,finished,resource,tables,loss)
    reports=[OUT/name for name in ("REPORT.md","README.md","run.ps1","stability.py","summarize.py","protocol.json","checks.json",
                                    "smoke.json","selection.json","selection_hash.json","environment.json","split_counts.csv","finished.json","hardware.json")]
    reports.extend(sorted(METRICS.glob("*.csv")))
    reports.extend(sorted(OUT.glob("console-*.log")))
    reports.extend(evidence)
    archives=[pack("REPORTS",reports),pack("PREDICTIONS",sorted(PRED.glob("*.csv"))),pack("FIGURES",pngs)]
    task.atomic_json(OUT/"archive_checksums.json",archives)
    print(json.dumps(dict(archives=archives,finished=finished,stability=stability),indent=2))


if __name__=="__main__":
    main()
