"""Run the fixed, paired stability protocol using read-only TASK-007 helpers."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
OLD = ROOT / "TASK_007_CPU_CNN"
sys.path.insert(0, str(OLD))

import ctypes
import json
import math
import random
import shutil
from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import preflight as prior_data
import train as prior_model
import report as prior_report

SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
LRS = (.001, .0003)
EPOCHS = (15, 30)
KIND = ("0", "2")
REF = (.001, 15)
CLASSES = prior_model.CLASSES
require = prior_data.require
rows = prior_data.rows
sha = prior_model.sha
digest = prior_model.digest
write_csv = prior_model.write_csv
read_json = prior_report.load_json
atomic_json = prior_model.atomic_json


def json_once(path, value):
    if path.exists():
        require(read_json(path) == value, f"Refusing to overwrite different frozen file: {path}")
    else:
        atomic_json(path, value)


def matrix_metrics(truth, pred, size):
    matrix = np.bincount(size * np.asarray(truth, dtype=int) + np.asarray(pred, dtype=int),
                         minlength=size**2).reshape(size, size)
    totals, assigned, tp = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    divide = lambda values, denominators: np.divide(values, denominators, where=denominators>0, out=np.zeros(size))
    recall = divide(tp, totals)
    scores = dict(accuracy=float(tp.sum()/matrix.sum()), balanced_accuracy=float(recall.mean()),
                  macro_f1=float(divide(2*tp, totals+assigned).mean()))
    return matrix, scores


def verify_prediction(row, dataset, item):
    classes = CLASSES[dataset]
    probs = np.array([float(row[f"p_{name}"]) for name in classes])
    require(row["dataset"] == dataset and row["fold"] == item["fold"] and row["cv_group"] == item["cv_group"]
            and row["original_label"] == item["label"] and row["true_class"] == row["mapped_label"] == item["mapped_label"]
            and np.isfinite(probs).all() and np.all((0<=probs)&(probs<=1))
            and abs(probs.sum()-1)<1e-6 and row["predicted_class"]==classes[probs.argmax()],
            f"Invalid prediction: D{dataset} / {row['image_id']}")


def verify_prior(merged):
    metric = prior_data.keyed(rows(OLD/"metrics/multiclass.csv"),("dataset","scope"),"prior multiclass")
    confusion = prior_data.keyed(rows(OLD/"metrics/confusion.csv"),("dataset","scope","true_class","predicted_class"),"prior confusion")
    old_outputs, old_matrices = {}, {}
    old_config = read_json(OLD/"config.json")
    for dataset in KIND:
        classes = CLASSES[dataset]
        prediction_file = OLD/"predictions"/f"dataset_{dataset}_oof.csv"
        predictions = list(rows(prediction_file))
        expected_order = [key for fold in FOLDS for key,item in merged.items() if key[0]==dataset and item["fold"]==str(fold)]
        require([(row["dataset"],row["image_id"]) for row in predictions] == expected_order, "Prior OOF ordering or coverage mismatch")
        for row in predictions:
            verify_prediction(row,dataset,merged[dataset,row["image_id"]])
        fold_files = []
        for fold in FOLDS:
            folder = OLD/"runs"/f"dataset_{dataset}"/f"fold_{fold}"
            record = read_json(folder/"complete.json")
            require(record["experiment_hash"] == old_config["experiment_hash"] and sha(folder/"oof.csv")==record["sha256"]["oof.csv"]
                    and sha(folder/"loss.csv")==record["sha256"]["loss.csv"], "Prior fold provenance mismatch")
            fold_files.extend(rows(folder/"oof.csv"))
        require(fold_files==predictions,"Prior per-fold predictions differ from assembled OOF")
        for scope in ("pooled",*map(str,FOLDS)):
            subset=[row for row in predictions if scope=="pooled" or row["fold"]==scope]
            actual=[classes.index(row["true_class"]) for row in subset]
            predicted=[classes.index(row["predicted_class"]) for row in subset]
            matrix, scores=matrix_metrics(actual,predicted,len(classes))
            require(int(metric[dataset,scope]["n"])==len(subset) and all(
                    abs(value-float(metric[dataset,scope][name]))<1e-12 for name,value in scores.items()),
                    f"Prior metrics discrepancy D{dataset} {scope}")
            require(all(int(confusion[dataset,scope,left,right]["count"])==matrix[i,j]
                        and abs(float(confusion[dataset,scope,left,right]["row_fraction"])-matrix[i,j]/matrix[i].sum())<1e-12
                        for i,left in enumerate(classes) for j,right in enumerate(classes)),f"Prior confusion discrepancy D{dataset} {scope}")
            if scope=="pooled":
                by_original=Counter((row["original_label"],row["predicted_class"]) for row in subset)
                labels=prior_data.D0 if dataset=="0" else prior_data.D2
                rebuilt=[[sum(by_original[original,right] for original in labels if labels[original]==left)
                          for right in classes] for left in classes]
                require(rebuilt==matrix.tolist(),"Original label matrix aggregation mismatch")
                old_matrices[dataset] = dict(class_order=list(classes),matrix=rebuilt,
                                            original_counts=[dict(original=label,predicted=pred,count=count)
                                                             for (label,pred),count in sorted(by_original.items())])
        old_outputs[dataset]=predictions
    return old_outputs, old_matrices


def inner_fold(outer):
    return 1+outer%5


def check_split(members, outer, inner=None):
    dataset = members[0][0][0]
    roles = {"fit": [], "outer": [], **({"inner":[]} if inner else {})}
    group_roles = {}
    for index, (_,item) in enumerate(members):
        fold=int(item["fold"])
        role="outer" if fold==outer else ("inner" if fold==inner else "fit")
        roles[role].append(index)
        for field in ("cv_group","source_key"):
            value=item.get(field)
            if value:
                require(group_roles.setdefault((field,value),role)==role,f"D{dataset} {outer}: {field} crosses roles")
    require(all({members[i][1]["mapped_label"] for i in indices}==set(CLASSES[dataset]) for indices in roles.values()),
            f"Missing class in split D{dataset} {outer}")
    return roles


def precheck():
    require(OUT.name=="TASK_008_CNN_STABILITY" and sys.executable.lower()==str(OLD/".venv/Scripts/python.exe").lower(),
            "Use the TASK-007 environment and run from assigned output directory")
    config=read_json(OLD/"config.json")
    old_env=read_json(OLD/"environment.json")
    reconstructed=prior_model.digest(dict(config=prior_model.CONFIG,inputs=config["input_sha256"],
        script=sha(OLD/"train.py"),preflight=sha(OLD/"preflight.py"),torch=old_env["torch"],numpy=old_env["numpy"],pillow=old_env["pillow"]))
    require(config["fixed"]==json.loads(json.dumps(prior_model.CONFIG)) and reconstructed==config["experiment_hash"],
            "Prior implementation or fixed config does not verify")
    torch.set_num_threads(prior_model.CONFIG["threads"])
    torch.set_num_interop_threads(prior_model.CONFIG["interop"])
    torch.use_deterministic_algorithms(True)
    environment=prior_model.system_environment()
    for name in ("torch","numpy","pillow","python_runtime","intraop","interop","workers"):
        require(environment[name]==old_env[name],f"Prior environment mismatch: {name}")
    available=shutil.disk_usage(OUT).free
    require(available>=1024**3,"Less than 1 GiB available on output drive; stop before training")
    merged, features, audit=prior_data.freeze()
    previous=read_json(OLD/"preflight.json")
    require(audit["input_sha256"]==config["input_sha256"]==previous["input_sha256"]
            and audit["counts"]==previous["counts"] and audit["label_conflict"]==previous["label_conflict"],
            "Frozen inputs or assignments do not match TASK-007")
    checked=prior_data.decode_check(merged,features)
    require(json.loads(json.dumps(checked))==previous["gray_raw_checks"],"Prior decode spot checks changed")
    old_outputs, matrices=verify_prior(merged)
    datasets = {dataset:[(key,item) for key,item in merged.items() if key[0]==dataset] for dataset in KIND}
    counts=[]
    for dataset, members in datasets.items():
        for outer in FOLDS:
            for layout,inner in (("inner_selection",inner_fold(outer)),("outer_refit",None)):
                roles=check_split(members,outer,inner)
                for role,indices in roles.items():
                    present=Counter(members[idx][1]["label"] for idx in indices)
                    for label,count in sorted(present.items()):
                        counts.append(dict(dataset=dataset,outer_fold=outer,inner_fold=inner or "",layout=layout,
                                           role=role,original_label=label,n=count))
    old_files=[OLD/name for name in ("README.md","config.json","preflight.py","train.py","report.py","preflight.json",
                                     "environment.json","metrics/multiclass.csv","metrics/confusion.csv")]
    for dataset in KIND:
        old_files.append(OLD/f"predictions/dataset_{dataset}_oof.csv")
        for fold in FOLDS:
            old_files.extend(OLD/f"runs/dataset_{dataset}/fold_{fold}/{name}" for name in ("loss.csv","oof.csv","complete.json"))
    provenance={path.relative_to(ROOT).as_posix():sha(path) for path in old_files}
    record=dict(design=dict(seeds=list(SEEDS),lrs=list(LRS),inner_checkpoints=list(EPOCHS),inner_fold="1+(outer_fold mod 5)",
                selection="highest mean inner macro-F1 over 3 seeds; within 1e-8 fewer epochs then LR 0.001",
                reference={"lr":REF[0],"epochs":REF[1],"reuse_seed_42":True},
                outer_reuse="Only when S matches R; reuse identical predictions",
                max_train_seconds=10800,minimum_available_ram_gib=4,minimum_free_disk_gib=1,
                inputs=prior_model.CONFIG,prior_exploration_informed_design=True),
                task006_sha256=audit["input_sha256"],task007_sha256=provenance,driver_sha256=sha(OUT/"stability.py"))
    record["protocol_sha256"]=digest(record)
    if not (OUT/"protocol.json").exists():
        require(not any((OUT/name).exists() for name in ("runs","selection.json","finished.json")), "Unexpected output state without protocol")
    json_once(OUT/"protocol.json",json.loads(json.dumps(record)))
    if not (OUT/"environment.json").exists():
        atomic_json(OUT/"environment.json",dict(**environment,free_disk_bytes=available))
    json_once(OUT/"checks.json",json.loads(json.dumps(dict(audit=audit,decode_verification=checked,
              prior_confusion_by_original=matrices,ordered_id_sha256={dataset:digest([key[1] for key,_ in members])
                                                                   for dataset,members in datasets.items()}))))
    if not (OUT/"split_counts.csv").exists():
        write_csv(OUT/"split_counts.csv",counts)
    require(list(rows(OUT/"split_counts.csv"))==[{k:str(v) for k,v in row.items()} for row in counts],"Split count file changed")
    print("Validated both datasets and prior OOF. D0 pooled matrix:",matrices["0"]["matrix"],flush=True)
    return datasets, old_outputs, record["protocol_sha256"]


def loader(inputs, targets, shuffle, seed):
    return DataLoader(TensorDataset(inputs,targets), batch_size=64, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def components(dataset, targets, seed, lr):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model=prior_model.network(dataset)
    weights, counts=prior_model.weights(targets,dataset)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=prior_model.CONFIG["weight_decay"])
    return model,optimizer,nn.CrossEntropyLoss(weight=weights),weights,counts


def assess(model, data, labels, seed):
    was_training=model.training
    model.eval()
    parts=[]
    with torch.inference_mode():
        for batch,_ in loader(data,labels,False,seed):
            logits=model(batch.to(memory_format=torch.channels_last))
            require(tuple(logits.shape)==(len(batch),model[-1].out_features),"Invalid evaluation logits shape")
            parts.append(logits.softmax(1).numpy())
    model.train(was_training)
    probabilities=np.concatenate(parts)
    require(np.isfinite(probabilities).all() and np.max(np.abs(probabilities.sum(1)-1))<1e-6,"Invalid softmax")
    matrix, metrics=matrix_metrics(labels.numpy(),probabilities.argmax(1),probabilities.shape[1])
    return probabilities,dict(**metrics,confusion=matrix.tolist())


def check_bn(model):
    require(all(bool(torch.isfinite(value).all()) for name,value in model.named_buffers()
                if "running_" in name),"Nonfinite BN running statistics")


def peak_ram():
    class Counters(ctypes.Structure):
        _fields_=[("size",ctypes.c_ulong),("faults",ctypes.c_ulong),
                  *((name,ctypes.c_size_t) for name in ("peak_working_set","current","peak_paged","paged",
                                                       "peak_nonpaged","nonpaged","pagefile","peak_pagefile"))]
    details=Counters()
    details.size=ctypes.sizeof(details)
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi=ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes=(ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong)
    return details.peak_working_set if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(details),details.size) else None


def smoke(datasets,protocol):
    timing={}
    for dataset,members in datasets.items():
        split=check_split(members,1,inner_fold(1))
        fitting=split["fit"]
        subset=np.random.default_rng(42).choice(fitting,size=1024,replace=False)
        image_start=perf_counter()
        data,targets=prior_model.cache(dataset,[members[idx] for idx in subset])
        decode_seconds=perf_counter()-image_start
        full_targets=torch.tensor([CLASSES[dataset].index(members[idx][1]["mapped_label"]) for idx in fitting])
        model,optimizer,loss,_,_=components(dataset,full_targets,42,.001)
        durations=[]
        for index,(batch,labels) in enumerate(loader(data,targets,True,42)):
            started=perf_counter()
            prior_model.step(model,batch,labels,optimizer,loss,validate=index in (0,2))
            check_bn(model)
            durations.append(perf_counter()-started)
        started=perf_counter()
        assess(model,data,targets,42)
        validation_batch=(perf_counter()-started)/math.ceil(len(targets)/64)
        train_batch=float(np.mean(durations[3:]))
        inner_train=outer_train=validation=0.
        for fold in FOLDS:
            partition=check_split(members,fold,inner_fold(fold))
            inner_train+=len(SEEDS)*len(LRS)*30*math.ceil(len(partition["fit"])/64)*train_batch
            validation+=(len(SEEDS)*len(LRS)*2*math.ceil(len(partition["inner"])/64)
                         +5*math.ceil(len(partition["outer"])/64))*validation_batch
            outer_train+=(2*15+3*30)*math.ceil((len(partition["fit"])+len(partition["inner"]))/64)*train_batch
        timing[dataset]=dict(training_batch_seconds=train_batch,validation_batch_seconds=validation_batch,
                             estimate_seconds=(inner_train+outer_train+validation+decode_seconds*len(members)/1024)*1.4,
                             shape=list(data.shape[1:]),smoke_training_batches=len(durations))
    estimate=sum(item["estimate_seconds"] for item in timing.values())+120
    peak=peak_ram()
    result=dict(protocol_sha256=protocol,datasets=timing,estimate_seconds=estimate,peak_working_set_bytes=peak,
                passed=estimate<=10800 and (peak is None or peak<4*1024**3))
    atomic_json(OUT/"smoke.json",result)
    require(result["passed"],f"Runtime or memory gate failed: {estimate/3600:.2f}h; smoke working set {peak}")
    print(f"Smoke checks passed. Conservative estimate: {estimate/60:.1f} minutes; peak working set {peak} bytes.",flush=True)


def run(dataset, outer, role, seed, lr, epochs, indices, data, targets, members, protocol, selection_sha=None):
    folder=OUT/"runs"/f"d{dataset}_fold{outer}"/f"{role}_{seed}_{lr}_{epochs}"
    folder.mkdir(parents=True,exist_ok=True)
    completion=folder/"complete.json"
    fit, held=indices["fit"], indices["inner" if role=="inner" else "outer"]
    key=dict(protocol_sha256=protocol,dataset=dataset,outer=outer,role=role,seed=seed,lr=lr,epochs=epochs,
             fit_id_sha256=digest([members[idx][0][1] for idx in fit]),held_id_sha256=digest([members[idx][0][1] for idx in held]),
             selection_sha256=selection_sha)
    if completion.exists():
        item=read_json(completion)
        require(item["key"]==key and all(sha(folder/name)==expected for name,expected in item["files"].items()),
                f"Resume verification failed {folder}")
        return item
    start=perf_counter()
    training_x,training_y=data[fit],targets[fit]
    held_x,held_y=data[held],targets[held]
    model,optimizer,loss_fn,weights,counts=components(dataset,training_y,seed,lr)
    batches=loader(training_x,training_y,True,seed)
    logs,inner_metrics=[],{}
    for epoch in range(1,epochs+1):
        epoch_start=perf_counter()
        total,weight_total=0.,0.
        for index,(batch,labels) in enumerate(batches):
            loss=prior_model.step(model,batch,labels,optimizer,loss_fn,validate=index==0)
            weight=float(weights[labels].sum())
            total+=float(loss)*weight
            weight_total+=weight
        check_bn(model)
        logs.append(dict(epoch=epoch,loss=total/weight_total,seconds=perf_counter()-epoch_start,bn_finite=True))
        if role=="inner" and epoch in EPOCHS:
            _,inner_metrics[str(epoch)]=assess(model,held_x,held_y,seed)
    files=["loss.csv"]
    write_csv(folder/files[0],logs)
    if role!="inner":
        probabilities,_=assess(model,held_x,held_y,seed)
        predictions=[]
        for idx, probs in zip(held,probabilities):
            (_,image_id), item=members[idx]
            classes=CLASSES[dataset]
            predictions.append(dict(dataset=dataset,image_id=image_id,fold=item["fold"],cv_group=item["cv_group"],
                original_label=item["label"],mapped_label=item["mapped_label"],true_class=item["mapped_label"],
                predicted_class=classes[probs.argmax()],**{f"p_{name}":float(prob) for name,prob in zip(classes,probs)}))
        write_csv(folder/"oof.csv",predictions)
        torch.save(model.state_dict(),folder/"final_state.pt")
        files.extend(("oof.csv","final_state.pt"))
    result=dict(key=key,inner_metrics=inner_metrics,fit_counts=dict(zip(CLASSES[dataset],counts.tolist())),
                weights=dict(zip(CLASSES[dataset],weights.tolist())),elapsed_seconds=perf_counter()-start,
                files={name:sha(folder/name) for name in files})
    atomic_json(completion,result)
    print(f"D{dataset} fold {outer} {role} seed {seed} LR {lr} {epochs} epochs: {result['elapsed_seconds']:.1f}s",flush=True)
    return result


def main():
    start=perf_counter()
    datasets, old_outputs,protocol=precheck()
    if "--preflight" in sys.argv:
        return
    smoke(datasets,protocol)
    candidates, chosen, cached, total_times=[],[],{},Counter()
    counts=Counter()
    for dataset,members in datasets.items():
        data,targets=prior_model.cache(dataset,members)
        cached[dataset]=(data,targets)
        for outer in FOLDS:
            split=check_split(members,outer,inner_fold(outer))
            options=[]
            fits={}
            for lr,seed in product(LRS,SEEDS):
                fits[lr,seed]=run(dataset,outer,"inner",seed,lr,30,split,data,targets,members,protocol)
                counts["inner"]+=1
                total_times["inner"]+=fits[lr,seed]["elapsed_seconds"]
            for lr,epoch in product(LRS,EPOCHS):
                f1s=[fits[lr,seed]["inner_metrics"][str(epoch)]["macro_f1"] for seed in SEEDS]
                row=dict(dataset=dataset,outer=outer,inner=inner_fold(outer),lr=lr,epochs=epoch,
                         macro_f1_by_seed=dict(zip(map(str,SEEDS),f1s)),mean_inner_macro_f1=float(np.mean(f1s)))
                options.append(row)
            best=max(row["mean_inner_macro_f1"] for row in options)
            winner=min((row for row in options if best-row["mean_inner_macro_f1"]<=1e-8),
                       key=lambda row:(row["epochs"],-row["lr"]))
            chosen.append(winner)
            candidates.extend(options)
    selection=dict(protocol_sha256=protocol,options=candidates,selected=chosen)
    json_once(OUT/"selection.json",selection)
    selection_sha=sha(OUT/"selection.json")
    json_once(OUT/"selection_hash.json",dict(sha256=selection_sha))
    print(f"All inner runs complete. Selections frozen: {selection_sha}",flush=True)
    for row in chosen:
        dataset,outer=row["dataset"],row["outer"]
        data,targets=cached[dataset]
        members=datasets[dataset]
        split=check_split(members,outer)
        for seed in SEEDS:
            if seed==42:
                counts["R_reused_TASK007"]+=1
            else:
                result=run(dataset,outer,"R",seed,*REF,split,data,targets,members,protocol,selection_sha)
                counts["R_refit"]+=1
                total_times["R_refit"]+=result["elapsed_seconds"]
            selected=row["lr"],row["epochs"]
            if selected==REF:
                counts["S_reused_R"]+=1
            else:
                result=run(dataset,outer,"S",seed,*selected,split,data,targets,members,protocol,selection_sha)
                counts["S_refit"]+=1
                total_times["S_refit"]+=result["elapsed_seconds"]
    atomic_json(OUT/"finished.json",dict(protocol_sha256=protocol,selection_sha256=selection_sha,completed_counts=dict(counts),
                cumulative_run_seconds=dict(total_times),this_invocation_seconds=perf_counter()-start,desktop_peak_working_set_bytes=peak_ram()))
    print("Completed fixed protocol:",dict(counts),flush=True)


if __name__=="__main__":
    main()
