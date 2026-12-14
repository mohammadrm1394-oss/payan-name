"""Fixed CPU CNN experiment; see preflight.py for data isolation."""
import csv
import hashlib
import json
import math
import os
import random
import subprocess
from collections import Counter
from importlib.metadata import version
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from preflight import OUT, ROOT, decode_check, freeze, image_and_representations, luma, require, rows, save

CLASSES = {"0": ("Healthy", "HotCell", "OtherFault"), "2": ("Healthy", "CellFamily", "HotSpotFamily", "OtherAnomaly")}
CONFIG = dict(seed=42, device="cpu", threads=8, interop=1, workers=0, batch=64,
              epochs=15, adamw_lr=.001, weight_decay=.0001, convolution_widths=[16,32,64,128],
              kernel=3, stride=1, padding=1, bias=False, max_pool_after=[1,2,3],
              dropout=.2, adaptive_average_pool=[1,1], class_weights="sqrt(N/(K*n)), mean normalized",
              d0_input="gray_raw/255, bilinear fit to 64x64 and centered edge padding", d2_input="gray_raw/255, native H40 W24",
              use_augmentation=False, seed_reset="each fold", channels_last=True,
              class_order=CLASSES, smoke_batches=16, time_limit_seconds=10800)


def initialize():
    seed = CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def system_environment():
    code = """
$cpu=Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name
$os=Get-CimInstance Win32_OperatingSystem
[ordered]@{cpu=$cpu;total_memory_kib=$os.TotalVisibleMemorySize;available_memory_kib=$os.FreePhysicalMemory} | ConvertTo-Json -Compress
"""
    response = subprocess.check_output(["powershell","-NoProfile","-Command",code], text=True)
    environment = json.loads(response)
    require(environment["available_memory_kib"] * 1024 > 4 * 1024**3, "Less than 4 GiB available; stop before training.")
    require(torch.version.cuda is None, "Expected a CPU-only build of PyTorch.")
    environment.update(python=version("pip"), numpy=np.__version__, pillow=version("pillow"),
                       torch=torch.__version__, python_runtime=os.sys.version, executable=os.sys.executable,
                       intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads(), workers=0)
    environment["pip"] = environment.pop("python")
    return environment


def network(dataset):
    layers, previous = [], 1
    for index, width in enumerate(CONFIG["convolution_widths"], 1):
        layers.extend((nn.Conv2d(previous,width,3,stride=1,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU()))
        if index <= 3:
            layers.append(nn.MaxPool2d(2))
        previous = width
    layers.extend((nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(CONFIG["dropout"]),
                   nn.Linear(previous,len(CLASSES[dataset]))))
    return nn.Sequential(*layers).to(memory_format=torch.channels_last)


def model_input(dataset, row):
    content = (ROOT / row["path"]).read_bytes()
    raw = image_and_representations(int(dataset), content)
    gray = ((luma(raw) if dataset == "0" else raw) / 255).astype(np.float32)
    if dataset == "0":
        height,width = gray.shape
        scale = 64 / max(height,width)
        target_h,target_w = max(1, round(height*scale)),max(1, round(width*scale))
        gray = np.asarray(Image.fromarray(gray).resize((target_w,target_h),Image.Resampling.BILINEAR))
        top,left = (64-target_h)//2,(64-target_w)//2
        gray = np.pad(gray, ((top,64-target_h-top),(left,64-target_w-left)), mode="edge")
    else:
        require(gray.shape==(40,24), f"Unexpected D2 input shape: {gray.shape}")
    require(np.isfinite(gray).all() and (gray.min() >= 0) and (gray.max() <= 1+1e-6), "Invalid input")
    return gray


def cache(dataset, members):
    shape = (64,64) if dataset == "0" else (40,24)
    inputs = np.empty((len(members),1,*shape), dtype=np.float32)
    labels = np.empty(len(members), dtype=np.int64)
    for index, (_, row) in enumerate(members):
        inputs[index,0] = model_input(dataset,row)
        labels[index] = CLASSES[dataset].index(row["mapped_label"])
    return torch.from_numpy(inputs), torch.from_numpy(labels)


def weights(labels, dataset):
    count = torch.bincount(labels, minlength=len(CLASSES[dataset]))
    require(bool(torch.all(count>0)), "Missing training-fold class")
    scale = torch.sqrt(len(labels)/(len(count)*count.float()))
    return scale/scale.mean(), count


def loader(inputs, labels, train):
    return DataLoader(TensorDataset(inputs,labels),batch_size=CONFIG["batch"],shuffle=train,num_workers=0,
                      generator=torch.Generator().manual_seed(CONFIG["seed"]))


def step(model, data, target, optimizer, loss_fn, validate=False):
    optimizer.zero_grad(set_to_none=True)
    logits = model(data.to(memory_format=torch.channels_last))
    loss = loss_fn(logits,target)
    require(bool(torch.isfinite(loss)), "Nonfinite training loss")
    loss.backward()
    if validate:
        require(tuple(logits.shape)==(len(target), model[-1].out_features), "Bad logits shape")
        require(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in model.parameters()),
                "Nonfinite or missing gradients")
    optimizer.step()
    return loss.detach()


def components(dataset, training_labels):
    initialize()
    model = network(dataset)
    scales, counts = weights(training_labels,dataset)
    optimizer = torch.optim.AdamW(model.parameters(),lr=CONFIG["adamw_lr"],weight_decay=CONFIG["weight_decay"])
    return model, optimizer, nn.CrossEntropyLoss(weight=scales), scales, counts


def smoke(merged, audit, experiment_hash):
    timing = {}
    for dataset in CLASSES:
        selection = [(key,row) for key,row in merged.items() if key[0]==dataset and row["fold"]!="1"]
        generator = np.random.default_rng(CONFIG["seed"])
        sampled = generator.choice(len(selection), size=min(len(selection),CONFIG["smoke_batches"]*CONFIG["batch"]), replace=False)
        data, targets = cache(dataset,[selection[index] for index in sampled])
        full_labels = torch.tensor([CLASSES[dataset].index(row["mapped_label"]) for _,row in selection])
        model, optimizer, loss_fn, _, _ = components(dataset,full_labels)
        durations, losses = [], []
        for index, (batch, label) in enumerate(loader(data,targets,True)):
            start = perf_counter()
            loss = step(model,batch,label,optimizer,loss_fn,validate=index in (0,2))
            durations.append(perf_counter()-start)
            losses.append(float(loss))
        typical = float(np.mean(durations[3:]))
        steps = CONFIG["epochs"]*sum(math.ceil((sum(item["n"] for item in audit["counts"][dataset].values())-fold["n"])/CONFIG["batch"])
                                    for fold in audit["counts"][dataset].values())
        timing[dataset] = dict(input_shape=list(data.shape[1:]), losses=losses, seconds_by_batch=durations,
                               mean_steady_batch_seconds=typical, total_training_steps=steps,
                               estimated_seconds=typical*steps*1.25)
        print(f"D{dataset} smoke passed: {typical:.3f} seconds/batch, {typical*steps*1.25/60:.1f} min with margin",flush=True)
    initialize()
    estimated = sum(row["estimated_seconds"] for row in timing.values())+60
    save("smoke.json",dict(experiment_hash=experiment_hash, by_dataset=timing, estimate_seconds=estimated,
                          passed_runtime_gate=estimated <= CONFIG["time_limit_seconds"]))
    require(estimated <= CONFIG["time_limit_seconds"], f"Runtime estimate {estimated/3600:.2f} h exceeds 3 h; stop before training.")


def infer_cost(model, sample):
    durations = []
    with torch.inference_mode():
        sample = sample.to(memory_format=torch.channels_last)
        for _ in range(20):
            model(sample)
        for _ in range(200):
            start = perf_counter()
            model(sample)
            durations.append((perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(durations)),p95_ms=float(np.percentile(durations,95)),warmup=20,calls=200)


def run_fold(dataset, fold, inputs, labels, members, experiment_hash):
    folder = OUT/"runs"/f"dataset_{dataset}"/f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder/"complete.json"
    if complete.exists():
        previous = json.loads(complete.read_text(encoding="utf-8"))
        require(previous["experiment_hash"]==experiment_hash and
                all(sha(folder/name)==value for name,value in previous["sha256"].items()), f"Invalid resume files: {folder}")
        print(f"D{dataset} fold {fold}: verified existing completion",flush=True)
        return
    fitting = [index for index, (_,row) in enumerate(members) if row["fold"]!=str(fold)]
    held = [index for index, (_,row) in enumerate(members) if row["fold"]==str(fold)]
    model, optimizer, loss_fn, scales, counts = components(dataset,labels[fitting])
    batches = loader(inputs[fitting],labels[fitting],True)
    log = []
    atomic_json(folder/"progress.json",dict(experiment_hash=experiment_hash,status="training",completed_epochs=0))
    start = perf_counter()
    log_path = folder/"loss.csv"
    for epoch in range(1,CONFIG["epochs"]+1):
        epoch_start = perf_counter()
        loss_sum, weight_sum, samples = 0.,0.,0
        for batch, target in batches:
            value = step(model,batch,target,optimizer,loss_fn)
            weight = float(scales[target].sum())
            loss_sum += float(value)*weight
            weight_sum += weight
            samples += len(target)
        require(samples==len(fitting), "Missing training rows")
        log.append(dict(dataset=dataset,fold=fold,epoch=epoch,weighted_training_loss=loss_sum/weight_sum,
                        samples=samples,seconds=perf_counter()-epoch_start))
        write_csv(log_path,log)
        atomic_json(folder/"progress.json",dict(experiment_hash=experiment_hash,status="training",completed_epochs=epoch))
        if epoch in (1,5,10,15):
            print(f"D{dataset} fold {fold} epoch {epoch}/15: loss {loss_sum/weight_sum:.4f}",flush=True)
    elapsed = perf_counter()-start
    weight_path=folder/"final_state.pt"
    torch.save(model.state_dict(),weight_path)
    model.eval()
    predictions = []
    offset = 0
    with torch.inference_mode():
        for batch,target in loader(inputs[held],labels[held],False):
            probs = model(batch.to(memory_format=torch.channels_last)).softmax(1).numpy()
            require(np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-6,rtol=0), "Invalid probability output")
            for idx, distribution in enumerate(probs):
                (_,image_id), item = members[held[offset+idx]]
                truth = CLASSES[dataset][int(target[idx])]
                require(truth==item["mapped_label"], "Held labels and ordered batches mismatch")
                predictions.append(dict(dataset=dataset,image_id=image_id,fold=fold,cv_group=item["cv_group"],
                                        original_label=item["label"],mapped_label=truth,true_class=truth,
                                        predicted_class=CLASSES[dataset][int(distribution.argmax())],
                                        **{f"p_{key}":float(prob) for key,prob in zip(CLASSES[dataset],distribution)}))
            offset += len(target)
    require(offset==len(held) and len(predictions)==len(held), "Held fold count mismatch")
    prediction_path = folder/"oof.csv"
    write_csv(prediction_path,predictions)
    performance = infer_cost(model,inputs[held[:1]]) if fold==5 else None
    payload = dict(experiment_hash=experiment_hash,trainable_parameters=sum(value.numel() for value in model.parameters()),
                   state_dict_bytes=weight_path.stat().st_size, training_seconds=elapsed,
                   n_training=len(fitting),n_held=len(held),
                   class_weights=dict(zip(CLASSES[dataset],scales.tolist())),
                   training_counts=dict(zip(CLASSES[dataset],counts.tolist())), inference=performance,
                   sha256={path.name:sha(path) for path in (weight_path,prediction_path,log_path)})
    atomic_json(complete,payload)
    atomic_json(folder/"progress.json",dict(experiment_hash=experiment_hash,status="completed",completed_epochs=15))
    print(f"D{dataset} fold {fold}: completed in {elapsed:.1f}s",flush=True)


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(CONFIG["interop"])
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    env = system_environment()
    save("environment.json",env)
    merged, features, audit = freeze()
    prior = json.loads((OUT/"preflight.json").read_text(encoding="utf-8"))
    require(prior["input_sha256"]==audit["input_sha256"],"TASK-006 inputs changed since preflight")
    experiment_hash = digest(dict(config=CONFIG,inputs=audit["input_sha256"],script=sha(OUT/"train.py"),
                                  preflight=sha(OUT/"preflight.py"),torch=env["torch"],numpy=env["numpy"],pillow=env["pillow"]))
    save("config.json",dict(experiment_hash=experiment_hash, fixed=CONFIG, input_sha256=audit["input_sha256"]))
    smoke(merged,audit,experiment_hash)
    if "--smoke-only" in os.sys.argv:
        return
    for dataset in CLASSES:
        members = [(key,row) for key,row in merged.items() if key[0]==dataset]
        inputs, labels = cache(dataset,members)
        for fold in range(1,6):
            run_fold(dataset,fold,inputs,labels,members,experiment_hash)
        del inputs, labels
    save("elapsed.json",dict(this_execution_seconds=perf_counter()-started, experiment_hash=experiment_hash))


if __name__ == "__main__":
    main()
