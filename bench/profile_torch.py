"""PyTorch reference component timings for one batch=128 training step.

Forward-layer, backward-total and Adam times use perf_counter_ns wall time
(warmup + median). Backward leaf-operator breakdown comes from torch.profiler
self CPU time, accumulated over repeats. Requires the PyTorch comparison venv.
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT.parent / "cnn-pycharm-baseline"

def med_ms(samples): return statistics.median(samples) / 1.0e6
def ns(): return time.perf_counter_ns()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--repeats",type=int,default=20); ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(); torch.set_num_threads(8)
    sys.path.insert(0,str(BASELINE)); from main import MnistCNN
    ckpt=torch.load(BASELINE/"artifacts/model_final.pt",map_location="cpu",weights_only=True)
    model=MnistCNN(dropout=0.5); model.load_state_dict(ckpt["state_dict"]); model.train()
    opt=torch.optim.Adam(model.parameters(),lr=0.001,betas=(0.9,0.999),eps=1e-7,weight_decay=0)
    torch.manual_seed(123); x=torch.rand(128,1,28,28); y=torch.randint(0,10,(128,))
    names=["zero_grad","conv1_fwd","relu1_fwd","pool1_fwd","conv2_fwd","relu2_fwd","pool2_fwd","flatten_fwd","dropout_fwd","fc_fwd","loss","backward_total","adam_step","step_total"]
    times={n:[] for n in names}
    for it in range(3+args.repeats):
        t=ns(); opt.zero_grad(set_to_none=True); z=ns()-t
        t0=ns(); t1=ns(); h1=model.conv1(x); t2=ns(); a1=torch.relu(h1); t3=ns(); p1=model.pool(a1); t4=ns()
        h2=model.conv2(p1); t5=ns(); a2=torch.relu(h2); t6=ns(); p2=model.pool(a2); t7=ns(); flat=torch.flatten(p2,1); t8=ns()
        dropped=model.dropout(flat); t9=ns(); logits=model.fc(dropped); t10=ns(); loss=F.cross_entropy(logits,y); t11=ns()
        loss.backward(); t12=ns(); opt.step(); t13=ns()
        if it>=3:
            vals=[z,t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t7-t6,t8-t7,t9-t8,t10-t9,t11-t10,t12-t11,t13-t12,t13-t0]
            for n,v in zip(names,vals): times[n].append(v)
    summary={n:med_ms(times[n]) for n in names}
    # Profiler: accumulate leaf CPU time over repeats. Forward and backward both run.
    for _ in range(2):
        opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x),y); loss.backward()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
        for _ in range(args.repeats):
            opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x),y); loss.backward()
    events=[]
    for e in prof.key_averages(group_by_input_shape=True):
        shapes=[list(s) if isinstance(s,(tuple,list,torch.Size)) else s for s in (e.input_shapes or [])]
        events.append({"key":e.key,"self_cpu_us":e.self_cpu_time_total,"cpu_us":e.device_time_total,"calls":e.count,"shapes":shapes})
    # Save full profile rows so the aggregation is auditable.
    prof_path=args.out.with_suffix(".profiler.json")
    prof_path.write_text(json.dumps(events,indent=2),encoding="utf-8")
    print("PYTORCH forward/inner-step wall timings (median ms):")
    for n in names: print(f"{n}: {summary[n]:.4f} ms")
    print("PROFILER backward leaf self CPU us avg per step:")
    for e in events:
        k=e["key"]
        if "Backward" in k or "backward" in k or k in ("aten::mm","aten::sum","aten::t","aten::mul","aten::div_","aten::zeros_like","aten::empty_like"):
            print(f"{k} avg_us={e['self_cpu_us']/args.repeats:.2f} calls={e['calls']} shapes={e['shapes'][:2]}")
    args.out.write_text(json.dumps({"torch":torch.__version__,"threads":torch.get_num_threads(),"batch":128,"repeats":args.repeats,"wall_ms":summary,"profiler_events":events},indent=2),encoding="utf-8")
if __name__=="__main__": main()
