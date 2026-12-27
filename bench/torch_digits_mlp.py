"""PyTorch reference for the separate digits-MLP experiment (not the MNIST CNN)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

def load(path):
    a=np.loadtxt(path,delimiter=",",dtype=np.float32);return a[:,0].astype(np.int64),a[:,1:].copy()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data-dir",type=Path,default=Path("bench/data"));ap.add_argument("--epochs",type=int,default=300);ap.add_argument("--lr",type=float,default=.003);ap.add_argument("--threads",type=int,default=1);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(0)
    ytr,Xtr=load(a.data_dir/"digits_train.csv");yte,Xte=load(a.data_dir/"digits_test.csv")
    x=torch.from_numpy(Xtr);y=torch.from_numpy(ytr);xt=torch.from_numpy(Xte);yt=torch.from_numpy(yte)
    m=torch.nn.Sequential(torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,10))
    def put(layer,wname,bname):
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(np.fromfile(a.data_dir/wname,np.float32).reshape(layer.weight.shape)))
            layer.bias.copy_(torch.from_numpy(np.fromfile(a.data_dir/bname,np.float32)))
    put(m[0],"digits_W1.bin","digits_b1.bin");put(m[2],"digits_W2.bin","digits_b2.bin")
    opt=torch.optim.Adam(m.parameters(),lr=a.lr,betas=(.9,.999),eps=1e-7)
    last=0.0;t=time.perf_counter()
    for _ in range(a.epochs):
        opt.zero_grad(set_to_none=True);out=m(x);loss=torch.nn.functional.cross_entropy(out,y);loss.backward();opt.step();last=float(loss.detach())
    seconds=time.perf_counter()-t
    with torch.no_grad():
        def ev(xx,yy):
            log=m(xx);return int((log.argmax(1)==yy).sum()),float(torch.nn.functional.cross_entropy(log,yy))
        tra,trl=ev(x,y);tea,tel=ev(xt,yt)
    result={"framework":"PyTorch "+torch.__version__,"threads":torch.get_num_threads(),"params":sum(p.numel() for p in m.parameters()),"train":len(ytr),"test":len(yte),"epochs":a.epochs,"lr":a.lr,"seconds":seconds,"train_correct":tra,"train_accuracy_percent":100*tra/len(ytr),"test_correct":tea,"test_accuracy_percent":100*tea/len(yte),"test_loss":tel,"last_train_loss":last}
    print("DIGITS_MLP_TORCH",json.dumps(result));a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
if __name__=="__main__":main()
