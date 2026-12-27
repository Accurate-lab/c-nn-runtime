"""PyTorch reference for the second dataset (Fashion-MNIST), same CNN recipe."""
import argparse, csv, json, sys, time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"cnn-pycharm-baseline"))
from main import MnistCNN, load_mnist

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data-dir",type=Path,default=ROOT/"data/FASHION_MNIST/raw");ap.add_argument("--out",type=Path,required=True);ap.add_argument("--epochs",type=int,default=15);a=ap.parse_args()
    torch.set_num_threads(8);torch.manual_seed(42)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    xall,yall,xt,yt=load_mnist(a.data_dir)
    x,y=xall[:54000].contiguous(),yall[:54000].contiguous();xv,yv=xall[54000:60000].contiguous(),yall[54000:60000].contiguous()
    train=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(42))
    model=MnistCNN(dropout=.5);opt=torch.optim.Adam(model.parameters(),lr=.001,eps=1e-7);criterion=torch.nn.CrossEntropyLoss()
    history=[];start=time.perf_counter()
    for ep in range(1,a.epochs+1):
        st=time.perf_counter();model.train();loss_sum=0.0;correct=0
        for xb,yb in train:
            opt.zero_grad(set_to_none=True);log=model(xb);loss=criterion(log,yb);loss.backward();opt.step();loss_sum+=float(loss)*len(yb);correct+=int((log.argmax(1)==yb).sum())
        trsec=time.perf_counter()-st;model.eval();vl=0.0;vc=0
        with torch.no_grad():
            for xb,yb in torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xv,yv),batch_size=512):
                log=model(xb);vl+=float(criterion(log,yb))*len(yb);vc+=int((log.argmax(1)==yb).sum())
        row={"epoch":ep,"train_loss":loss_sum/len(y),"train_accuracy":correct/len(y),"val_loss":vl/len(yv),"val_accuracy":vc/len(yv),"seconds":time.perf_counter()-st,"elapsed":time.perf_counter()-start};history.append(row)
        print(f"EPOCH_DONE {ep} train_loss={row['train_loss']:.6g} train_acc={row['train_accuracy']*100:.4g}% val_loss={row['val_loss']:.6g} val_acc={row['val_accuracy']*100:.4g}% total_elapsed={row['elapsed']:.3f}s",flush=True)
    model.eval();tl=0.0;tc=0
    with torch.no_grad():
        for xb,yb in torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt,yt),batch_size=512):
            log=model(xb);tl+=float(criterion(log,yb))*len(yb);tc+=int((log.argmax(1)==yb).sum())
    total=time.perf_counter()-start
    with (out/"history.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    result={"framework":"PyTorch "+torch.__version__,"threads":8,"dataset":"Fashion-MNIST","seed":42,"params":sum(p.numel() for p in model.parameters()),"epochs":a.epochs,"official_test_correct":tc,"official_test_total":len(yt),"official_test_accuracy_percent":100*tc/len(yt),"official_test_loss":tl/len(yt),"seconds":total}
    (out/"result.json").write_text(json.dumps(result,indent=2));print("COMPLETED "+json.dumps(result),flush=True);torch.save(model.state_dict(),out/"final_state_dict.pt")
if __name__=="__main__":main()
