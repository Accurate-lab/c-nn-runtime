/* From-scratch training of the MNIST CNN with the optimized C runtime.
   Architecture/recipe: 54000 train, 6000 validation, Adam lr=.001 eps=1e-7,
   batch=128, 15 epochs. The data-directory argument also accepts another IDX
   dataset with the same 28x28 shape and class count (e.g. Fashion-MNIST). */
#include "cnn/runtime.hpp"
#include "nn/nn_loss.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Images { uint32_t count=0; std::vector<uint8_t> data; };
struct Labels { uint32_t count=0; std::vector<uint8_t> data; };
static uint32_t be32(FILE* f){unsigned char b[4];if(std::fread(b,1,4,f)!=4)throw std::runtime_error("unexpected EOF");return((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|b[3];}
static Images load_images(const std::filesystem::path& p){FILE* f=std::fopen(p.string().c_str(),"rb");if(!f)throw std::runtime_error("cannot open "+p.string());try{if(be32(f)!=2051u)throw std::runtime_error("bad image magic");Images o;o.count=be32(f);uint32_t r=be32(f),c=be32(f);if(r!=28||c!=28)throw std::runtime_error("expected 28x28");o.data.resize((size_t)o.count*784);if(std::fread(o.data.data(),1,o.data.size(),f)!=o.data.size())throw std::runtime_error("truncated images");std::fclose(f);return o;}catch(...){std::fclose(f);throw;}}
static Labels load_labels(const std::filesystem::path& p){FILE* f=std::fopen(p.string().c_str(),"rb");if(!f)throw std::runtime_error("cannot open "+p.string());try{if(be32(f)!=2049u)throw std::runtime_error("bad label magic");Labels o;o.count=be32(f);o.data.resize(o.count);if(std::fread(o.data.data(),1,o.data.size(),f)!=o.data.size())throw std::runtime_error("truncated labels");std::fclose(f);return o;}catch(...){std::fclose(f);throw;}}
static nn_op_init_desc_t desc(uint32_t code,uint32_t seed,int nattrs,int a,int b,int c){nn_op_init_desc_t d{};d.op_code=code;d.seed=seed;d.nattrs=nattrs;d.attrs[0]=a;d.attrs[1]=b;d.attrs[2]=c;return d;}
static nn_tensor_t t2(std::vector<float>& v,int d0,int d1){return nn_tensor_make(v.data(),2,d0,d1,0,0);}
static nn_tensor_t t4(std::vector<float>& v,int d0,int d1,int d2,int d3){return nn_tensor_make(v.data(),4,d0,d1,d2,d3);}

int main(int argc,char** argv){
    std::filesystem::path registry="registry.json", data_dir="data/MNIST/raw", out_dir="build/artifacts/cnn_train";
    int epochs=15; double max_seconds=570.0;
    for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--registry"&&i+1<argc)registry=argv[++i];else if(a=="--data-dir"&&i+1<argc)data_dir=argv[++i];else if(a=="--out-dir"&&i+1<argc)out_dir=argv[++i];else if(a=="--epochs"&&i+1<argc)epochs=std::stoi(argv[++i]);else if(a=="--max-seconds"&&i+1<argc)max_seconds=std::stod(argv[++i]);else{std::cerr<<"usage: cnn_mnist_train [--registry FILE] [--data-dir DIR] [--out-dir DIR] [--epochs N] [--max-seconds S]\n";return 2;}}
    constexpr int B=128,IN_C=1,H=28,W=28,C1=32,H1=26,W1=26,P1C=32,P1H=13,P1W=13,C2=64,H2=11,W2=11,P2C=64,P2H=5,P2W=5,F=1600,K=10;
    try{
        Images tr=load_images(data_dir/"train-images.idx3-ubyte");Labels tl=load_labels(data_dir/"train-labels.idx1-ubyte");
        Images te=load_images(data_dir/"t10k-images.idx3-ubyte");Labels tel=load_labels(data_dir/"t10k-labels.idx1-ubyte");
        if(tr.count!=60000||tl.count!=60000||te.count!=10000||tel.count!=10000)throw std::runtime_error("unexpected counts");
        std::filesystem::create_directories(out_dir);
        cnn::Runtime rt(registry);
        const auto& conv=rt.op("conv2d");const auto& pool=rt.op("maxpool2d");const auto& relu=rt.op("relu");
        const auto& flat=rt.op("flatten");const auto& drop=rt.op("dropout");const auto& fc=rt.op("fc");
        uint32_t cc=(uint32_t)rt.find("conv2d"),pc=(uint32_t)rt.find("maxpool2d"),rc=(uint32_t)rt.find("relu"),fcod=(uint32_t)rt.find("flatten"),dc=(uint32_t)rt.find("dropout"),linc=(uint32_t)rt.find("fc");
        cnn::Graph g(12,rt);
        std::vector<float> x((size_t)B*H*W),h1((size_t)B*C1*H1*W1),a1(h1.size()),p1((size_t)B*P1C*P1H*P1W);
        std::vector<float> h2((size_t)B*C2*H2*W2),a2(h2.size()),p2((size_t)B*P2C*P2H*P2W),fl((size_t)B*F),dr(fl.size()),logits((size_t)B*K),grad((size_t)B*K);
        nn_tensor_t tx=t4(x,B,IN_C,H,W),th1=t4(h1,B,C1,H1,W1),ta1=t4(a1,B,C1,H1,W1),tp1=t4(p1,B,P1C,P1H,P1W);
        nn_tensor_t th2=t4(h2,B,C2,H2,W2),ta2=t4(a2,B,C2,H2,W2),tp2=t4(p2,B,P2C,P2H,P2W),tfl=t2(fl,B,F),tdr=t2(dr,B,F),tlogits=t2(logits,B,K),tgrad=t2(grad,B,K);
        auto d_c1=desc(cc,101,3,1,32,3),d_c2=desc(cc,202,3,32,64,3),d_p1=desc(pc,0,1,2,0,0),d_p2=desc(pc,0,1,2,0,0);
        auto d_r1=desc(rc,0,0,0,0,0),d_r2=desc(rc,0,0,0,0,0),d_f=desc(fcod,0,0,0,0,0),d_d=desc(dc,777,0,0,0,0),d_l=desc(linc,303,2,F,K,0);
        void *c1=nullptr,*r1=nullptr,*pc1=nullptr,*c2=nullptr,*r2=nullptr,*pc2=nullptr,*lf=nullptr,*ld=nullptr,*ll=nullptr;
        cnn::check(conv.init(&c1,&d_c1),"conv1 init");cnn::check(relu.init(&r1,&d_r1),"relu1 init");cnn::check(pool.init(&pc1,&d_p1),"pool1 init");
        cnn::check(conv.init(&c2,&d_c2),"conv2 init");cnn::check(relu.init(&r2,&d_r2),"relu2 init");cnn::check(pool.init(&pc2,&d_p2),"pool2 init");
        cnn::check(flat.init(&lf,&d_f),"flatten init");cnn::check(drop.init(&ld,&d_d),"dropout init");cnn::check(fc.init(&ll,&d_l),"fc init");
        cnn::check(conv.forward(c1,&tx,&th1,g.native()),"conv1 fwd");cnn::check(relu.forward(r1,&th1,&ta1,g.native()),"relu1 fwd");cnn::check(pool.forward(pc1,&ta1,&tp1,g.native()),"pool1 fwd");
        cnn::check(conv.forward(c2,&tp1,&th2,g.native()),"conv2 fwd");cnn::check(relu.forward(r2,&th2,&ta2,g.native()),"relu2 fwd");cnn::check(pool.forward(pc2,&ta2,&tp2,g.native()),"pool2 fwd");
        cnn::check(flat.forward(lf,&tp2,&tfl,g.native()),"flatten fwd");cnn::check(drop.forward(ld,&tfl,&tdr,g.native()),"dropout fwd");cnn::check(fc.forward(ll,&tdr,&tlogits,g.native()),"fc fwd");
        g.freeze();g.training(true);
        cnn::Adam adam(g,0.001f,0.9f,0.999f,1e-7f);
        std::cout<<"CNN TRAIN (optimized Conv2d: im2col+OpenMP) nodes="<<g.node_count()<<" params=34826 batch="<<B<<" epochs="<<epochs<<" max_seconds="<<max_seconds<<"\n"<<std::endl;
        std::ofstream csv(out_dir/"history.csv");csv<<"epoch,train_loss,train_accuracy,val_loss,val_accuracy,seconds\n";
        auto program_start=std::chrono::steady_clock::now();
        auto check_deadline=[&](){double e=std::chrono::duration<double>(std::chrono::steady_clock::now()-program_start).count();return e;};
        auto eval_set=[&](const Images& ims,const Labels& lbs,int start,int count,double& out_loss,int& out_correct){
            g.training(false);double ls=0;int cor=0;
            for(int off=0;off<count;off+=B){int real=std::min(B,count-off);std::fill(x.begin(),x.end(),0.0f);std::vector<int> labs(B,0);
                for(int n=0;n<real;++n){const uint8_t* s=ims.data.data()+((size_t)(start+off)+n)*784;for(int k=0;k<784;++k)x[(size_t)n*784+k]=(float)s[k]/255.0f;labs[n]=lbs.data[(size_t)(start+off)+n];}
                g.forward();std::memset(grad.data(),0,grad.size()*sizeof(float));float l=0;cnn::check(nn_softmax_cross_entropy(logits.data(),labs.data(),real,K,&l,grad.data()),"eval loss");ls+=l*real;
                for(int n=0;n<real;++n){const float* row=logits.data()+(size_t)n*K;int best=0;for(int j=1;j<K;++j)if(row[j]>row[best])best=j;if(best==labs[(size_t)n])cor++;}
            }
            g.training(true);out_loss=ls/count;out_correct=cor;
        };
        double best_val=0;bool completed=true;
        for(int ep=1;ep<=epochs;++ep){auto st=std::chrono::steady_clock::now();double tr_loss=0;int tr_correct=0,tr_count=0;
            for(int off=0;off<54000;off+=B){int real=std::min(B,54000-off);std::fill(x.begin(),x.end(),0.0f);std::vector<int> labs(B,0);
                for(int n=0;n<real;++n){const uint8_t* s=tr.data.data()+((size_t)(off+n))*784;for(int k=0;k<784;++k)x[(size_t)n*784+k]=(float)s[k]/255.0f;labs[n]=tl.data[(size_t)(off+n)];}
                g.zero_grad();g.forward();std::memset(grad.data(),0,grad.size()*sizeof(float));float l=0;cnn::check(nn_softmax_cross_entropy(logits.data(),labs.data(),real,K,&l,grad.data()),"train loss");g.backward(tgrad);adam.step();
                tr_loss+=l*real;
                for(int n=0;n<real;++n){const float* row=logits.data()+(size_t)n*K;int best=0;for(int j=1;j<K;++j)if(row[j]>row[best])best=j;if(best==labs[(size_t)n])tr_correct++;}
                tr_count+=real;
                int batch_index=off/B;
                if(batch_index==0||batch_index==9||batch_index==99||(batch_index+1)%50==0){double el=check_deadline();double spb=std::chrono::duration<double>(std::chrono::steady_clock::now()-st).count()/(batch_index+1);
                    std::cout<<"EPOCH "<<ep<<" batch "<<(batch_index+1)<<"/422 elapsed="<<el<<"s train_sec_per_batch="<<spb<<" projected_epoch="<<spb*422<<"s projected_remaining_15="<<spb*422*(epochs-ep+1)<<"s"<<std::endl;}
                if(check_deadline()>max_seconds){std::cout<<"TIME_LIMIT_REACHED at epoch "<<ep<<" batch "<<(batch_index+1)<<" after "<<check_deadline()<<"s; stopping without claiming completion."<<std::endl;completed=false;break;}
            }
            if(!completed)break;
            double tr_sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-st).count();double vl=0;int vc=0;auto vt=std::chrono::steady_clock::now();eval_set(tr,tl,54000,6000,vl,vc);double val_sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-vt).count();
            double ta=(double)tr_correct/tr_count;double va=(double)vc/6000.0;csv<<ep<<","<<tr_loss/54000<<","<<ta<<","<<vl<<","<<va<<","<<tr_sec+val_sec<<"\n";csv.flush();
            std::cout<<"EPOCH_DONE "<<ep<<" train_loss="<<tr_loss/54000<<" train_acc="<<ta*100<<"% val_loss="<<vl<<" val_acc="<<va*100<<"% train_sec="<<tr_sec<<" val_sec="<<val_sec<<" total_elapsed="<<check_deadline()<<"s"<<std::endl;
            if(va>best_val){best_val=va;cnn::save_checkpoint(g,out_dir/"best.nnckpt");}
            if(check_deadline()>max_seconds){std::cout<<"TIME_LIMIT_REACHED after epoch "<<ep<<"; no further epochs."<<std::endl;completed=false;break;}
        }
        if(completed){
            double tl_loss=0;int tc=0;eval_set(te,tel,0,10000,tl_loss,tc);cnn::save_checkpoint(g,out_dir/"final.nnckpt");
            std::cout<<"COMPLETED epochs="<<epochs<<" OFFICIAL_TEST correct="<<tc<<"/10000 accuracy="<<(100.0*tc/10000.0)<<"% loss="<<tl_loss<<" total_train_eval_seconds="<<check_deadline()<<"s"<<std::endl;return 0;
        }
        return 2;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
