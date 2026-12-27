/* New model + new dataset comparison: MLP 64->64(ReLU)->10 on UCI digits.
   Full-batch Adam, deterministic shared initialization exported by the Python
   reference script. No CNN operators are involved in this experiment. */
#include "cnn/runtime.hpp"
#include "nn/nn_loss.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
struct Set { std::vector<float> x; std::vector<int> y; int n=0; };
static Set load_set(const std::filesystem::path& p) {
    std::ifstream f(p); if(!f) throw std::runtime_error("cannot open "+p.string());
    Set s; std::string line;
    while(std::getline(f,line)) {
        if(line.empty()) continue; std::stringstream ss(line); std::string cell;
        std::getline(ss,cell,','); s.y.push_back(std::stoi(cell));
        for(int i=0;i<64;++i){if(!std::getline(ss,cell,','))throw std::runtime_error("bad CSV");s.x.push_back(std::stof(cell));}
        s.n++;
    }
    return s;
}
static void read_bin(const std::filesystem::path& p, float* dst, size_t n) {
    std::ifstream f(p,std::ios::binary); if(!f) throw std::runtime_error("cannot open "+p.string());
    f.read(reinterpret_cast<char*>(dst),(std::streamsize)(n*sizeof(float)));
    if((size_t)f.gcount()!=n*sizeof(float))throw std::runtime_error("short init file");
}
static nn_op_init_desc_t desc(uint32_t code,uint32_t seed,int a,int b){nn_op_init_desc_t d{};d.op_code=code;d.seed=seed;d.nattrs=2;d.attrs[0]=a;d.attrs[1]=b;return d;}
int main(int argc,char** argv){
    std::filesystem::path registry="build/bin/registry.json", data="bench/data", out="build/artifacts/digits_mlp";
    int epochs=300; float lr=0.003f;
    for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--registry"&&i+1<argc)registry=argv[++i];else if(a=="--data-dir"&&i+1<argc)data=argv[++i];else if(a=="--out-dir"&&i+1<argc)out=argv[++i];else if(a=="--epochs"&&i+1<argc)epochs=std::stoi(argv[++i]);else if(a=="--lr"&&i+1<argc)lr=std::stof(argv[++i]);else{std::cerr<<"usage: mlp_digits_train [--registry FILE] [--data-dir DIR] [--out-dir DIR] [--epochs N] [--lr X]\n";return 2;}}
    try{
        Set tr=load_set(data/"digits_train.csv"),te=load_set(data/"digits_test.csv");
        if(tr.n!=1437||te.n!=360)throw std::runtime_error("unexpected split counts");
        std::filesystem::create_directories(out);
        cnn::Runtime rt(registry); const auto& fc=rt.op("fc");const auto& relu=rt.op("relu");
        cnn::Graph g(3,rt); auto d1=desc((uint32_t)rt.find("fc"),1,64,64),d2=desc((uint32_t)rt.find("fc"),2,64,10),dr=desc((uint32_t)rt.find("relu"),0,0,0);
        void *c1=nullptr,*ra=nullptr,*c2=nullptr;
        cnn::check(fc.init(&c1,&d1),"fc1 init");cnn::check(relu.init(&ra,&dr),"relu init");cnn::check(fc.init(&c2,&d2),"fc2 init");
        nn_param_view_t *p1=nullptr,*p2=nullptr;int n1=0,n2=0;
        cnn::check(fc.get_params(c1,&p1,&n1),"fc1 params");cnn::check(fc.get_params(c2,&p2,&n2),"fc2 params");
        read_bin(data/"digits_W1.bin",p1[0].param.data,p1[0].param.size);read_bin(data/"digits_b1.bin",p1[1].param.data,p1[1].param.size);
        read_bin(data/"digits_W2.bin",p2[0].param.data,p2[0].param.size);read_bin(data/"digits_b2.bin",p2[1].param.data,p2[1].param.size);
        std::vector<float> x((size_t)tr.n*64),a1((size_t)tr.n*64),a2((size_t)tr.n*64),logits((size_t)tr.n*10),grad((size_t)tr.n*10);
        auto mk2=[&](std::vector<float>& v,int cols){return nn_tensor_make(v.data(),2,tr.n,cols,0,0);};
        nn_tensor_t tx=mk2(x,64),ta=mk2(a1,64),th=mk2(a2,64),tl=mk2(logits,10),tg=mk2(grad,10);
        std::copy(tr.x.begin(),tr.x.end(),x.begin());
        cnn::check(fc.forward(c1,&tx,&ta,g.native()),"fc1 forward");cnn::check(relu.forward(ra,&ta,&th,g.native()),"relu forward");
        cnn::check(fc.forward(c2,&th,&tl,g.native()),"fc2 forward");
        g.freeze();g.training(true);cnn::Adam adam(g,lr,0.9f,0.999f,1e-7f);
        double seconds=0;float last_loss=0;
        auto st=std::chrono::steady_clock::now();
        for(int ep=0;ep<epochs;++ep){
            g.zero_grad();g.forward();std::fill(grad.begin(),grad.end(),0.0f);
            cnn::check(nn_softmax_cross_entropy(logits.data(),tr.y.data(),tr.n,10,&last_loss,grad.data()),"train loss");
            g.backward(tg);adam.step();
        }
        seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-st).count();
        auto eval=[&](const Set& s,double& loss){
            g.training(false);std::copy(s.x.begin(),s.x.end(),x.begin());g.forward();
            int ok=0;for(int n=0;n<s.n;++n){int best=0;for(int k=1;k<10;++k)if(logits[(size_t)n*10+k]>logits[(size_t)n*10+best])best=k;if(best==s.y[n])ok++;}
            std::fill(grad.begin(),grad.end(),0.0f);
            float lf=0.0f;
            cnn::check(nn_softmax_cross_entropy(logits.data(),s.y.data(),s.n,10,&lf,nullptr),"eval loss");loss=lf;g.training(true);return ok;
        };
        std::copy(tr.x.begin(),tr.x.end(),x.begin());
        double train_loss=0,test_loss=0;int tr_ok=eval(tr,train_loss);int te_ok=eval(te,test_loss);
        cnn::save_checkpoint(g,out/"final.nnckpt");
        std::cout<<"DIGITS_MLP_C params=4810 train="<<tr.n<<" test="<<te.n<<" epochs="<<epochs<<" lr="<<lr
                 <<" seconds="<<seconds<<" train_acc="<<(100.0*tr_ok/tr.n)<<" test_acc="<<(100.0*te_ok/te.n)
                 <<" test_loss="<<test_loss<<" last_train_loss="<<last_loss<<"\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
