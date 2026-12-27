/* Per-operator timing of one training step of the full CNN in our C runtime.
   Synthetic batch with same shapes/dtypes as training; no optimization decision
   or accuracy result is derived from these values. Warmup + median over repeats. */
#include "cnn/runtime.hpp"
#include "nn/nn_loss.h"
#include "nn/nn_conv_profile.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static nn_op_init_desc_t desc(uint32_t code,uint32_t seed,int nattrs,int a,int b,int c){nn_op_init_desc_t d{};d.op_code=code;d.seed=seed;d.nattrs=nattrs;d.attrs[0]=a;d.attrs[1]=b;d.attrs[2]=c;return d;}
static nn_tensor_t t2(std::vector<float>& v,int a,int b){return nn_tensor_make(v.data(),2,a,b,0,0);}
static nn_tensor_t t4(std::vector<float>& v,int a,int b,int c,int d){return nn_tensor_make(v.data(),4,a,b,c,d);}
static double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}

int main(int argc,char** argv){
    std::string registry="registry.json"; int repeats=20,warmup=3;
    for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--registry"&&i+1<argc)registry=argv[++i];else if(a=="--repeats"&&i+1<argc)repeats=std::stoi(argv[++i]);else{std::cerr<<"usage: profile_c_runtime [--registry FILE] [--repeats N]\n";return 2;}}
    constexpr int B=128,H=28,W=28,C1=32,H1=26,W1=26,P1H=13,P1W=13,C2=64,H2=11,W2=11,P2H=5,P2W=5,F=1600,K=10;
    try{
        cnn::Runtime rt(registry);
        const auto& conv=rt.op("conv2d");const auto& pool=rt.op("maxpool2d");const auto& relu=rt.op("relu");
        const auto& flat=rt.op("flatten");const auto& drop=rt.op("dropout");const auto& fc=rt.op("fc");
        uint32_t cc=(uint32_t)rt.find("conv2d"),pc=(uint32_t)rt.find("maxpool2d"),rc=(uint32_t)rt.find("relu"),fcod=(uint32_t)rt.find("flatten"),dc=(uint32_t)rt.find("dropout"),linc=(uint32_t)rt.find("fc");
        cnn::Graph g(12,rt);
        std::vector<float> x((size_t)B*H*W),h1((size_t)B*C1*H1*W1),a1(h1.size()),p1((size_t)B*C1*P1H*P1W),h2((size_t)B*C2*H2*W2),a2(h2.size()),p2((size_t)B*C2*P2H*P2W),fl((size_t)B*F),dr(fl.size()),logits((size_t)B*K),grad((size_t)B*K);
        for(size_t i=0;i<x.size();++i)x[i]=(float)((i*37u+11u)%255u)/255.0f;
        std::vector<float> gdr(fl.size()),gfl(fl.size()),gp2(p2.size()),ga2(a2.size()),gh2(h2.size()),gp1(p1.size()),ga1(a1.size()),gh1(h1.size()),gx(x.size());
        nn_tensor_t tx=t4(x,B,1,H,W),th1=t4(h1,B,C1,H1,W1),ta1=t4(a1,B,C1,H1,W1),tp1=t4(p1,B,C1,P1H,P1W),th2=t4(h2,B,C2,H2,W2),ta2=t4(a2,B,C2,H2,W2),tp2=t4(p2,B,C2,P2H,P2W),tfl=t2(fl,B,F),tdr=t2(dr,B,F),tlogits=t2(logits,B,K),tgrad=t2(grad,B,K);
        nn_tensor_t tgdr=t2(gdr,B,F),tgfl=t2(gfl,B,F),tgp2=t2(gp2,B,F),tga2=t4(ga2,B,C2,H2,W2),tgh2=t4(gh2,B,C2,H2,W2),tgp1=t4(gp1,B,C1,P1H,P1W),tga1=t4(ga1,B,C1,H1,W1),tgh1=t4(gh1,B,C1,H1,W1),tgx=t4(gx,B,1,H,W);
        auto d_c1=desc(cc,101,3,1,32,3),d_c2=desc(cc,202,3,32,64,3),d_p1=desc(pc,0,1,2,0,0),d_p2=desc(pc,0,1,2,0,0),d_r1=desc(rc,0,0,0,0,0),d_r2=desc(rc,0,0,0,0,0),d_f=desc(fcod,0,0,0,0,0),d_d=desc(dc,777,0,0,0,0),d_l=desc(linc,303,2,F,K,0);
        void *c1=nullptr,*r1=nullptr,*pc1=nullptr,*c2=nullptr,*r2=nullptr,*pc2=nullptr,*lf=nullptr,*ld=nullptr,*ll=nullptr;
        cnn::check(conv.init(&c1,&d_c1),"conv1 init");cnn::check(relu.init(&r1,&d_r1),"relu1 init");cnn::check(pool.init(&pc1,&d_p1),"pool1 init");
        cnn::check(conv.init(&c2,&d_c2),"conv2 init");cnn::check(relu.init(&r2,&d_r2),"relu2 init");cnn::check(pool.init(&pc2,&d_p2),"pool2 init");
        cnn::check(flat.init(&lf,&d_f),"flatten init");cnn::check(drop.init(&ld,&d_d),"dropout init");cnn::check(fc.init(&ll,&d_l),"fc init");
        cnn::check(conv.forward(c1,&tx,&th1,g.native()),"conv1 fwd");cnn::check(relu.forward(r1,&th1,&ta1,g.native()),"relu1 fwd");cnn::check(pool.forward(pc1,&ta1,&tp1,g.native()),"pool1 fwd");
        cnn::check(conv.forward(c2,&tp1,&th2,g.native()),"conv2 fwd");cnn::check(relu.forward(r2,&th2,&ta2,g.native()),"relu2 fwd");cnn::check(pool.forward(pc2,&ta2,&tp2,g.native()),"pool2 fwd");
        cnn::check(flat.forward(lf,&tp2,&tfl,g.native()),"flatten fwd");cnn::check(drop.forward(ld,&tfl,&tdr,g.native()),"dropout fwd");cnn::check(fc.forward(ll,&tdr,&tlogits,g.native()),"fc fwd");
        g.freeze();g.training(true);cnn::Adam adam(g,0.001f,0.9f,0.999f,1e-7f);
        std::vector<std::vector<double>> t(21);
        std::vector<std::vector<double>> phase2(4);
        std::vector<double> total;
        float loss_placeholder = 0.0f;
        std::vector<int> labels(B);for(int i=0;i<B;++i)labels[i]=i%10;
        for(int it=0;it<warmup+repeats;++it){bool rec=it>=warmup;auto st=Clock::now();
#define T_BEGIN(name) { auto _t=Clock::now();
#define T_END(idx) if(rec)t[idx].push_back(ms_since(_t)); }
            T_BEGIN(zero) g.zero_grad(); T_END(0)
            T_BEGIN(conv1) conv.forward(c1,&tx,&th1,g.native()); T_END(1)
            T_BEGIN(relu1) relu.forward(r1,&th1,&ta1,g.native()); T_END(2)
            T_BEGIN(pool1) pool.forward(pc1,&ta1,&tp1,g.native()); T_END(3)
            T_BEGIN(conv2) conv.forward(c2,&tp1,&th2,g.native()); T_END(4)
            T_BEGIN(relu2) relu.forward(r2,&th2,&ta2,g.native()); T_END(5)
            T_BEGIN(pool2) pool.forward(pc2,&ta2,&tp2,g.native()); T_END(6)
            T_BEGIN(flatten) flat.forward(lf,&tp2,&tfl,g.native()); T_END(7)
            T_BEGIN(dropout) drop.forward(ld,&tfl,&tdr,g.native()); T_END(8)
            T_BEGIN(fc) fc.forward(ll,&tdr,&tlogits,g.native()); T_END(9)
            T_BEGIN(loss) cnn::check(nn_softmax_cross_entropy(logits.data(),labels.data(),B,K,&loss_placeholder,grad.data()),"loss"); T_END(10)
            T_BEGIN(fcb) std::memset(gdr.data(),0,gdr.size()*sizeof(float)); fc.backward(ll,&tgrad,&tgdr,g.native()); T_END(11)
            T_BEGIN(dropb) std::memset(gfl.data(),0,gfl.size()*sizeof(float)); drop.backward(ld,&tgdr,&tgfl,g.native()); T_END(12)
            T_BEGIN(flatb) std::memset(gp2.data(),0,gp2.size()*sizeof(float)); flat.backward(lf,&tgfl,&tgp2,g.native()); T_END(13)
            T_BEGIN(pool2b) std::memset(ga2.data(),0,ga2.size()*sizeof(float)); pool.backward(pc2,&tgp2,&tga2,g.native()); T_END(14)
            T_BEGIN(relu2b) std::memset(gh2.data(),0,gh2.size()*sizeof(float)); relu.backward(r2,&tga2,&tgh2,g.native()); T_END(15)
            T_BEGIN(conv2b) std::memset(gp1.data(),0,gp1.size()*sizeof(float));
            if (rec) { nn_conv2d_profile_enable(1); nn_conv2d_profile_reset(); }
            conv.backward(c2,&tgh2,&tgp1,g.native());
            if (rec) {
                double pm[4]; unsigned long long pc = 0; nn_conv2d_profile_read(pm,&pc);
                for (int pp=0;pp<4;++pp) phase2[pp].push_back(pm[pp]);
                nn_conv2d_profile_enable(0);
            }
            T_END(16)
            T_BEGIN(pool1b) std::memset(ga1.data(),0,ga1.size()*sizeof(float)); pool.backward(pc1,&tgp1,&tga1,g.native()); T_END(17)
            T_BEGIN(relu1b) std::memset(gh1.data(),0,gh1.size()*sizeof(float)); relu.backward(r1,&tga1,&tgh1,g.native()); T_END(18)
            T_BEGIN(conv1b) std::memset(gx.data(),0,gx.size()*sizeof(float)); conv.backward(c1,&tgh1,&tgx,g.native()); T_END(19)
            T_BEGIN(adam) adam.step(); T_END(20)
            if(rec)total.push_back(ms_since(st));
#undef T_BEGIN
#undef T_END
        }
        const char* all_names[21]={"zero_grad","conv1_fwd","relu1_fwd","pool1_fwd","conv2_fwd","relu2_fwd","pool2_fwd","flatten_fwd","dropout_fwd","fc_fwd","loss","fc_bwd","dropout_bwd","flatten_bwd","pool2_bwd","relu2_bwd","conv2_bwd","pool1_bwd","relu1_bwd","conv1_bwd","adam_step"};
        double total_med=median(total);std::vector<double> med(21);
        for(int i=0;i<21;++i)med[i]=median(t[i]);
        double fwd=0,bwd=0;for(int i=1;i<=10;++i)fwd+=med[i];for(int i=11;i<=19;++i)bwd+=med[i];
        std::cout<<"C_RUNTIME_PROFILE batch=128 repeats="<<repeats<<" median_ms total="<<std::setprecision(4)<<total_med<<" forward="<<fwd<<" backward="<<bwd<<" zero="<<med[0]<<" adam="<<med[20]<<"\n";
        std::cout<<"component,median_ms,percent_of_total\n";
        for(int i=0;i<21;++i)std::cout<<all_names[i]<<","<<std::setprecision(5)<<med[i]<<","<<(100.0*med[i]/total_med)<<"\n";
        std::cout<<"conv2_backward_internal_median_ms,db,dW,dCol,col2im\n";
        for(int i=0;i<4;++i) std::cout<<(i?",":"")<<std::setprecision(5)<<median(phase2[i]);
        std::cout<<"\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
