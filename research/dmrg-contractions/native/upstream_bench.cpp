/* Standalone driver for flame/tblis-strassen commit 6e929ab. Binary records from
 * upstream_screen.py carry the actual operand data, output, modes and strides. */
#include "iface/3t/mult.h"
#include "stra_iface/3t/stra_mult.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace tblis;

template<class T> static void read_bytes(T *data, size_t count) {
    if (!std::cin.read(reinterpret_cast<char*>(data),count*sizeof(T)))
        throw std::runtime_error("truncated operand");
}
struct Input {
    std::vector<double> data;
    std::vector<label_type> labels;
    std::vector<len_type> length;
    std::vector<stride_type> stride;
    tblis_tensor tensor;
    Input() {
        int32_t dim; read_bytes(&dim,1);
        if (dim<1 || dim>8) throw std::runtime_error("bad rank");
        std::vector<int32_t> codes(dim),lens(dim),steps(dim);
        read_bytes(codes.data(),dim); read_bytes(lens.data(),dim); read_bytes(steps.data(),dim);
        labels.assign(codes.begin(),codes.end()); length.assign(lens.begin(),lens.end());
        stride.assign(steps.begin(),steps.end());
        size_t count=1;
        for(auto n:length) count*=n;
        data.resize(count); read_bytes(data.data(),count);
        tensor.type=TYPE_DOUBLE; tensor.conj=0; tensor.ndim=dim; tensor.data=data.data();
        tensor.len=length.data(); tensor.stride=stride.data(); tensor.alpha<double>()=1;
    }
};
int main(int argc, char **argv) {
    if (argc!=3) return 2;
    int rounds=std::stoi(argv[1]), active=std::stoi(argv[2])?2:1;
    Input a,b,c;
    std::vector<double> reference=c.data;
    auto run=[&](int fast) {
        /* The 2017 source documents the C <- alpha*AxB + beta*C API.
         * Starting from zero also catches incorrect accumulation. */
        std::fill(c.data.begin(),c.data.end(),0.0);
        c.tensor.alpha<double>()=1.;
        auto fn=fast?stra_tblis_tensor_mult:tblis_tensor_mult;
        fn(nullptr,nullptr,&a.tensor,a.labels.data(),&b.tensor,b.labels.data(),
           &c.tensor,c.labels.data());
    };
    auto timing=[&](int fast,int loops) {
        auto t0=std::chrono::steady_clock::now();
        for(int n=0;n<loops;++n) run(fast);
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/loops;
    };
    double error[2]={};
    int loops[2];
    for(int f=0; f<active; ++f) {
        run(f);
        double numer=0.,denom=0.;
        for(size_t i=0;i<reference.size();++i) {
            double diff=c.data[i]-reference[i]; numer+=diff*diff; denom+=reference[i]*reference[i];
        }
        error[f]=std::sqrt(numer/std::max(denom,1e-300));
        loops[f]=std::max(1,std::min(24,static_cast<int>(std::ceil(1500/std::max(timing(f,1),.1)))));
    }
    std::mt19937 rng(20261207); std::vector<int> order{0};
    if(active==2) order.push_back(1);
    for(int t=0;t<rounds;++t) {
        std::shuffle(order.begin(),order.end(),rng);
        for(int f:order) std::cout<<t<<","<<f<<","<<loops[f]<<","<<timing(f,loops[f])<<","<<error[f]<<"\n";
    }
}
