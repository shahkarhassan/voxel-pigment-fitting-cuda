// Orthographic transmission through two pigmented materials, one ray per column.
// Compile as C++17 for CPU only, or use nvcc to also check a CUDA kernel.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BOTH __host__ __device__
#else
#define BOTH
#endif

constexpr int W=96, H=64, N=W*H, Z=24;
struct RGB { float r,g,b; };
struct Column { int depth; RGB target; };
struct Result { int a; float error; };

BOTH float sq(float x) { return x*x; }
BOTH float distance2(RGB x, RGB y) {
    return sq(x.r-y.r)+sq(x.g-y.g)+sq(x.b-y.b);
}
// Each occupied voxel is 0.1 mm thick. Coefficients in inverse mm are synthetic.
BOTH RGB transmit(int a, int depth) {
    float x=0.1f*a, y=0.1f*(depth-a);
    return {expf(-0.15f*x-1.10f*y), expf(-0.64f*x-0.42f*y),
            expf(-1.25f*x-0.12f*y)};
}
BOTH Result fit(Column c) {
    Result best{0,4.f};
    for(int a=0;a<=c.depth;++a) {
        float e=distance2(transmit(a,c.depth),c.target);
        if(e<best.error) best={a,e};
    }
    return best;
}
#ifdef __CUDACC__
__global__ void fitKernel(const Column* in, Result* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=fit(in[i]);
}
void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc((void**)&p,n*sizeof(T))); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { if(p) cudaFree(p); }
};
void verifyGPU(const std::vector<Column>& in,const std::vector<Result>& cpu) {
    Buffer<Column> x(N);
    Buffer<Result> y(N);
    std::vector<Result> gpu(N);
    check(cudaMemcpy(x.p,in.data(),N*sizeof(Column),cudaMemcpyHostToDevice));
    fitKernel<<<(N+127)/128,128>>>(x.p,y.p,N);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(gpu.data(),y.p,N*sizeof(Result),cudaMemcpyDeviceToHost));
    int ties=0;
    for(int i=0;i<N;++i) {
        // Re-evaluate the GPU choice on the host to allow near ties.
        int a=gpu[i].a;
        if(a<0 || a>in[i].depth ||
           std::abs(gpu[i].error-cpu[i].error)>1e-6f ||
           distance2(transmit(a,in[i].depth),in[i].target)>cpu[i].error+1e-6f)
            throw std::runtime_error("CUDA result outside tolerance");
        ties+=a!=cpu[i].a;
    }
    std::printf("CUDA comparison passed (%d alternate counts)\n",ties);
}
#endif
void require(bool ok) {
    if(!ok) throw std::runtime_error("regression check failed");
}
int main() try {
    require(fit({0,{1,1,1}}).error==0);
    require(std::abs(transmit(0,10).r-std::exp(-1.1))<1e-6);
    for(int d=1;d<=Z;++d)
        for(int a=0;a<=d;++a)
            require(fit({d,transmit(a,d)}).a==a);
    std::vector<Column> inputs(N);
    std::vector<Result> results(N);
    std::vector<unsigned char> volume(N*Z,0);
    double base=0, fitted=0;
    std::ofstream table("columns.csv");
    table<<"x,y,depth,count_A,target_r,target_g,target_b,fit_r,fit_g,fit_b\n";
    for(int i=0;i<N;++i) {
        int x=i%W,y=i/W;
        float u=float(x)/(W-1), v=float(y)/(H-1);
        int d=5+int((Z-5)*v);
        RGB target{0.16f+0.67f*u,0.42f+0.12f*cosf(6.28f*v),0.84f-0.68f*u};
        inputs[i]={d,target};
        Result r=results[i]=fit(inputs[i]);
        float baseline=distance2(transmit(d/2,d),target);
        require(r.error<=baseline && r.a>=0 && r.a<=d);
        base+=baseline;
        fitted+=r.error;
        // A canonical arrangement. Transmission does not resolve layer order.
        for(int z=0;z<d;++z) volume[z*N+i]=(z<r.a)?1:2;
        RGB f=transmit(r.a,d);
        table<<x<<','<<y<<','<<d<<','<<r.a<<','<<target.r<<','<<target.g<<','
             <<target.b<<','<<f.r<<','<<f.g<<','<<f.b<<'\n';
    }
    require(fitted<base);
    table.close();
    std::ofstream raw("materials.raw",std::ios::binary);
    raw.write(reinterpret_cast<const char*>(volume.data()),volume.size());
    raw.close();
    require(table.good() && raw.good());
    std::printf("CPU checks passed. Linear RGB RMSE: baseline %.6f, fitted %.6f\n",
                std::sqrt(base/(3*N)),std::sqrt(fitted/(3*N)));
#ifdef __CUDACC__
    verifyGPU(inputs,results);
#endif
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
