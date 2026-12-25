// SPDX-License-Identifier: Apache-2.0
/* One CTA per probability row. Output is masked probabilities, unnormalized.
   Use a stable token-index tie break. Input must be finite, nonnegative,
   sum approximately one and contain at least one positive value. */
__device__ int bucket(float x, double p) {
    // Strict upper test x > p / 2^i, with equality in the next bin.
    unsigned u=__float_as_uint(x);
    if((u>>23)==0) return 255-max(0,(__double2hiint(p/double(x))>>20)-1022);
    int k=(__double2hiint(p)>>20)-1023 - (int(u>>23)-127);
    double mant=__hiloint2double((__double2hiint(p)&0xfffff)|0x3ff00000,__double2loint(p));
    k-=mant<double(__uint_as_float((u&0x7fffff)|0x3f800000));
    return 255 - max(0,k+1);
}
__device__ double scan(double a, double *w) {
    int t=threadIdx.x, lane=t%32;
    for(int i=1;i<32;i*=2){
        double b=__shfl_up_sync(0xffffffff,a,i);
        if(lane>=i) a+=b;
    }
    if(lane==31) w[t/32]=a;
    __syncthreads();
    double sum=0;
    for(int j=0;j<t/32;j++) sum+=w[j];
    __syncthreads();
    return a+sum;
}
extern "C" __global__ void nucleus(const float* x,float* y,float* work,
                                   int n,double p,int dyadic) {
    int t=threadIdx.x;
    long long off=(long long)blockIdx.x*n;
    x+=off; y+=off; work+=off;
    __shared__ double h[256], w[8], need, finalmass;
    __shared__ double bins[16][257];
    __shared__ int size, chosen;
    double total=0;
    for(int i=t;i<n;i+=256) total+=x[i];
    total=scan(total,w);
    if(t==255){need=p*total;size=0;}
    __syncthreads();
    if(p==1){for(int i=t;i<n;i+=256)y[i]=x[i]; return;}
    unsigned key=0, mask=0;
    int b=-1;
    for(int r=dyadic?-1:0;r<4;r++){
        for(int j=0;j<16;j++) bins[j][t]=0;
        __syncthreads();
        int shift=(3-r)*8;
        int len=(r>=0 && dyadic)?size:n;
        const float* src=(r>=0 && dyadic)?work:x;
        for(int i=t;i<len;i+=256){
            float a=src[i];
            unsigned u=__float_as_uint(a);
            if(a>0 && (u&mask)==key){
                int j=r<0?bucket(a,p):int((u>>shift)&255u);
                atomicAdd(&bins[t%16][j],(double)a);
            }
        }
        __syncthreads();
        double mass=0, target=need;
        for(int j=0;j<16;j++) mass+=bins[j][255-t];
        double end=scan(mass,w);
        h[t]=end;
        __syncthreads();
        double prev=t?h[t-1]:0;
        if(prev<target && end>=target){
            chosen=255-t; finalmass=mass;
            need=target-prev;
        }
        __syncthreads();
        if(r<0){
            b=chosen;
            for(int i=t;i<n;i+=256){
                float a=x[i];
                if(a>0 && bucket(a,p)==b) work[atomicAdd(&size,1)]=a;
            }
            __syncthreads();
        }else{
            key|=unsigned(chosen)<<shift;
            mask|=255u<<shift;
        }
        __syncthreads();
    }
    float cut=__uint_as_float(key);
    int left=(int)ceil(need/double(cut));
    if(double(left)*cut>=finalmass){
        for(int i=t;i<n;i+=256)y[i]=x[i]>=cut?x[i]:0;
        return;
    }
    for(int base=0;base<n;base+=256){
        int i=base+t;
        float a=i<n?x[i]:0;
        int rank=(int)scan(a==cut,w);
        if(i<n)y[i]=(a>cut || (a==cut && rank<=left))?a:0;
        if(t==255)size=rank;
        __syncthreads();
        left-=size;
        __syncthreads();
    }
}
