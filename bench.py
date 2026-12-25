# SPDX-License-Identifier: Apache-2.0
import ctypes as c, pathlib, statistics, csv, random
import gc
import torch
P=c.c_void_p
def check(rc):
    if rc: raise RuntimeError(f"CUDA status {rc}")
def compile_kernel():
    torch.cuda.init()
    torch.empty(1,device='cuda')
    lib=pathlib.Path(torch.__file__).parent/'lib'
    rtc=c.CDLL(str(next(f for f in lib.glob('nvrtc64_*.dll') if '.alt.' not in f.name)))
    drv=c.CDLL('nvcuda.dll')
    prog=P()
    src=pathlib.Path(__file__).with_name('nucleus.cu').read_bytes()
    check(rtc.nvrtcCreateProgram(c.byref(prog),src,b'nucleus.cu',0,None,None))
    arch=''.join(map(str,torch.cuda.get_device_capability()))
    opts=(c.c_char_p*1)(f'-arch=sm_{arch}'.encode())
    rc=rtc.nvrtcCompileProgram(prog,1,opts)
    size=c.c_size_t()
    if rc:
        rtc.nvrtcGetProgramLogSize(prog,c.byref(size))
        log=c.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog,log)
        raise RuntimeError(log.value)
    check(rtc.nvrtcGetCUBINSize(prog,c.byref(size)))
    code=c.create_string_buffer(size.value)
    check(rtc.nvrtcGetCUBIN(prog,code))
    check(rtc.nvrtcDestroyProgram(c.byref(prog)))
    mod=P()
    fn=P()
    check(drv.cuModuleLoadData(c.byref(mod),code))
    check(drv.cuModuleGetFunction(c.byref(fn),mod,b'nucleus'))
    def run(x,p,dyadic=True):
        assert x.dtype==torch.float32 and x.is_contiguous() and x.is_cuda and x.ndim==2
        assert x.device.index==torch.cuda.current_device() and 0<p<=1 and min(x.shape)>0
        y=torch.empty_like(x)
        work=torch.empty_like(x) if dyadic else y
        args=[P(v.data_ptr()) for v in (x,y,work)]+[c.c_int(x.size(1)),c.c_double(p),c.c_int(dyadic)]
        ptrs=(P*6)(*(c.addressof(a) for a in args))
        check(drv.cuLaunchKernel(fn,len(x),1,1,256,1,1,0,P(torch.cuda.current_stream().cuda_stream),ptrs,None))
        return y
    return run

def sort_filter(x,p,ref=False):
    if p==1: return x.clone()
    v,i=x.sort(descending=True,stable=ref)
    mass=v.double() if ref else v
    cs=mass.cumsum(1)
    drop=torch.nn.functional.pad(cs[:,:-1]>=p*cs[:,-1:],(1,0))
    return torch.empty_like(v).scatter_(1,i,v.masked_fill(drop,0))

def test(run):
    rows=0
    for n in [1,7,256,1025,32768,128256]:
        z=torch.randn(16,n,device='cuda')
        x=torch.cat([z.softmax(1),(6*z).softmax(1),torch.ones_like(z)/n,
                     torch.randint(1,8,z.shape,device='cuda').float().div_(n*4)])
        x[-16:]/=x[-16:].sum(1,keepdim=True)
        if n==7:x[0]=torch.tensor([0,.25,.125,.5,.125,0,0],device='cuda')
        for p in [.01,.5,.7,.75,.8,.9,.95,.999,1.]:
            expected=sort_filter(x,p,True)
            for mode in [True,False]:
                y=run(x,p,mode)
                if not torch.equal(y,expected):
                    raise AssertionError((mode,n,p,(y!=expected).sum(1).tolist()))
            rows+=len(x)
    print('Matched FP64 stable reference per kernel:',rows)


SEEDS = (42, 43, 44)
THRESHOLDS = (0.7, 0.8, 0.9, 0.95)
ROUNDS = 5
REPLAYS = 10
TIMINGS = ('dyadic_us', 'radix_us', 'sort_us', 'hf_logits_us', 'dyadic_logits_us')


def measure(funcs, rng):
    graphs = {}
    times = {k: [] for k in funcs}
    for k, func in funcs.items():
        for _ in range(4):
            func()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        out = func()
        graph.capture_end()
        graphs[k] = (graph, out)
        for _ in range(5):
            graph.replay()
    for _ in range(ROUNDS):
        for k in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(REPLAYS):
                graphs[k][0].replay()
            b.record()
            b.synchronize()
            times[k].append(a.elapsed_time(b) * 1000 / REPLAYS)
    return [round(statistics.median(times[k]), 2) for k in TIMINGS]


def evaluate(run, z, x, p, rng):
    from transformers import TopPLogitsWarper
    hf = TopPLogitsWarper(p)
    funcs = {
        'dyadic_us': lambda: run(x, p),
        'radix_us': lambda: run(x, p, False),
        'sort_us': lambda: sort_filter(x, p),
        'hf_logits_us': lambda: hf(None, z),
        'dyadic_logits_us': lambda: z.masked_fill(run(z.softmax(1), p) == 0, -torch.inf),
    }
    ref = sort_filter(x, p, True)
    for k in ('dyadic_us', 'radix_us'):
        if not torch.equal(funcs[k](), ref):
            raise AssertionError((k, x.shape, p))
    if not torch.equal(funcs['dyadic_logits_us']().isfinite(), ref > 0):
        raise AssertionError(('logit mask', x.shape, p))
    hd = (funcs['hf_logits_us']().isfinite() != (ref > 0)).sum().item()
    sd = (funcs['sort_us']() != ref).sum().item()
    cut = ref.masked_fill(ref == 0, float('inf')).amin(1, keepdim=True)

    def bucket(v):
        return (p / v.double()).log2().floor().clamp_min(-1)

    pct = (bucket(x) == bucket(cut)).float().mean().item() * 100
    return [round(pct, 4), *measure(funcs, rng), hd, sd]


def bench(run):
    # Reuse the same logits across thresholds. Vary threshold order by seed.
    header = ['seed', 'batch', 'vocab', 'sigma', 'p', 'boundary_pct',
              *TIMINGS, 'hf_mask_diffs', 'sort_mask_diffs']
    with open('sweep.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator=chr(10))
        writer.writerow(header)
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            for n in (128256, 32768):
                for m in (512, 256, 32, 1):
                    base = torch.randn(m, n, device='cuda')
                    for sigma in (4, 1):
                        z = base * sigma
                        x = z.softmax(1)
                        for p in rng.sample(THRESHOLDS, len(THRESHOLDS)):
                            row = [seed, m, n, sigma, p, *evaluate(run, z, x, p, rng)]
                            # Release old graph pools between configurations. On
                            # WDDM, retaining them can cause paging at batch 512.
                            gc.collect()
                            torch.cuda.empty_cache()
                            print('Peak MiB:', torch.cuda.max_memory_reserved() // 2**20,
                                  'retained:', torch.cuda.memory_reserved() // 2**20)
                            torch.cuda.reset_peak_memory_stats()
                            writer.writerow(row)
                            f.flush()
                            print(*row, flush=True)


if __name__ == '__main__':
    import transformers
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())
    torch.manual_seed(42)
    run = compile_kernel()
    test(run)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(run)
