"""Experimental CUDA-only, first-order, eight-group masked normalization.

One block handles a sample/group. Accumulation order differs from eager PyTorch.
Inputs must come from the validated masked backbone with nonempty time prefixes.
"""
import ctypes as ct
from functools import lru_cache
from contextlib import contextmanager

import torch

SOURCE = r"""
__device__ __forceinline__ float reduce256(float x, float* buf) {
    int tid=threadIdx.x;
    for(int j=16;j>0;j/=2)x+=__shfl_down_sync(0xffffffffu,x,j);
    if(!(tid&31))buf[tid>>5]=x;
    __syncthreads();
    float v=(tid&31)<8?buf[tid&31]:0.0f;
    for(int j=4;j>0;j/=2)v+=__shfl_xor_sync(0xffffffffu,v,j);
    __syncthreads();
    return __shfl_sync(0xffffffffu,v,0);
}
extern "C" __global__ void masked_fwd(const float* x,const float* w,const float* b,const bool* mask,
 float* y,float* z,float* inv,int width,int cg,double eps) {
    __shared__ float s[8];
    int g=blockIdx.x, start=g*cg*width,n=cg*width;
    const bool* m=mask+(g/8)*width;
    float a=0.0f, count=0.0f;
    for(int j=threadIdx.x;j<n;j+=256)if(m[j%width]){a+=x[start+j];count+=1.0f;}
    float size=reduce256(count,s);
    float mu=reduce256(a,s)/size;
    float v=0.0f;
    for(int j=threadIdx.x;j<n;j+=256)if(m[j%width]){
        float t=x[start+j]-mu; v+=t*t;
    }
    float scale=rsqrtf(reduce256(v,s)/size+(float)eps);
    if(threadIdx.x==0){inv[2*g]=scale;inv[2*g+1]=1.0f/size;}
    for(int j=threadIdx.x;j<n;j+=256){
        int c=(g%8)*cg+j/width;
        bool good=m[j%width];
        float t=good?(x[start+j]-mu)*scale:0.0f;
        z[start+j]=t;
        y[start+j]=good?t*w[c]+b[c]:0.0f;
    }
}
extern "C" __global__ void masked_dx(const float* dy,const float* z,const float* inv,const float* w,
 const bool* mask,float* dx,int width,int cg){
    __shared__ float s[8];
    int g=blockIdx.x,start=g*cg*width,n=cg*width;
    const bool* m=mask+(g/8)*width;
    float a=0.0f,b=0.0f;
    for(int j=threadIdx.x;j<n;j+=256)if(m[j%width]){
        float u=dy[start+j]*w[(g%8)*cg+j/width];
        a+=u;b+=u*z[start+j];
    }
    float ma=reduce256(a,s)*inv[2*g+1];
    float mb=reduce256(b,s)*inv[2*g+1];
    for(int j=threadIdx.x;j<n;j+=256){
        float u=dy[start+j]*w[(g%8)*cg+j/width];
        dx[start+j]=m[j%width]?inv[2*g]*((u-ma)-z[start+j]*mb):0.0f;
    }
}
extern "C" __global__ void masked_dw(const float* dy,const float* z,const bool* mask,
 float* dw,float* db,int width,int channels){
    __shared__ float s[8];
    int k=blockIdx.x;
    float a=0.0f,b=0.0f;
    for(int j=threadIdx.x;j<width;j+=256)if(mask[(k/channels)*width+j]){
        float u=dy[k*width+j]; a+=u*z[k*width+j]; b+=u;
    }
    a=reduce256(a,s);b=reduce256(b,s);
    if(threadIdx.x==0){dw[k]=a;db[k]=b;}
}
"""

@lru_cache(None)
def _kernels(index):
    # The CUDA-enabled wheel supplies NVRTC. This source needs no SDK headers.
    from torch.cuda._utils import _get_nvrtc_library, _cuda_load_module
    rt = _get_nvrtc_library()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC error {rc}")

    with torch.cuda.device(index):
        major, minor = torch.cuda.get_device_capability()
        flags = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false"]
        program = ct.c_void_p()
        check(rt.nvrtcCreateProgram(ct.byref(program), SOURCE.encode(), b"mask.cu", 0, None, None))

        def extract(size_fn, get_fn):
            size = ct.c_size_t()
            check(size_fn(program, ct.byref(size)))
            data = ct.create_string_buffer(size.value)
            check(get_fn(program, data))
            return data.value

        try:
            if rt.nvrtcCompileProgram(program, len(flags), (ct.c_char_p * len(flags))(*flags)):
                msg = extract(rt.nvrtcGetProgramLogSize, rt.nvrtcGetProgramLog)
                raise RuntimeError(msg.decode(errors="replace"))
            ptx = extract(rt.nvrtcGetPTXSize, rt.nvrtcGetPTX)
        finally:
            check(rt.nvrtcDestroyProgram(ct.byref(program)))
        names = ["masked_fwd", "masked_dx", "masked_dw"]
        module = _cuda_load_module(ptx, names)
        return tuple(module[k] for k in names)


@lru_cache(None)
def _driver():
    from torch.cuda._utils import _get_gpu_runtime_library
    return _get_gpu_runtime_library()


def _current_context():
    from torch.cuda._utils import _check_cuda
    handle = ct.c_void_p()
    _check_cuda(_driver().cuCtxGetCurrent(ct.byref(handle)))
    return handle.value


@contextmanager
def _backward_context(handle):
    # Autograd may dispatch the first backward on a thread with no driver
    # context. Use the forward context for the launches and restore the
    # worker's previous context even if a kernel launch fails.
    from torch.cuda._utils import _check_cuda
    if _current_context() == handle:
        yield
        return
    driver = _driver()
    _check_cuda(driver.cuCtxPushCurrent_v2(ct.c_void_p(handle)))
    try:
        yield
    finally:
        previous = ct.c_void_p()
        _check_cuda(driver.cuCtxPopCurrent_v2(ct.byref(previous)))


def _launch(fn, n, *args):
    fn(grid=(n, 1, 1), block=(256, 1, 1), args=list(args))


class _MaskedGN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, valid, eps):
        n, c, t = x.shape
        if (not x.is_cuda or min(n, c, t) < 1 or c % 8 or x.numel() >= 2**31
                or valid.dtype != torch.bool or valid.shape != (n, 1, t)
                or weight.shape != (c,) or bias.shape != (c,)
                or not all(v.dtype == torch.float32 for v in (x, weight, bias))
                or not all(v.device == x.device and v.is_contiguous() for v in (x, weight, bias, valid))):
            raise ValueError("Expected contiguous CUDA FP32 group8 inputs and boolean time mask")
        y, z = torch.empty_like(x), torch.empty_like(x)
        inv = x.new_empty((n, 8, 2))
        with torch.cuda.device(x.device):
            fwd, _, _ = _kernels(x.device.index)
            _launch(fwd, n * 8, x, weight, bias, valid, y, z, inv, t, c // 8, float(eps))
            ctx.driver_context = _current_context()
            if ctx.driver_context is None:
                raise RuntimeError("No CUDA context for masked normalization")
        ctx.save_for_backward(z, inv, weight, valid)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        z, inv, weight, valid = ctx.saved_tensors
        dy = dy.contiguous()
        n, c, t = z.shape
        dx = torch.empty_like(z)
        dw, db = z.new_empty((n, c)), z.new_empty((n, c))
        with torch.cuda.device(z.device), _backward_context(ctx.driver_context):
            _, gx, gw = _kernels(z.device.index)
            _launch(gx, n * 8, dy, z, inv, weight, valid, dx, t, c // 8)
            _launch(gw, n * c, dy, z, valid, dw, db, t, c)
        return dx, dw.sum(0), db.sum(0), None, None


def fused_norm(x, norm, valid):
    if norm.num_groups != 8 or not norm.affine:
        raise ValueError("Expected affine GroupNorm with eight groups")
    return _MaskedGN.apply(x.contiguous(), norm.weight, norm.bias, valid.contiguous(), norm.eps)
