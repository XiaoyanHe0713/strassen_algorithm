/* Depth-first bilinear products over the caller's DGEMM and memory arena.
   No BLAS linkage, heap allocation, global mutable state, or special ISA. */
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
int DllMainCRTStartup(void *module, unsigned long reason, void *reserved)
{
    (void)module; (void)reason; (void)reserved;
    return 1;
}
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef struct {
    int p, q, r, rank;
    const int *u, *v, *w;
} scheme;

typedef void (*gemm64)(int, int, int, int64_t, int64_t, int64_t,
    double, const double *, int64_t, const double *, int64_t,
    double, double *, int64_t);
typedef void (*gemm32)(int, int, int, int, int, int,
    double, const double *, int, const double *, int, double, double *, int);

typedef struct { const double *data; int stride; } read_matrix;

/* A term is a signed (1 + row-major block index); W uses bit 8 of the
   magnitude to mark the first contribution to that output block. */
static ptrdiff_t block_offset(int term, int cols, int height, int width, int stride)
{
    int index = ((term > 0 ? term : -term) & 255) - 1;
    return (ptrdiff_t)(index/cols) * height * stride + (index%cols)*width;
}

static void update(double *restrict target, int ld, const double *restrict source,
                   int ls, int rows, int cols, int sign, int first)
{
    for (int i=0; i<rows; ++i) {
        double *dst = target + (ptrdiff_t)i*ld;
        const double *src = source + (ptrdiff_t)i*ls;
        if (first && sign > 0)
            for (int j=0; j<cols; ++j) dst[j] = src[j];
        else if (first)
            for (int j=0; j<cols; ++j) dst[j] = -src[j];
        else if (sign > 0)
            for (int j=0; j<cols; ++j) dst[j] += src[j];
        else
            for (int j=0; j<cols; ++j) dst[j] -= src[j];
    }
}

static read_matrix form(const int *terms, read_matrix source, int cols,
                        int h, int w, double *buffer)
{
    int count = terms[0];
    const double *first = source.data + block_offset(terms[1],cols,h,w,source.stride);
    if (count == 1 && terms[1] > 0)
        return (read_matrix){first,source.stride};
    if (count == 1) {
        update(buffer,w,first,source.stride,h,w,-1,1);
        return (read_matrix){buffer,w};
    }
    const double *second = source.data + block_offset(terms[2],cols,h,w,source.stride);
    for (int i=0; i<h; ++i) {
        const double *x = first + (ptrdiff_t)i*source.stride;
        const double *y = second + (ptrdiff_t)i*source.stride;
        double *d = buffer + (ptrdiff_t)i*w;
        if (terms[1]>0 && terms[2]>0)
            for (int j=0; j<w; ++j) d[j] = x[j]+y[j];
        else if (terms[1]>0)
            for (int j=0; j<w; ++j) d[j] = x[j]-y[j];
        else if (terms[2]>0)
            for (int j=0; j<w; ++j) d[j] = y[j]-x[j];
        else
            for (int j=0; j<w; ++j) d[j] = -x[j]-y[j];
    }
    for (int t=3; t<=count; ++t) {
        const double *next = source.data + block_offset(terms[t],cols,h,w,source.stride);
        update(buffer,w,next,source.stride,h,w,terms[t],0);
    }
    return (read_matrix){buffer,w};
}

static void visit(const scheme *word, int depth, read_matrix a, read_matrix b,
                  double *c, int ldc, int m, int k, int n, double *arena,
                  void *blas, int wide)
{
    if (!depth) {
        /* CBLAS row-major, NoTrans, NoTrans. */
        if (wide) ((gemm64)blas)(101,111,111,m,n,k,1.0,a.data,a.stride,
                                b.data,b.stride,0.0,c,ldc);
        else ((gemm32)blas)(101,111,111,m,n,k,1.0,a.data,a.stride,
                            b.data,b.stride,0.0,c,ldc);
        return;
    }
    int h=m/word->p, inner=k/word->q, w=n/word->r;
    double *left = arena;
    double *right = left + (ptrdiff_t)h*inner;
    double *product = right + (ptrdiff_t)inner*w;
    double *rest = product + (ptrdiff_t)h*w;
    for (int t=0; t<word->rank; ++t) {
        const int *u = word->u + t*(1 + word->p*word->q);
        const int *v = word->v + t*(1 + word->q*word->r);
        const int *out = word->w + t*(1 + word->p*word->r);
        read_matrix x = form(u,a,word->q,h,inner,left);
        read_matrix y = form(v,b,word->r,inner,w,right);
        visit(word+1,depth-1,x,y,product,w,h,inner,w,rest,blas,wide);
        for (int j=1; j<=out[0]; ++j) {
            int term = out[j];
            int first = (term>0 ? term : -term) & 256;
            double *dst = c + block_offset(term,word->r,h,w,ldc);
            update(dst,ldc,product,w,h,w,term,first);
        }
    }
}

EXPORT void stream_word(const scheme *word, int depth, const double *a,
                        const double *b, double *c, int m, int k, int n,
                        double *arena, void *blas, int wide)
{
    visit(word,depth,(read_matrix){a,k},(read_matrix){b,n},c,n,m,k,n,arena,blas,wide);
}
