/* FP64 panel packing + 4x8 AVX2 microkernel used by both algorithms.
 * A, B and C are row-major. A worker owns [row0,row1) of each output quadrant.
 * Signs in the Strassen table encode signed, one-based quadrants, in row order.
 * No whole operand sums or product matrices are materialized. */
#include <immintrin.h>
#include <stddef.h>

#ifdef _WIN32
# define API __declspec(dllexport)
int DllMainCRTStartup(void *module, unsigned long reason, void *reserved) {
    (void)module; (void)reason; (void)reserved; return 1;
}
#else
# define API
#endif

enum { MC = 64, KC = 96, NC = 64 };
typedef struct { int a, a2, b, b2, c, c2; } Product;
static const Product seven[] = {
    {1, 4, 1, 4, 1, 4}, {3, 4, 1, 0, 3,-4}, {1, 0, 2,-4, 2, 4},
    {4, 0, 3,-1, 1, 3}, {1, 2, 4, 0,-1, 2}, {3,-1, 1, 2, 4, 0},
    {2,-4, 3, 4, 1, 0}
};
static int min_i(int a, int b) { return a < b ? a : b; }
static size_t offset(int q, int rows, int cols, int stride) {
    int index = (q < 0 ? -q : q) - 1;
    return (size_t)(index / 2) * rows * stride + (index % 2) * (size_t)cols;
}

static void pack(const double *first, const double *second, int sign,
                 int rows, int cols, int stride, int packed_stride, double *out) {
    for (int i = 0; i < rows; ++i) {
        if (!second) {
            for (int j = 0; j < cols; ++j) out[j] = first[j];
        } else if (sign > 0) {
            for (int j = 0; j < cols; ++j) out[j] = first[j] + second[j];
        } else {
            for (int j = 0; j < cols; ++j) out[j] = first[j] - second[j];
        }
        first += stride;
        if (second) second += stride;
        out += packed_stride;
    }
}
static void update(double *c, int s, __m256d v) {
    __m256d old = _mm256_loadu_pd(c);
    _mm256_storeu_pd(c, s > 0 ? _mm256_add_pd(old,v) : _mm256_sub_pd(old,v));
}
static void compute(const double *a, const double *b, int im, int kn, int jn,
                    double *c, int s, double *d, int t, int stride) {
    for (int i = 0; i < im; i += 4) {
        for (int j = 0; j < jn; j += 8) {
            if (i+4 <= im && j+8 <= jn) {
                __m256d lo[4], hi[4];
                for (int r=0; r<4; ++r) lo[r]=hi[r]=_mm256_setzero_pd();
                for (int k=0; k<kn; ++k) {
                    __m256d x=_mm256_loadu_pd(b+k*NC+j), y=_mm256_loadu_pd(b+k*NC+j+4);
                    for (int r=0; r<4; ++r) {
                        __m256d l=_mm256_broadcast_sd(a+(i+r)*KC+k);
                        lo[r]=_mm256_fmadd_pd(l,x,lo[r]); hi[r]=_mm256_fmadd_pd(l,y,hi[r]);
                    }
                }
                for (int r=0; r<4; ++r) {
                    size_t ix=(size_t)(i+r)*stride+j;
                    update(c+ix,s,lo[r]); update(c+ix+4,s,hi[r]);
                    if (d) { update(d+ix,t,lo[r]); update(d+ix+4,t,hi[r]); }
                }
            } else {
                for (int r=i; r<min_i(im,i+4); ++r)
                  for (int l=j; l<min_i(jn,j+8); ++l) {
                    double val=0.0;
                    for (int k=0; k<kn; ++k) val += a[r*KC+k]*b[k*NC+l];
                    size_t ix=(size_t)r*stride+l;
                    c[ix] += s > 0 ? val : -val;
                    if (d) d[ix] += t > 0 ? val : -val;
                  }
            }
        }
    }
}

API int panel_doubles(void) { return MC*KC + NC*KC; }
API void packed_product(const double *A, const double *B, double *C,
                        int m, int k, int n, int rank7, int row0, int row1,
                        double *scratch) {
    int rows=rank7?m/2:m, cols=rank7?n/2:n, inner=rank7?k/2:k;
    double *pa=scratch, *pb=scratch+MC*KC;
    for (int i=row0; i<row1; ++i) for (int j=0; j<n; ++j) {
        C[(size_t)i*n+j]=0;
        if (rank7) C[(size_t)(i+rows)*n+j]=0;
    }
    for (int t=0; t<(rank7?7:1); ++t) {
        Product q=rank7?seven[t]:(Product){1,0,1,0,1,0};
        const double *a=A+offset(q.a,rows,inner,k), *b=B+offset(q.b,inner,cols,n);
        const double *a2=q.a2?A+offset(q.a2,rows,inner,k):NULL;
        const double *b2=q.b2?B+offset(q.b2,inner,cols,n):NULL;
        double *c=C+offset(q.c,rows,cols,n), *d=q.c2?C+offset(q.c2,rows,cols,n):NULL;
        for (int j=0; j<cols; j+=NC) for (int p=0; p<inner; p+=KC) {
            int jn=min_i(NC,cols-j), kn=min_i(KC,inner-p);
            size_t bo=(size_t)p*n+j;
            pack(b+bo,b2?b2+bo:NULL,q.b2,kn,jn,n,NC,pb);
            for (int i=row0; i<row1; i+=MC) {
                int im=min_i(MC,row1-i);
                size_t ao=(size_t)i*k+p, co=(size_t)i*n+j;
                pack(a+ao,a2?a2+ao:NULL,q.a2,im,kn,k,KC,pa);
                compute(pa,pb,im,kn,jn,c+co,q.c,d?d+co:NULL,q.c2,n);
            }
        }
    }
}
