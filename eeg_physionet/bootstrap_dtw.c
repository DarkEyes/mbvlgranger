/* Banded storage for the notebook's equal-length DTAIDistance recurrence.
   Match its pruning, root-distance comparisons and diagonal/up/left ties. */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static double cell(const double *values, int n, int row, int col, int w) {
    if (row < 0 || col < 0 || row > n || col > n || abs(row - col) >= w)
        return INFINITY;
    return values[(size_t)row * (2*w - 1) + col - row + w - 1];
}

int banded_path(const double *y, const double *x, int n, int w,
                double max_cost, int *yi, int *xi) {
    const int stride = 2*w - 1;
    const size_t count = (size_t)(n + 1) * stride;
    double *values = malloc(count * sizeof(*values));
    if (values == NULL) return -1;
    for (size_t k = 0; k < count; ++k) values[k] = INFINITY;
    values[w - 1] = 0.0;
    int sc = 0, ec = 0;
    for (int i = 0; i < n; ++i) {
        int start = i - w + 1 > sc ? i - w + 1 : sc;
        int end = i + w < n ? i + w : n;
        int smaller = 0, next = i;
        for (int j = start; j < end; ++j) {
            const double delta = y[i] - x[j];
            const double best = fmin(cell(values,n,i,j,w),
                fmin(cell(values,n,i,j+1,w), cell(values,n,i+1,j,w)));
            const double score = delta*delta + best;
            values[(size_t)(i+1) * stride + (j-i) + w - 1] = score;
            if (score > max_cost) {
                if (!smaller) sc = j + 1;
                if (j >= ec) break;
            } else {
                smaller = 1;
                next = j + 1;
            }
        }
        ec = next;
    }
    int i = n, j = n, len = 0;
    while (i > 0 && j > 0) {
        yi[len] = i - 1;
        xi[len] = j - 1;
        ++len;
        const double diag = sqrt(cell(values,n,i-1,j-1,w));
        const double up = sqrt(cell(values,n,i-1,j,w));
        const double left = sqrt(cell(values,n,i,j-1,w));
        if (diag <= up && diag <= left) { --i; --j; }
        else if (up <= left) { --i; }
        else { --j; }
    }
    free(values);
    return len;
}
