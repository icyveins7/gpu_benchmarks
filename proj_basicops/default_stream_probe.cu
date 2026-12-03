/*
This was simply to test a weird visual 'discrepancy' I was seeing insight the
Nsight Profiler GUI. If all kernels/operations are on one stream, there isn't a
'Stream' row under the device. Clicking the individual kernels shows that the
kernel is still launched on a stream (and also shows you if it's the default
stream).

So the fact that the 'Stream' row is not shown
does not mean that the profiler didn't collect the stream!
*/

#include <cuda_runtime.h>

#include <thrust/device_vector.h>

#include <cstdio>

int main() {
  thrust::device_vector<int> values(1U << 20);

  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    return 1;
  }

  std::printf("Initialized %zu integers\n", values.size());
  return 0;
}
