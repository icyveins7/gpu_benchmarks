/*
 * 2 GiB pageable H2D experiment (2026-11-30)
 * Host: 2x Intel Xeon Gold 6338T, 251 GiB RAM.
 * GPU: NVIDIA A10 (23028 MiB), PCIe 4 x16 max, driver 535.230.02;
 * CUDA toolkit 12.3.
 *
 * Median wall time (ms) of 20 iterations per row, through stream completion.
 * Allocations and validation are excluded. Direct uses one pageable H2D copy;
 * serial staging copies each batch to pinned memory then waits for its H2D;
 * pipelining alternates two preallocated, batch-sized pinned buffers.
 *
 * Batch    Direct   Serial staged   Pipelined staged   Pipeline CPU copy
 *  1 MiB    233.1      291.6             239.0               231.8
 *  2 MiB    228.1      267.3             212.7               208.8
 *  4 MiB    247.5      293.1             228.5               226.0
 *  8 MiB    228.7      279.0             175.3               173.8
 * 16 MiB    201.0      275.0             199.0               197.7
 * 32 MiB    223.9      260.2             181.4               179.7
 *
 * A repeat at 32 MiB gave direct 235.2 ms vs pipelined 170.4 ms.
 * Results vary, and 16 MiB was only roughly tied in this sweep, but a tuned
 * small pinned staging buffer can beat direct pageable H2D for large arrays
 * by overlapping the CPU copy with the previous batch's device transfer.
 * Reproduce: pageable_vs_staged_h2d 2048 20 33554432
 * Omitting batch_bytes (or passing -1) uses a single full-size batch.
 */
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

struct Timing {
  double total_ms;
  double stage_ms;
  double api_ms;
};

Timing copy_to_device(bool staged, unsigned char *device,
                      const unsigned char *pageable, unsigned char *pinned,
                      size_t bytes, cudaStream_t stream) {
  const auto start = Clock::now();
  if (staged)
    std::memcpy(pinned, pageable, bytes);
  const auto staged_at = Clock::now();
  check(cudaMemcpyAsync(device, staged ? pinned : pageable, bytes,
                        cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync");
  const auto submitted_at = Clock::now();
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  const auto done = Clock::now();
  return {milliseconds(start, done), milliseconds(start, staged_at),
          milliseconds(staged_at, submitted_at)};
}

Timing copy_staged_batched(bool pipelined, unsigned char *device,
                           const unsigned char *pageable,
                           unsigned char *pinned[2], size_t bytes,
                           size_t batch_bytes, cudaStream_t stream,
                           cudaEvent_t ready[2]) {
  const auto start = Clock::now();
  double stage_ms = 0;
  bool in_flight[2] = {false, false};
  size_t batch = 0;
  for (size_t offset = 0; offset < bytes; ++batch) {
    const size_t slot = pipelined ? batch % 2 : 0;
    // A pinned slot cannot be overwritten until its prior H2D completes.
    if (pipelined && in_flight[slot])
      check(cudaEventSynchronize(ready[slot]), "cudaEventSynchronize");
    const size_t chunk = std::min(batch_bytes, bytes - offset);
    const auto stage_start = Clock::now();
    std::memcpy(pinned[slot], pageable + offset, chunk);
    stage_ms += milliseconds(stage_start, Clock::now());
    check(cudaMemcpyAsync(device + offset, pinned[slot], chunk,
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync");
    if (pipelined) {
      check(cudaEventRecord(ready[slot], stream), "cudaEventRecord");
      in_flight[slot] = true;
    } else {
      check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
    offset += chunk;
  }
  if (pipelined)
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  return {milliseconds(start, Clock::now()), stage_ms, 0};
}

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const size_t middle = samples.size() / 2;
  return samples.size() % 2 ? samples[middle]
                            : (samples[middle - 1] + samples[middle]) / 2;
}

size_t positive_number(const char *arg) {
  size_t parsed = 0;
  const auto value = std::stoull(arg, &parsed);
  if (arg[0] == '-' || parsed != std::strlen(arg) || value == 0)
    throw std::invalid_argument("expected a positive integer");
  return value;
}

int main(int argc, char *argv[]) {
  if (argc > 4) {
    std::fprintf(stderr, "Usage: %s [size_MiB] [iterations] [batch_bytes=-1]\n",
                 argv[0]);
    return 1;
  }

  try {
    const size_t iterations = argc > 2 ? positive_number(argv[2]) : 20;
    const std::vector<size_t> sizes =
        argc > 1 ? std::vector<size_t>{positive_number(argv[1])}
                 : std::vector<size_t>{1, 16, 64, 256};
    const bool batched = argc > 3 && std::strcmp(argv[3], "-1") != 0;
    const size_t requested_batch = batched ? positive_number(argv[3]) : 0;

    cudaDeviceProp props;
    check(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");
    std::printf("GPU: %s; median of %zu runs; wall time through stream completion\n",
                props.name, iterations);
    std::printf("Allocations and validation excluded from timings\n");
    if (batched) {
      std::printf("Batch: %zu bytes; CPU memcpy can overlap pinned H2D\n",
                  requested_batch);
      std::printf("MiB  direct total  serial staged  pipelined staged  "
                  "pipeline CPU copy  pipeline/direct\n");
      std::printf("          (ms)           (ms)              (ms)  "
                  "             (ms)           (ratio)\n");
    } else {
      std::printf("MiB  direct total  direct API  staged total  pageable->pinned  "
                  "pinned->device  staged/direct\n");
      std::printf("          (ms)        (ms)         (ms)              (ms)  "
                  "           (ms)       (ratio)\n");
    }

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");

    for (size_t mib : sizes) {
      if (mib > std::numeric_limits<size_t>::max() / (1024 * 1024))
        throw std::invalid_argument("size_MiB is too large");
      const size_t bytes = mib * 1024 * 1024;
      if (batched && requested_batch > bytes)
        throw std::invalid_argument("batch_bytes exceeds total size");
      const size_t batch_bytes = batched ? requested_batch : bytes;
      std::vector<unsigned char> pageable(bytes, 0x5a);
      std::vector<unsigned char> result(bytes);
      unsigned char *pinned[2] = {nullptr, nullptr};
      unsigned char *device = nullptr;
      check(cudaMallocHost(reinterpret_cast<void **>(&pinned[0]), batch_bytes),
            "cudaMallocHost");
      cudaEvent_t ready[2] = {};
      if (batched) {
        if (batch_bytes < bytes)
          check(cudaMallocHost(reinterpret_cast<void **>(&pinned[1]),
                               batch_bytes),
                "cudaMallocHost");
        for (auto &event : ready)
          check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                "cudaEventCreateWithFlags");
      }
      check(cudaMalloc(reinterpret_cast<void **>(&device), bytes), "cudaMalloc");

      // Clear the destination so verification detects a skipped batch.
      for (int mode = 0; mode < (batched ? 3 : 2); ++mode) {
        check(cudaMemsetAsync(device, 0, bytes, stream), "cudaMemsetAsync");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        if (mode == 0)
          copy_to_device(false, device, pageable.data(), pinned[0], bytes,
                         stream);
        else if (batched)
          copy_staged_batched(mode == 2, device, pageable.data(), pinned, bytes,
                              batch_bytes, stream, ready);
        else
          copy_to_device(true, device, pageable.data(), pinned[0], bytes,
                         stream);
        check(cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy (validation)");
        if (result != pageable)
          throw std::runtime_error("H2D data mismatch");
      }

      if (batched) {
        std::vector<double> direct_total, serial_total, pipeline_total,
            pipeline_cpu;
        for (size_t i = 0; i < iterations; ++i) {
          // Rotate order to avoid always running the same path first.
          for (size_t j = 0; j < 3; ++j) {
            const size_t mode = (i + j) % 3;
            if (mode == 0) {
              direct_total.push_back(
                  copy_to_device(false, device, pageable.data(), pinned[0],
                                 bytes, stream)
                      .total_ms);
            } else {
              const Timing t = copy_staged_batched(
                  mode == 2, device, pageable.data(), pinned, bytes,
                  batch_bytes, stream, ready);
              if (mode == 1)
                serial_total.push_back(t.total_ms);
              else {
                pipeline_total.push_back(t.total_ms);
                pipeline_cpu.push_back(t.stage_ms);
              }
            }
          }
        }
        const double direct = median(direct_total);
        const double pipeline = median(pipeline_total);
        std::printf("%3zu %13.3f %15.3f %18.3f %19.3f %17.3f\n", mib, direct,
                    median(serial_total), pipeline, median(pipeline_cpu),
                    pipeline / direct);
      } else {
        std::vector<double> direct_total, direct_api, staged_total, stage_cpu,
            pinned_h2d;
        for (size_t i = 0; i < iterations; ++i) {
          // Alternate order to reduce systematic first/second-run bias.
          for (bool staged : {i % 2 != 0, i % 2 == 0}) {
            const Timing t = copy_to_device(
                staged, device, pageable.data(), pinned[0], bytes, stream);
            if (staged) {
              staged_total.push_back(t.total_ms);
              stage_cpu.push_back(t.stage_ms);
              pinned_h2d.push_back(t.total_ms - t.stage_ms);
            } else {
              direct_total.push_back(t.total_ms);
              direct_api.push_back(t.api_ms);
            }
          }
        }
        const double direct = median(direct_total);
        const double staged = median(staged_total);
        std::printf("%3zu %13.3f %11.3f %13.3f %17.3f %16.3f %14.3f\n",
                    mib, direct, median(direct_api), staged, median(stage_cpu),
                    median(pinned_h2d), staged / direct);
      }

      check(cudaFree(device), "cudaFree");
      for (auto &event : ready)
        if (event)
          check(cudaEventDestroy(event), "cudaEventDestroy");
      if (pinned[1])
        check(cudaFreeHost(pinned[1]), "cudaFreeHost");
      check(cudaFreeHost(pinned[0]), "cudaFreeHost");
    }
    check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
