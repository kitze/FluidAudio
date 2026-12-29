#ifndef FASTCLUSTER_WRAPPER_H
#define FASTCLUSTER_WRAPPER_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Error codes returned by fastcluster wrapper.
typedef enum {
    FASTCLUSTER_WRAPPER_SUCCESS = 0,
    FASTCLUSTER_WRAPPER_INVALID_ARGUMENT = 1,
    FASTCLUSTER_WRAPPER_INDEX_OVERFLOW = 2,
    FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL = 3,
    FASTCLUSTER_WRAPPER_ALLOCATION_FAILURE = 4,
    FASTCLUSTER_WRAPPER_RUNTIME_ERROR = 5,
    FASTCLUSTER_WRAPPER_CANCELLED = 6,
    FASTCLUSTER_WRAPPER_UNKNOWN_ERROR = 255
} fastcluster_wrapper_status;

/// Compute centroid linkage dendrogram for the provided feature matrix.
///
/// - Parameters:
///   - data: Pointer to `pointCount * dimension` doubles laid out row-major.
///   - pointCount: Number of vectors (>= 1).
///   - dimension: Feature dimension (> 0).
///   - dendrogramOut: Output buffer receiving `(pointCount - 1) * 4` doubles in SciPy
///     linkage format (columns: left, right, distance, sample_count).
///   - dendrogramLength: Length of `dendrogramOut` in elements.
///   - isCancelled: Optional. Polled on the calling thread while clustering; returning true
///     stops the computation with `FASTCLUSTER_WRAPPER_CANCELLED`.
///
/// - Returns:
///   - `FASTCLUSTER_WRAPPER_SUCCESS` on success.
///   - One of the error codes above otherwise.
fastcluster_wrapper_status fastcluster_compute_centroid_linkage(
    const double *data,
    size_t pointCount,
    size_t dimension,
    double *dendrogramOut,
    size_t dendrogramLength,
    bool (*isCancelled)(void)
);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // FASTCLUSTER_WRAPPER_H
