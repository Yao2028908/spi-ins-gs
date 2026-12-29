// event_cuda.h — device-resident density event (upstream / InstantGS schedule).
//
// The host path for a density event is upstream_apply_event(): download the live gaussians + Adam +
// stats out of VRAM, run the selection / append / compaction serially on one core, then upload the
// result back. Measured on the 50-view insv set (n0 ~ 190k, 300 iterations) that applied maths costs
// ~0.43 s per structure event and ~0.22 s per long-axis event, i.e. ~1.3-1.9 s of the run, and the two
// transfers add another ~0.45 s.
//
// This module runs the same event against the already device-resident arrays: the arrays
// GpuUpstreamSession keeps between events (params, the six Adam slots, densify stats, frequency/probe
// accumulators) are reused in place, appended children are written into the pre-reserved headroom,
// and survivors are compacted with a device gather. The host only reads back a handful of counters
// plus, once, the post-event state it needs for logging / export.
#pragma once

#include "upstream.h"

// Plain view of the device-resident upstream state (owned by GpuUpstreamSession::Impl).
struct IgsEventDeviceState {
    int n = 0;       // live gaussians (updated in place by the event)
    int rest = 0;    // f_rest row length
    int cap = 0;     // allocated rows: appends must stay <= cap
    float* mean = nullptr;
    float* lscale = nullptr;
    float* quat = nullptr;
    float* opac = nullptr;
    float* fdc = nullptr;
    float* frest = nullptr;
    float* am[6] = {};
    float* av[6] = {};
    int* at[6] = {};
    int stride[6] = {3, 3, 4, 1, 3, 0};
    float* sacc = nullptr;
    float* saccabs = nullptr;
    int* sden = nullptr;
    unsigned char* sever = nullptr;
    int nfreq = 0;   // frequency accumulator rows (updated in place by the event)
    unsigned short* f_vc = nullptr;
    unsigned short* f_eh = nullptr;
    unsigned short* f_el = nullptr;
    unsigned short* f_sk = nullptr;
    unsigned short* f_ps = nullptr;
    unsigned short* f_ph = nullptr;
    float* f_plg = nullptr;
};

// Apply the density event scheduled at `iteration` (pl.event[iteration]) to the device state.
// Mirrors upstream_apply_event() + upstream_structure_densify() numerically. Writes the event counters
// to *res and the resulting live count to st->n. The Morton reorder that the host applies after a
// structure event is skipped: it only permutes rows, so no value changes.
// On failure returns false and sets *err; the caller must then fall back to the host path.
bool igs_event_cuda(IgsEventDeviceState* st, const UpstreamOpts& o, const UpstreamPlan& pl, int iteration,
                    UpstreamEventResult* res, const char** err, int* need_out);
