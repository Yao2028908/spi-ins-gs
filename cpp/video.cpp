// Direct video input: minimal MP4 (ISO BMFF) demuxer for HEVC tracks (.insv / .mp4), NVDEC decode
// through the driver's nvcuvid.dll (loaded dynamically), and CUDA resampling into GPU-resident
// grayscale frames. No external libraries; keeps the executable single-file and dependency-free.
#include "video.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// NVDEC (nvcuvid) headers from nv-codec-headers. They expect CUDA driver types; define the few used.
#ifndef CUDAAPI
#if defined(_WIN32)
#define CUDAAPI __stdcall
#else
#define CUDAAPI
#endif
#endif
typedef int CUresult;
#ifndef CUDA_SUCCESS
#define CUDA_SUCCESS 0
#endif
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUstream_st *CUstream;
typedef struct CUarray_st *CUarray;

#include "nvcodec/dynlink_cuviddec.h"
#include "nvcodec/dynlink_nvcuvid.h"

namespace fsfm {
namespace {

// ------------------------------------------------------------------ dynamic loader

void *lib_open(const char *name) {
#ifdef _WIN32
  return (void *)LoadLibraryA(name);
#else
  return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}
void *lib_sym(void *h, const char *name) {
#ifdef _WIN32
  return (void *)GetProcAddress((HMODULE)h, name);
#else
  return dlsym(h, name);
#endif
}

template <class Fn>
Fn sym_as(void *h, const char *name) {
  void *p = lib_sym(h, name);
  if (!p)
    throw std::runtime_error(std::string("missing symbol: ") + name);
  return (Fn)p;
}

typedef CUresult(CUDAAPI *PFN_cuCtxGetCurrent)(CUcontext *);
typedef CUresult(CUDAAPI *PFN_cuGetErrorString)(CUresult, const char **);

struct NvFns {
  void *hCuvid = nullptr;
  void *hCuda = nullptr;
  tcuvidCreateVideoParser *createParser = nullptr;
  tcuvidDestroyVideoParser *destroyParser = nullptr;
  tcuvidParseVideoData *parseVideoData = nullptr;
  tcuvidCreateDecoder *createDecoder = nullptr;
  tcuvidDestroyDecoder *destroyDecoder = nullptr;
  tcuvidDecodePicture *decodePicture = nullptr;
  tcuvidMapVideoFrame64 *mapFrame = nullptr;
  tcuvidUnmapVideoFrame64 *unmapFrame = nullptr;
  tcuvidCtxLockCreate *ctxLockCreate = nullptr;
  tcuvidCtxLockDestroy *ctxLockDestroy = nullptr;
  PFN_cuCtxGetCurrent ctxGetCurrent = nullptr;
  PFN_cuGetErrorString errString = nullptr;

  void load() {
    if (hCuvid)
      return;
#ifdef _WIN32
    hCuda = lib_open("nvcuda.dll");
    hCuvid = lib_open("nvcuvid.dll");
#else
    hCuda = lib_open("libcuda.so.1");
    hCuvid = lib_open("libnvcuvid.so.1");
#endif
    if (!hCuda)
      throw std::runtime_error("cannot load CUDA driver library (nvcuda.dll / libcuda.so.1)");
    if (!hCuvid)
      throw std::runtime_error("NVDEC not available: cannot load nvcuvid.dll / libnvcuvid.so.1");
    createParser = sym_as<tcuvidCreateVideoParser *>(hCuvid, "cuvidCreateVideoParser");
    destroyParser = sym_as<tcuvidDestroyVideoParser *>(hCuvid, "cuvidDestroyVideoParser");
    parseVideoData = sym_as<tcuvidParseVideoData *>(hCuvid, "cuvidParseVideoData");
    createDecoder = sym_as<tcuvidCreateDecoder *>(hCuvid, "cuvidCreateDecoder");
    destroyDecoder = sym_as<tcuvidDestroyDecoder *>(hCuvid, "cuvidDestroyDecoder");
    decodePicture = sym_as<tcuvidDecodePicture *>(hCuvid, "cuvidDecodePicture");
    mapFrame = sym_as<tcuvidMapVideoFrame64 *>(hCuvid, "cuvidMapVideoFrame64");
    unmapFrame = sym_as<tcuvidUnmapVideoFrame64 *>(hCuvid, "cuvidUnmapVideoFrame64");
    ctxLockCreate = sym_as<tcuvidCtxLockCreate *>(hCuvid, "cuvidCtxLockCreate");
    ctxLockDestroy = sym_as<tcuvidCtxLockDestroy *>(hCuvid, "cuvidCtxLockDestroy");
    ctxGetCurrent = sym_as<PFN_cuCtxGetCurrent>(hCuda, "cuCtxGetCurrent");
    errString = (PFN_cuGetErrorString)lib_sym(hCuda, "cuGetErrorString");
  }
};

std::string cu_err(const NvFns &fn, CUresult r) {
  const char *s = nullptr;
  if (fn.errString)
    fn.errString(r, &s);
  char buf[64];
  snprintf(buf, sizeof(buf), "CUresult %d", (int)r);
  return s ? std::string(s) : std::string(buf);
}

// ------------------------------------------------------------------ MP4 demuxer

inline uint32_t u16(const uint8_t *p) { return ((uint32_t)p[0] << 8) | (uint32_t)p[1]; }
inline uint32_t u32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
inline uint64_t u64(const uint8_t *p) { return ((uint64_t)u32(p) << 32) | (uint64_t)u32(p + 4); }
inline uint32_t tag4(const uint8_t *p) {
  uint32_t t;
  memcpy(&t, p, 4);
  return t;
}
inline bool tag_is(uint32_t t, const char *s) { return memcmp(&t, s, 4) == 0; }

template <class F> void each_box(const uint8_t *p, size_t n, F fn) {
  size_t off = 0;
  while (off + 8 <= n) {
    uint64_t sz = u32(p + off);
    uint32_t type = tag4(p + off + 4);
    size_t hdr = 8;
    if (sz == 1) {
      if (off + 16 > n)
        break;
      sz = u64(p + off + 8);
      hdr = 16;
    } else if (sz == 0) {
      sz = n - off;
    }
    if (sz < hdr || off + sz > n)
      break;
    fn(type, p + off + hdr, (size_t)sz - hdr);
    off += (size_t)sz;
  }
}

struct Track {
  int id = 0;
  int width = 0, height = 0;
  uint32_t timescale = 0;
  uint64_t duration = 0;
  uint32_t nal_len = 4;
  int bitdepth = 8;
  bool hevc = false;
  double fps = 0.0;
  std::vector<std::vector<uint8_t>> params; // VPS / SPS / PPS NAL units
  std::vector<uint32_t> sizes;
  std::vector<uint64_t> offsets;
};

void parse_hvcc(const uint8_t *p, size_t n, Track &tr) {
  if (n < 23)
    return;
  tr.bitdepth = 8 + (int)(p[17] & 7);
  tr.nal_len = (uint32_t)(p[21] & 3) + 1;
  size_t pos = 23;
  int narr = p[22];
  for (int a = 0; a < narr && pos + 3 <= n; a++) {
    int nal_type = p[pos] & 0x3f;
    int num = (int)u16(p + pos + 1);
    pos += 3;
    for (int k = 0; k < num && pos + 2 <= n; k++) {
      int len = (int)u16(p + pos);
      pos += 2;
      if (pos + len > n)
        return;
      if (nal_type == 32 || nal_type == 33 || nal_type == 34)
        tr.params.emplace_back(p + pos, p + pos + len);
      pos += len;
    }
  }
}

void parse_stbl(const uint8_t *p, size_t n, Track &tr) {
  struct Sc {
    uint32_t first, spc;
  };
  std::vector<Sc> stsc;
  std::vector<uint64_t> chunks;
  std::vector<uint32_t> sizes;
  uint64_t total_samp = 0, total_dur = 0;
  each_box(p, n, [&](uint32_t type, const uint8_t *q, size_t qn) {
    if (tag_is(type, "stsd")) {
      if (qn < 8)
        return;
      uint32_t cnt = u32(q + 4);
      size_t off = 8;
      for (uint32_t i = 0; i < cnt && off + 8 <= qn; i++) {
        uint32_t esz = u32(q + off);
        if (esz < 8 || off + esz > qn)
          break;
        uint32_t fmt = tag4(q + off + 4);
        if (tag_is(fmt, "hvc1") || tag_is(fmt, "hev1")) {
          if (esz >= 86) {
            tr.hevc = true;
            int w = (int)u16(q + off + 32), h = (int)u16(q + off + 34);
            if (w > 0 && h > 0) {
              tr.width = w;
              tr.height = h;
            }
            size_t coff = off + 86;
            each_box(q + coff, off + esz - coff, [&](uint32_t ct, const uint8_t *cq, size_t cqn) {
              if (tag_is(ct, "hvcC"))
                parse_hvcc(cq, cqn, tr);
            });
          }
        }
        off += esz;
      }
    } else if (tag_is(type, "stts")) {
      if (qn < 8)
        return;
      uint32_t ec = u32(q + 4);
      for (uint32_t i = 0; i < ec && 8 + (size_t)i * 8 + 8 <= qn; i++) {
        uint32_t c = u32(q + 8 + i * 8), d = u32(q + 12 + i * 8);
        total_samp += c;
        total_dur += (uint64_t)c * d;
      }
    } else if (tag_is(type, "stsc")) {
      if (qn < 8)
        return;
      uint32_t ec = u32(q + 4);
      for (uint32_t i = 0; i < ec && 8 + (size_t)i * 12 + 12 <= qn; i++)
        stsc.push_back({u32(q + 8 + i * 12), u32(q + 12 + i * 12)});
    } else if (tag_is(type, "stsz")) {
      if (qn < 12)
        return;
      uint32_t cst = u32(q + 4), cnt = u32(q + 8);
      sizes.assign(cnt, cst);
      if (cst == 0) {
        for (uint32_t i = 0; i < cnt && 12 + (size_t)i * 4 + 4 <= qn; i++)
          sizes[i] = u32(q + 12 + i * 4);
      }
    } else if (tag_is(type, "stco")) {
      if (qn < 8)
        return;
      uint32_t ec = u32(q + 4);
      for (uint32_t i = 0; i < ec && 8 + (size_t)i * 4 + 4 <= qn; i++)
        chunks.push_back(u32(q + 8 + i * 4));
    } else if (tag_is(type, "co64")) {
      if (qn < 8)
        return;
      uint32_t ec = u32(q + 4);
      for (uint32_t i = 0; i < ec && 8 + (size_t)i * 8 + 8 <= qn; i++)
        chunks.push_back(u64(q + 8 + i * 8));
    }
  });
  if (!stsc.empty() && !chunks.empty() && !sizes.empty()) {
    tr.sizes.clear();
    tr.offsets.clear();
    size_t si = 0;
    for (size_t ci = 0; ci < chunks.size() && si < sizes.size(); ci++) {
      uint32_t cnum = (uint32_t)ci + 1;
      size_t ei = 0;
      while (ei + 1 < stsc.size() && stsc[ei + 1].first <= cnum)
        ei++;
      if (stsc[ei].first > cnum)
        continue;
      uint64_t off = chunks[ci];
      for (uint32_t k = 0; k < stsc[ei].spc && si < sizes.size(); k++) {
        tr.sizes.push_back(sizes[si]);
        tr.offsets.push_back(off);
        off += sizes[si];
        si++;
      }
    }
  }
  if (tr.timescale > 0 && total_dur > 0)
    tr.fps = (double)total_samp * (double)tr.timescale / (double)total_dur;
}

void parse_mdia(const uint8_t *p, size_t n, Track &tr) {
  bool video = false;
  each_box(p, n, [&](uint32_t type, const uint8_t *q, size_t qn) {
    if (tag_is(type, "mdhd")) {
      if (qn < 20)
        return;
      if (q[0] == 1) {
        if (qn >= 30) {
          tr.timescale = u32(q + 20);
          tr.duration = u64(q + 24);
        }
      } else {
        tr.timescale = u32(q + 12);
        tr.duration = u32(q + 16);
      }
    } else if (tag_is(type, "hdlr")) {
      if (qn >= 12)
        video = tag_is(tag4(q + 8), "vide");
    } else if (tag_is(type, "minf")) {
      each_box(q, qn, [&](uint32_t t2, const uint8_t *s, size_t sn) {
        if (tag_is(t2, "stbl"))
          parse_stbl(s, sn, tr);
      });
    }
  });
  tr.hevc = tr.hevc && video;
}

void parse_trak(const uint8_t *p, size_t n, std::vector<Track> &out) {
  Track tr;
  each_box(p, n, [&](uint32_t type, const uint8_t *q, size_t qn) {
    if (tag_is(type, "tkhd")) {
      if (qn < 12)
        return;
      if (q[0] == 1 && qn >= 36)
        tr.id = (int)u32(q + 20);
      else if (qn >= 24)
        tr.id = (int)u32(q + 12);
      if (qn >= 8) {
        int w = (int)(u32(q + qn - 8) >> 16), h = (int)(u32(q + qn - 4) >> 16);
        if (w > 0 && h > 0 && (tr.width == 0 || tr.height == 0)) {
          tr.width = w;
          tr.height = h;
        }
      }
    } else if (tag_is(type, "mdia")) {
      parse_mdia(q, qn, tr);
    }
  });
  if (tr.hevc)
    out.push_back(std::move(tr));
}

void parse_moov(const uint8_t *p, size_t n, std::vector<Track> &tracks) {
  each_box(p, n, [&](uint32_t type, const uint8_t *q, size_t qn) {
    if (tag_is(type, "trak"))
      parse_trak(q, qn, tracks);
  });
}

void parse_mp4(const std::string &path, std::vector<Track> &tracks) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open video file: " + path);
  f.seekg(0, std::ios::end);
  uint64_t fsize = (uint64_t)f.tellg();
  f.seekg(0, std::ios::beg);
  uint64_t pos = 0;
  bool got_moov = false;
  while (pos + 8 <= fsize) {
    uint8_t hdr[16] = {};
    f.seekg((std::streamoff)pos);
    if (!f.read((char *)hdr, 8))
      break;
    uint64_t sz = u32(hdr);
    uint32_t typ = tag4(hdr + 4);
    uint64_t payload = pos + 8;
    if (sz == 1) {
      if (!f.read((char *)hdr + 8, 8))
        break;
      sz = u64(hdr + 8);
      payload = pos + 16;
    } else if (sz == 0) {
      sz = fsize - pos;
    }
    if (sz < payload - pos || pos + sz > fsize)
      break;
    if (tag_is(typ, "moov")) {
      size_t len = (size_t)(sz - (payload - pos));
      std::vector<uint8_t> buf(len);
      f.seekg((std::streamoff)payload);
      if (len && !f.read((char *)buf.data(), (std::streamsize)len))
        throw std::runtime_error("truncated moov box");
      parse_moov(buf.data(), buf.size(), tracks);
      got_moov = true;
      break; // the first moov contains all tracks
    }
    pos += sz;
  }
  if (!got_moov)
    throw std::runtime_error("video file has no moov box (not an MP4/MOV container?)");
}

// ------------------------------------------------------------------ NVDEC decode

struct DecCtx {
  const NvFns *fn = nullptr;
  VideoOptions opt;
  CUvideoparser parser = nullptr;
  CUvideodecoder decoder = nullptr;
  CUvideoctxlock lock = nullptr;
  int src_w = 0, src_h = 0;
  int out_w = 0, out_h = 0;
  int seen = 0;
  int kept = 0;
  int cap = 0;
  size_t frame_bytes = 0;
  unsigned char *frames_dev = nullptr;
  bool stop = false;
  std::string err;
};

int CUDAAPI seq_cb(void *user, CUVIDEOFORMAT *fmt) {
  DecCtx *c = (DecCtx *)user;
  if (fmt->codec != cudaVideoCodec_HEVC) {
    c->err = "unsupported video codec (only HEVC is implemented)";
    return 0;
  }
  if (fmt->bit_depth_luma_minus8 != 0) {
    c->err = "only 8-bit HEVC is supported (this stream is 10/12-bit)";
    return 0;
  }
  int left = fmt->display_area.left, top = fmt->display_area.top;
  int dw = fmt->display_area.right - left, dh = fmt->display_area.bottom - top;
  if (dw <= 0 || dh <= 0) {
    dw = (int)fmt->coded_width;
    dh = (int)fmt->coded_height;
    left = top = 0;
  }
  if (c->out_w == 0) {
    int ow = dw, oh = dh;
    if (c->opt.max_side > 0 && std::max(dw, dh) > c->opt.max_side) {
      double s = (double)c->opt.max_side / (double)std::max(dw, dh);
      ow = std::max(1, (int)std::lround(dw * s));
      oh = std::max(1, (int)std::lround(dh * s));
    }
    c->out_w = ow;
    c->out_h = oh;
  }
  c->src_w = dw;
  c->src_h = dh;
  if (!c->frames_dev) {
    c->frame_bytes = (size_t)c->out_w * (size_t)c->out_h;
    cudaError_t ce = cudaMalloc(&c->frames_dev, c->frame_bytes * (size_t)std::max(1, c->cap));
    if (ce != cudaSuccess) {
      c->err = std::string("cudaMalloc frames failed: ") + cudaGetErrorString(ce);
      return 0;
    }
  }
  if (c->decoder) {
    c->fn->destroyDecoder(c->decoder);
    c->decoder = nullptr;
  }
  CUVIDDECODECREATEINFO dci = {};
  unsigned int nsurf = (unsigned int)fmt->min_num_decode_surfaces + 4;
  if (nsurf < 6)
    nsurf = 6;
  if (nsurf > 32)
    nsurf = 32;
  dci.ulWidth = fmt->coded_width;
  dci.ulHeight = fmt->coded_height;
  dci.ulNumDecodeSurfaces = nsurf;
  dci.CodecType = fmt->codec;
  dci.ChromaFormat = fmt->chroma_format;
  dci.ulCreationFlags = cudaVideoCreate_PreferCUDA;
  dci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
  dci.ulMaxWidth = fmt->coded_width;
  dci.ulMaxHeight = fmt->coded_height;
  dci.display_area.left = (short)fmt->display_area.left;
  dci.display_area.top = (short)fmt->display_area.top;
  dci.display_area.right = (short)fmt->display_area.right;
  dci.display_area.bottom = (short)fmt->display_area.bottom;
  dci.OutputFormat = cudaVideoSurfaceFormat_NV12;
  dci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
  dci.ulTargetWidth = (tcu_ulong)dw;
  dci.ulTargetHeight = (tcu_ulong)dh;
  dci.ulNumOutputSurfaces = 2;
  dci.vidLock = c->lock;
  CUresult r = c->fn->createDecoder(&c->decoder, &dci);
  if (r != CUDA_SUCCESS) {
    c->err = std::string("cuvidCreateDecoder failed: ") + cu_err(*c->fn, r);
    return 0;
  }
  if (c->opt.verbose>1)
    fprintf(stderr, "[video] HEVC %ux%u coded, display %dx%d, out %dx%d, minSurf=%u, surf=%u\n",
            fmt->coded_width, fmt->coded_height, dw, dh, c->out_w, c->out_h, fmt->min_num_decode_surfaces,
            nsurf);
  return (int)nsurf;
}

int CUDAAPI decode_cb(void *user, CUVIDPICPARAMS *pic) {
  DecCtx *c = (DecCtx *)user;
  if (!c->decoder) {
    c->err = "decode callback before sequence header";
    return 0;
  }
  CUresult r = c->fn->decodePicture(c->decoder, pic);
  if (r != CUDA_SUCCESS) {
    c->err = std::string("cuvidDecodePicture failed: ") + cu_err(*c->fn, r);
    return 0;
  }
  return 1;
}

int CUDAAPI display_cb(void *user, CUVIDPARSERDISPINFO *disp) {
  DecCtx *c = (DecCtx *)user;
  int idx = c->seen++;
  if (idx < c->opt.skip)
    return 1;
  int step = std::max(1, c->opt.step);
  if ((idx - c->opt.skip) % step != 0)
    return 1;
  if (c->cap > 0 && c->kept >= c->cap) {
    c->stop = true;
    return 1;
  }
  if (!c->decoder || !c->frames_dev) {
    c->err = "display callback without decoder";
    return 0;
  }
  CUVIDPROCPARAMS pp = {};
  pp.progressive_frame = disp->progressive_frame;
  pp.top_field_first = disp->top_field_first;
  pp.unpaired_field = 1;
  unsigned long long dptr = 0;
  unsigned int pitch = 0;
  CUresult r = c->fn->mapFrame(c->decoder, disp->picture_index, &dptr, &pitch, &pp);
  if (r != CUDA_SUCCESS) {
    c->err = std::string("cuvidMapVideoFrame64 failed: ") + cu_err(*c->fn, r);
    return 0;
  }
  if (!dptr || !pitch) {
    c->fn->unmapFrame(c->decoder, dptr);
    c->err = "cuvidMapVideoFrame64 returned an empty frame";
    return 0;
  }
  video_resample_luma_to_gray((const unsigned char *)(uintptr_t)dptr, c->src_w, c->src_h, (int)pitch,
                              c->frames_dev + (size_t)c->kept * c->frame_bytes, c->out_w, c->out_h);
  cudaError_t ce = cudaDeviceSynchronize();
  c->fn->unmapFrame(c->decoder, dptr);
  if (ce != cudaSuccess) {
    c->err = std::string("CUDA luma resample failed: ") + cudaGetErrorString(ce);
    return 0;
  }
  c->kept++;
  if (c->cap > 0 && c->kept >= c->cap)
    c->stop = true;
  return 1;
}

// ------------------------------------------------------------------ load_video_frames

void decode_track(const std::string &path, const Track &tr, const VideoOptions &opt, Images &out,
                  VideoStats &st) {
  if (tr.sizes.empty() || tr.offsets.size() != tr.sizes.size())
    throw std::runtime_error("video track has no sample table");
  if (tr.params.empty())
    throw std::runtime_error("video track has no HEVC parameter sets (hvcC)");
  if (tr.bitdepth != 8)
    throw std::runtime_error("only 8-bit HEVC is supported (hvcC says " + std::to_string(tr.bitdepth) + "-bit)");

  NvFns fn;
  fn.load();

  cudaError_t ce = cudaFree(0); // ensure the CUDA primary context is active before NVDEC
  if (ce != cudaSuccess)
    throw std::runtime_error(std::string("CUDA init failed: ") + cudaGetErrorString(ce));
  CUcontext cuctx = nullptr;
  CUresult cr = fn.ctxGetCurrent(&cuctx);
  if (cr != CUDA_SUCCESS || !cuctx)
    throw std::runtime_error("no current CUDA context for NVDEC (cuCtxGetCurrent failed)");

  DecCtx ctx;
  ctx.fn = &fn;
  ctx.opt = opt;
  if (ctx.opt.step < 1)
    ctx.opt.step = 1;
  if (ctx.opt.skip < 0)
    ctx.opt.skip = 0;
  size_t avail = tr.sizes.size() > (size_t)ctx.opt.skip ? tr.sizes.size() - (size_t)ctx.opt.skip : 0;
  size_t keep = (avail + (size_t)ctx.opt.step - 1) / (size_t)ctx.opt.step;
  if (opt.frames > 0 && (size_t)opt.frames < keep)
    keep = (size_t)opt.frames;
  if (keep == 0)
    throw std::runtime_error("no frames selected (--frames/--skip too large for this video)");
  if (keep > 200000)
    throw std::runtime_error("too many frames requested; use --frames or --step");
  ctx.cap = (int)keep;

  cr = fn.ctxLockCreate(&ctx.lock, cuctx);
  if (cr != CUDA_SUCCESS || !ctx.lock)
    throw std::runtime_error("cuvidCtxLockCreate failed: " + cu_err(fn, cr));

  auto cleanup = [&]() {
    if (ctx.parser) {
      fn.destroyParser(ctx.parser);
      ctx.parser = nullptr;
    }
    if (ctx.decoder) {
      fn.destroyDecoder(ctx.decoder);
      ctx.decoder = nullptr;
    }
    if (ctx.lock) {
      fn.ctxLockDestroy(ctx.lock);
      ctx.lock = nullptr;
    }
    if (ctx.frames_dev) {
      cudaFree(ctx.frames_dev);
      ctx.frames_dev = nullptr;
    }
  };

  CUVIDPARSERPARAMS pp = {};
  pp.CodecType = cudaVideoCodec_HEVC;
  pp.ulMaxNumDecodeSurfaces = 32;
  pp.ulErrorThreshold = 0;
  pp.ulMaxDisplayDelay = 0;
  pp.pUserData = &ctx;
  pp.pfnSequenceCallback = seq_cb;
  pp.pfnDecodePicture = decode_cb;
  pp.pfnDisplayPicture = display_cb;
  cr = fn.createParser(&ctx.parser, &pp);
  if (cr != CUDA_SUCCESS || !ctx.parser) {
    cleanup();
    throw std::runtime_error("cuvidCreateVideoParser failed: " + cu_err(fn, cr));
  }

  // Annex B parameter sets from hvcC (prepended to the first sample packet).
  std::vector<uint8_t> extra;
  for (auto &nal : tr.params) {
    static const uint8_t sc[4] = {0, 0, 0, 1};
    extra.insert(extra.end(), sc, sc + 4);
    extra.insert(extra.end(), nal.begin(), nal.end());
  }

  std::ifstream f(path, std::ios::binary);
  if (!f) {
    cleanup();
    throw std::runtime_error("cannot open video file: " + path);
  }
  std::vector<uint8_t> sample, packet;
  packet.reserve(1 << 20);
  int nal_len = (int)tr.nal_len;
  if (nal_len < 1 || nal_len > 4)
    nal_len = 4;

  for (size_t s = 0; s < tr.sizes.size() && !ctx.stop; s++) {
    uint32_t sz = tr.sizes[s];
    if (sz == 0)
      continue;
    sample.resize(sz);
    f.seekg((std::streamoff)tr.offsets[s]);
    if (!f.read((char *)sample.data(), (std::streamsize)sz)) {
      cleanup();
      throw std::runtime_error("failed to read video sample " + std::to_string(s));
    }
    packet.clear();
    if (s == 0)
      packet.insert(packet.end(), extra.begin(), extra.end());
    size_t pos = 0;
    static const uint8_t sc4[4] = {0, 0, 0, 1};
    while (pos + (size_t)nal_len <= sample.size()) {
      uint32_t nal = 0;
      for (int b = 0; b < nal_len; b++)
        nal = (nal << 8) | sample[pos + b];
      pos += nal_len;
      if (nal == 0)
        continue;
      if (pos + nal > sample.size())
        break;
      packet.insert(packet.end(), sc4, sc4 + 4);
      packet.insert(packet.end(), sample.begin() + pos, sample.begin() + pos + nal);
      pos += nal;
    }
    if (packet.empty())
      continue;
    CUVIDSOURCEDATAPACKET pkt = {};
    pkt.payload = packet.data();
    pkt.payload_size = (tcu_ulong)packet.size();
    pkt.flags = 0;
    cr = fn.parseVideoData(ctx.parser, &pkt);
    if (cr != CUDA_SUCCESS || !ctx.err.empty()) {
      cleanup();
      throw std::runtime_error("NVDEC parse failed at sample " + std::to_string(s) + ": " +
                               (ctx.err.empty() ? cu_err(fn, cr) : ctx.err));
    }
  }
  if (!ctx.stop && ctx.kept < ctx.cap) {
    // Flush buffered pictures at end of stream.
    CUVIDSOURCEDATAPACKET eos = {};
    eos.flags = CUVID_PKT_ENDOFSTREAM;
    eos.payload = nullptr;
    eos.payload_size = 0;
    cr = fn.parseVideoData(ctx.parser, &eos);
    if (cr != CUDA_SUCCESS || !ctx.err.empty()) {
      cleanup();
      throw std::runtime_error("NVDEC flush failed: " + (ctx.err.empty() ? cu_err(fn, cr) : ctx.err));
    }
  }
  if (!ctx.err.empty()) {
    cleanup();
    throw std::runtime_error("NVDEC decode failed: " + ctx.err);
  }
  if (ctx.kept <= 0) {
    cleanup();
    throw std::runtime_error("NVDEC produced no frames");
  }
  if (ctx.parser) {
    fn.destroyParser(ctx.parser);
    ctx.parser = nullptr;
  }
  if (ctx.decoder) {
    fn.destroyDecoder(ctx.decoder);
    ctx.decoder = nullptr;
  }
  if (ctx.lock) {
    fn.ctxLockDestroy(ctx.lock);
    ctx.lock = nullptr;
  }

  int kept = ctx.kept;
  out.names.clear();
  out.paths.clear();
  out.names.reserve(kept);
  for (int i = 0; i < kept; i++) {
    char buf[32];
    snprintf(buf, sizeof(buf), "video_%04d", i + 1);
    out.names.push_back(buf);
  }
  out.size.assign(kept, ImageSize{ctx.out_w, ctx.out_h});
  out.W = ctx.out_w;
  out.H = ctx.out_h;
  out.device = ctx.frames_dev;
  ctx.frames_dev = nullptr; // ownership transferred to Images
  st.width = out.W;
  st.height = out.H;
  st.frames = kept;
  st.fps = tr.fps;
}

} // namespace

void load_video_frames(const std::string &path, const VideoOptions &opt, Images &out, VideoStats *stats) {
  std::vector<Track> tracks;
  parse_mp4(path, tracks);
  if (tracks.empty())
    throw std::runtime_error("no HEVC video track found in " + path);
  if (opt.track < 0 || opt.track >= (int)tracks.size())
    throw std::runtime_error("video track index out of range (found " + std::to_string(tracks.size()) +
                             " HEVC tracks)");
  if (opt.verbose) {
    for (size_t i = 0; i < tracks.size(); i++)
      fprintf(stderr, "[video] track %zu: id=%d %dx%d %zu samples fps=%.2f\n", i, tracks[i].id,
              tracks[i].width, tracks[i].height, tracks[i].sizes.size(), tracks[i].fps);
  }
  VideoStats st;
  st.video_tracks = (int)tracks.size();
  decode_track(path, tracks[(size_t)opt.track], opt, out, st);
  if (stats)
    *stats = st;
}

} // namespace fsfm
