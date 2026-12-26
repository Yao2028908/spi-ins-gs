// upstream_main.cpp — verbatim InstantGS engine driver (no PyTorch).
// Assembles TrainingInputs exactly as InstantGS's Python glue does, then runs the
// UNMODIFIED upstream C++/CUDA engine (upstream/). Only data loading / schedule
// translation / PLY export live here; every training/rasterization/optimizer kernel
// is the original InstantGS source compiled as-is.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <map>
#include <set>
#include <algorithm>
#include <numeric>
#include <memory>
#include <thread>
#include <atomic>
#include <functional>
#include <chrono>

// Simple thread-pool parallel for (CPU-bound image decode / downscale / pack).
static void par_for(int64_t n, const std::function<void(int64_t)>& fn) {
    unsigned nt = std::thread::hardware_concurrency();
    if (nt < 1) nt = 1; if (nt > 32) nt = 32;
    if ((int64_t)nt > n) nt = (unsigned)std::max<int64_t>(1, n);
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; t++) th.emplace_back([&] {
        for (;;) { int64_t i = next.fetch_add(1); if (i >= n) break; fn(i); }
    });
    for (auto& t : th) t.join();
}

#include "scene.h"
#include "training/training.h"
#include "training/storage/storage.h"
#include "training/storage/storage_kernels.h"
#include "training/knn.h"
#include "training/densification/densification.h"
#include "tensors.h"
#include <c10/cuda/CUDAStream.h>
#include "common/cuda.h"
#include "colmap_io.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <cuda.h>
#include <dlfcn.h>

using namespace instantgs;

// ---------------------------------------------------------------------------
// Opt — defaults verbatim from InstantGS arguments/__init__.py
// ---------------------------------------------------------------------------
struct Opt {
    int iterations = 1000;
    std::vector<int> sh_degree_iterations{150, 350, 550};
    std::vector<double> res_downscales{4.0, 2.0};
    std::vector<int> res_downscale_until_iter{400, 600};
    std::vector<int> batch_sizes{4, 2};
    std::vector<int> batch_size_until_iter{800};
    double position_lr_init = 0.00016, position_lr_final = 5e-6;
    double feature_lr = 0.0025, feature_rest_lr = 0.00065;
    double opacity_lr = 0.05, scaling_lr_init = 0.04, scaling_lr_final = 0.01;
    double rotation_lr_init = 0.004, rotation_lr_final = 0.002;
    double adam_beta1 = 0.6, adam_beta2 = 0.9985, adam_eps = 1e-8;
    int sparse_adam_from_iter = 0;
    double ema_decay = 0.98;
    double lambda_dssim = 0.2, lambda_l2 = 6.0, lambda_opacity_entropy = 0.03;
    int opacity_entropy_window = 100, opacity_entropy_stride = 2;
    double lambda_scale_reg = 1e-7;
    int densification_interval = 40, densify_from_iter = 60, densify_until_iter = 700;
    double densify_grad_abs_threshold = 0.0005, densify_grad_consistency_threshold_mult = 1.5;
    double densify_prune_min_opacity = 0.005, densify_child_shrink = 0.45, densify_child_offset = 1.0, densify_child_opacity_scale = 0.8;
    int structure_densification_interval = 200, opacity_reset_after_structure_densify = 50;
    double opacity_reset_decay = 0.9;
    double structure_grad_threshold = 0.0002, structure_grad_abs_threshold = 0.0002, percent_dense = 0.001;
    double importance_score_threshold = 0.5, split_ratio_threshold = 0.8, split_ratio_grad_threshold = 1e-5;
    double structure_child_scale_power = 1.0, structure_child_opacity_scale = 1.0;
    double prune_ratio_threshold = 0.8, prune_min_opacity = 0.05, prune_max_scale = 0.0;
    std::vector<int> prune_iterations{500, 750};
    double optimizer_prune_fraction = 0.25;
    double probe_radius = 1.0, probe_split_ratio_threshold = 0.6, probe_loss_ratio_threshold = 0.7;
    int freq_stats_interval = 20;
    double freq_opacity_threshold = 0.4, freq_transmittance_threshold = 0.9, eta_high_threshold = 0.75, eta_low_threshold = 0.1;
    bool no_sample_bbox_faces = false;
    double compact_box_mult = 1.0;
    double pcd_init_opacity = 0.2;
    int initial_capacity = 2000000;
    bool white_background = false, eval = false, bench = false;
    std::string source_path, images = "images", model_path = "out";
};

// ---------------------------------------------------------------------------
// schedule.py — verbatim translation
// ---------------------------------------------------------------------------
struct DensityEvent { bool structure_densify, long_axis_split, reset, prune; };
struct TrainingSchedule {
    std::vector<std::pair<double,int>> resolution_schedule;
    std::map<int,int> sh_degrees;
    std::map<int,DensityEvent> density_iterations;
    std::vector<std::pair<int,int>> iteration_plan; // index 0..iterations
};
static std::vector<int> densification_range(const Opt& o, int interval) {
    int first = std::max(1, o.densify_from_iter / interval + 1) * interval;
    int stop = std::min(o.densify_until_iter, o.iterations);
    std::vector<int> r; for (int i=first; i<stop; i+=interval) r.push_back(i); return r;
}
static int bisect_right(const std::vector<int>& a, int x) {
    int lo=0, hi=(int)a.size(); while(lo<hi){ int mid=(lo+hi)/2; if(x<a[mid]) hi=mid; else lo=mid+1; } return lo;
}
static TrainingSchedule training_schedule(const Opt& o) {
    TrainingSchedule s;
    for (size_t i=0;i<o.res_downscales.size();++i) {
        double scale=o.res_downscales[i]; int end=o.res_downscale_until_iter[i];
        if (scale>1 && end>1 && o.iterations>1) s.resolution_schedule.emplace_back(scale,end);
    }
    std::vector<int> cutoffs; for(auto&[sc,en]:s.resolution_schedule) cutoffs.push_back(en);
    // batches = zip([0]+batch_size_until_iter, batch_sizes)
    std::vector<int> bstarts{0}; for(int v:o.batch_size_until_iter) bstarts.push_back(v);
    std::vector<int> ends = o.batch_size_until_iter; ends.push_back(o.iterations+1);
    for (int i=1;i<(int)o.sh_degree_iterations.size()+1;++i) {} // degrees below
    { int degree=1; for(int step:o.sh_degree_iterations) s.sh_degrees[step]=degree++; }
    auto structure = densification_range(o, o.structure_densification_interval);
    std::set<int> structure_densify(structure.begin(), structure.end());
    auto longv = densification_range(o, o.densification_interval);
    std::set<int> long_axis_split; for(int v:longv) if(!structure_densify.count(v)) long_axis_split.insert(v);
    int structure_stop = structure.empty()? o.densify_from_iter : structure.back()+o.structure_densification_interval;
    int delay = o.opacity_reset_after_structure_densify;
    std::set<int> resets; if(delay) for(int i:structure_densify){ int r=i+delay; if(r<structure_stop) resets.insert(r); }
    std::set<int> prune(o.prune_iterations.begin(), o.prune_iterations.end());
    std::set<int> all; for(int v:structure_densify)all.insert(v); for(int v:long_axis_split)all.insert(v); for(int v:resets)all.insert(v); for(int v:prune)all.insert(v);
    for (int i : all) s.density_iterations[i] = DensityEvent{(bool)structure_densify.count(i),(bool)long_axis_split.count(i),(bool)resets.count(i),(bool)prune.count(i)};
    // iteration_plan
    s.iteration_plan.assign(o.iterations+1, {0,0});
    for (size_t b=0;b<o.batch_sizes.size();++b) {
        int start=bstarts[b], size=o.batch_sizes[b], end=ends[b];
        for (int i=start;i<std::min(end,o.iterations+1);++i) {
            int index=bisect_right(cutoffs,i);
            int ridx = (0<i && i<o.iterations && index<(int)cutoffs.size())? index+1 : 0;
            s.iteration_plan[i]={size,ridx};
        }
    }
    return s;
}
static CompiledSchedule compile_schedule(const Opt& o, const TrainingSchedule& s, double extent) {
    CompiledSchedule cs;
    auto& events = s.density_iterations;
    int structure_until=-1, densification_until=-1;
    for (auto&[i,ev]:events){ if(ev.structure_densify) structure_until=std::max(structure_until,i);
        if(ev.structure_densify||ev.long_axis_split) densification_until=std::max(densification_until,i); }
    StructureSelection sel{o.split_ratio_grad_threshold,o.split_ratio_threshold,o.prune_ratio_threshold,
        o.structure_grad_threshold,o.structure_grad_abs_threshold,o.percent_dense*extent,o.importance_score_threshold};
    StructureDensity sd{sel,o.probe_split_ratio_threshold,o.probe_loss_ratio_threshold,o.structure_child_opacity_scale,o.structure_child_scale_power};
    LongAxisDensity la{o.densify_grad_abs_threshold*o.densify_grad_consistency_threshold_mult,o.densify_child_shrink,
        o.densify_child_opacity_scale,o.densify_child_offset,o.densify_prune_min_opacity};
    cs.density = DensitySettings{sd,la,o.opacity_reset_decay,(int64_t)structure_until,(int64_t)densification_until,
        o.prune_min_opacity,o.prune_max_scale*extent};
    cs.ema_decay = o.ema_decay;
    int last_iteration = (int)s.iteration_plan.size()-1;
    int tail = std::max({1, o.densify_until_iter, [&]{ int m=-1; for(auto&[i,ev]:events) if(ev.prune) m=std::max(m,i); return m; }()});
    int tail_start = (o.ema_decay>0 && tail<last_iteration)? tail : -1;
    int window_steps = tail_start>=0? last_iteration-1-tail_start : 0;
    double optimizer_prune = o.optimizer_prune_fraction;
    int last_optimizer_prune = optimizer_prune? structure_until : -1;
    std::vector<double> entropy_weight(s.iteration_plan.size(), 0.0);
    if (o.lambda_opacity_entropy>0) {
        for (auto&[i,ev]:events) if(ev.structure_densify)
            for (int j=i+1;j<std::min(last_iteration,i+o.opacity_entropy_window+1);j+=o.opacity_entropy_stride)
                entropy_weight[j]=o.lambda_opacity_entropy;
    }
    DensityEvent no_event{false,false,false,false};
    int downscaled_release_iteration=0; bool saw_downscaled=false; int degree=0;
    for (int i=0;i<(int)s.iteration_plan.size();++i) {
        auto [batch, resolution_index] = s.iteration_plan[i];
        bool scheduled = events.count(i);
        DensityEvent ev = scheduled? events.at(i) : no_event;
        bool structure=ev.structure_densify, axis=ev.long_axis_split, reset=ev.reset, prune=ev.prune;
        DensityKind kind=DensityKind::None;
        if (structure) kind = optimizer_prune? DensityKind::StructureWithOptimizerPrune : DensityKind::Structure;
        else if (axis) kind = prune? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
        OpacityDecayPlacement decay=OpacityDecayPlacement::None;
        if (reset) decay = structure? OpacityDecayPlacement::AfterStructureCap : axis? OpacityDecayPlacement::DuringLongAxisRebind : OpacityDecayPlacement::Standalone;
        EmaOrder ema=EmaOrder::None;
        if (i==tail_start) ema = scheduled? EmaOrder::AfterDensity : EmaOrder::AfterAdamWithoutDensity;
        bool downscaled_target = resolution_index!=0;
        if (scheduled && !downscaled_target && saw_downscaled && !downscaled_release_iteration) downscaled_release_iteration=i;
        saw_downscaled |= downscaled_target;
        DensityStep step; step.kind=kind; step.opacity_decay_placement=decay; step.opacity_prune=prune; step.scheduled=scheduled;
        step.moves_gaussians = structure||axis||prune; step.invalidates_tile_order = structure||prune;
        step.downscaled_target=downscaled_target; step.reuse_morton_order_if_unchanged = structure||axis;
        step.ema_order=ema; step.optimizer_prune_fraction = structure? optimizer_prune : 0.0;
        cs.density_plan.steps.push_back(step);
        auto sh_it=s.sh_degrees.find(i); if(sh_it!=s.sh_degrees.end()) degree=sh_it->second;
        IterationSettings st; st.batch_size=batch;
        st.collect_frequency_stats = i<=structure_until && i%o.freq_stats_interval==0;
        st.collect_densification_stats = i<=densification_until;
        st.entropy_weight=entropy_weight[i]; st.use_sparse_adam = i>=o.sparse_adam_from_iter;
        st.sh_degree=degree; st.scale_reg = (float)(i<=o.densify_until_iter? o.lambda_scale_reg : 0.0);
        cs.settings.steps.push_back(st);
    }
    cs.density_plan.last_optimizer_prune=last_optimizer_prune;
    cs.density_plan.downscaled_release_iteration=downscaled_release_iteration;
    cs.density_plan.window_steps=window_steps;
    return cs;
}
static std::vector<double> lr_steps(double init, double fin, int iterations) {
    std::vector<double> out(iterations+1);
    if (init==fin){ std::fill(out.begin(),out.end(),init); return out; }
    double li=std::log(init), lf=std::log(fin);
    for(int i=0;i<=iterations;++i){ double t=(double)i/iterations; out[i]=std::exp(li*(1-t)+lf*t); }
    return out;
}

// ---------------------------------------------------------------------------
// CPython random (MT19937) — replicates random.shuffle / _randbelow exactly
// ---------------------------------------------------------------------------
struct PyRng {
    uint32_t mt[624]; int idx=624;
    void init_genrand(uint32_t s){ mt[0]=s; for(int i=1;i<624;i++) mt[i]=1812433253u*(mt[i-1]^(mt[i-1]>>30))+(uint32_t)i; idx=624; }
    void seed(uint64_t s){ uint32_t key[8]; int ku=0; do{ key[ku++]=(uint32_t)(s&0xffffffffu); s>>=32; }while(s&&ku<8);
        init_genrand(19650218u); int i=1,j=0,k=624>ku?624:ku;
        for(;k;k--){ mt[i]=(mt[i]^((mt[i-1]^(mt[i-1]>>30))*1664525u))+key[j]+(uint32_t)j; i++;j++; if(i>=624){mt[0]=mt[623];i=1;} if(j>=ku)j=0; }
        for(k=623;k;k--){ mt[i]=(mt[i]^((mt[i-1]^(mt[i-1]>>30))*1566083941u))-(uint32_t)i; i++; if(i>=624){mt[0]=mt[623];i=1;} }
        mt[0]=0x80000000u; idx=624; }
    uint32_t genrand(){ if(idx>=624){ for(int kk=0;kk<624;kk++){ uint32_t y=(mt[kk]&0x80000000u)|(mt[(kk+1)%624]&0x7fffffffu); mt[kk]=mt[(kk+397)%624]^(y>>1)^((y&1u)?0x9908b0dfu:0u);} idx=0;}
        uint32_t y=mt[idx++]; y^=(y>>11); y^=(y<<7)&0x9d2c5680u; y^=(y<<15)&0xefc60000u; y^=(y>>18); return y; }
    uint32_t randbelow(int n){ int k=0; for(uint32_t v=(uint32_t)n;v;v>>=1)k++; uint32_t r; do{ r=genrand()>>(32-k);}while(r>=(uint32_t)n); return r; }
    void shuffle(std::vector<int>& x){ for(int i=(int)x.size()-1;i>=1;i--){ int j=(int)randbelow(i+1); std::swap(x[i],x[j]); } }
};
static std::vector<int> shuffled_stack(PyRng& rng, const std::vector<int>& rows){
    std::vector<int> v=rows; rng.shuffle(v); std::reverse(v.begin(),v.end()); return v;
}

// ---------------------------------------------------------------------------
// 4x4 double inverse (Gauss-Jordan) for the camera-transform roundtrip
// ---------------------------------------------------------------------------
static void inv4(const double in[16], double out[16]) {
    double a[4][8];
    for(int r=0;r<4;r++){ for(int c=0;c<4;c++){ a[r][c]=in[r*4+c]; a[r][4+c]=(r==c)?1:0; } }
    for(int c=0;c<4;c++){
        int piv=c; for(int r=c+1;r<4;r++) if(std::fabs(a[r][c])>std::fabs(a[piv][c])) piv=r;
        for(int k=0;k<8;k++) std::swap(a[c][k],a[piv][k]);
        double d=a[c][c]; for(int k=0;k<8;k++) a[c][k]/=d;
        for(int r=0;r<4;r++) if(r!=c){ double f=a[r][c]; for(int k=0;k<8;k++) a[r][k]-=f*a[c][k]; }
    }
    for(int r=0;r<4;r++) for(int c=0;c<4;c++) out[r*4+c]=a[r][4+c];
}

// ---------------------------------------------------------------------------
// Image loading + antialiased bilinear downscale (matches _upsample_bilinear2d_aa)
// ---------------------------------------------------------------------------
struct Image { int w=0,h=0; std::vector<uint8_t> rgb; }; // [h,w,3]
static bool load_image(const std::string& path, Image& img) {
    int w,h,n; unsigned char* d=stbi_load(path.c_str(),&w,&h,&n,3);
    if(!d) return false; img.w=w; img.h=h; img.rgb.assign(d,d+(size_t)w*h*3); stbi_image_free(d); return true;
}
// separable triangle AA resample of one channel plane (float [0,1])
static void aa_resample(const std::vector<float>& src, int sw, int sh, std::vector<float>& dst, int dw, int dh) {
    auto axis = [](int in, int out, int o, double& center, double& support){
        double scale=(double)in/out; support=std::max(1.0,scale); center=(o+0.5)*scale-0.5;
    };
    std::vector<float> tmp((size_t)dw*sh);
    // horizontal
    for(int y=0;y<sh;y++){
        for(int x=0;x<dw;x++){
            double center,support; axis(sw,dw,x,center,support);
            int lo=(int)std::floor(center-support+1), hi=(int)std::ceil(center+support-1);
            double acc=0,wsum=0;
            for(int i=lo;i<=hi;i++){ double w=std::max(0.0,1.0-std::fabs(i-center)/support); if(w<=0)continue; int ii=std::min(sw-1,std::max(0,i)); acc+=w*src[(size_t)y*sw+ii]; wsum+=w; }
            tmp[(size_t)y*dw+x]= wsum>0? (float)(acc/wsum):0.f;
        }
    }
    dst.resize((size_t)dw*dh);
    for(int x=0;x<dw;x++){
        for(int y=0;y<dh;y++){
            double center,support; axis(sh,dh,y,center,support);
            int lo=(int)std::floor(center-support+1), hi=(int)std::ceil(center+support-1);
            double acc=0,wsum=0;
            for(int i=lo;i<=hi;i++){ double w=std::max(0.0,1.0-std::fabs(i-center)/support); if(w<=0)continue; int ii=std::min(sh-1,std::max(0,i)); acc+=w*tmp[(size_t)ii*dw+x]; wsum+=w; }
            dst[(size_t)y*dw+x]= wsum>0? (float)(acc/wsum):0.f;
        }
    }
}
static Image downscale_aa(const Image& src, double scale) {
    int dh=std::max(1,(int)std::nearbyint(src.h/scale)), dw=std::max(1,(int)std::nearbyint(src.w/scale));
    Image out; out.w=dw; out.h=dh; out.rgb.resize((size_t)dw*dh*3);
    for(int c=0;c<3;c++){
        std::vector<float> plane((size_t)src.w*src.h), low;
        for(size_t i=0;i<plane.size();++i) plane[i]=src.rgb[i*3+c]/255.0f;
        aa_resample(plane,src.w,src.h,low,dw,dh);
        for(size_t i=0;i<low.size();++i){ float v=std::min(1.f,std::max(0.f,low[i])); out.rgb[i*3+c]=(uint8_t)(v*255.0f+0.5f); }
    }
    return out;
}
static at::Tensor upload_chw(const Image& img) {
    auto t=at::empty({3,img.h,img.w}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
    std::vector<uint8_t> chw((size_t)3*img.h*img.w);
    for(int c=0;c<3;c++) for(int y=0;y<img.h;y++) for(int x=0;x<img.w;x++)
        chw[((size_t)c*img.h+y)*img.w+x]=img.rgb[((size_t)y*img.w+x)*3+c];
    cudaMemcpy(t.data_ptr(),chw.data(),chw.size(),cudaMemcpyHostToDevice);
    return t;
}
static at::Tensor upload_f32(const float* host, std::vector<int64_t> shape) {
    auto t=at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    int64_t n=1; for(auto s:shape)n*=s;
    cudaMemcpy(t.data_ptr(),host,n*sizeof(float),cudaMemcpyHostToDevice);
    return t;
}
static at::Tensor host_f32(const float* host, std::vector<int64_t> shape) {
    auto t=at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    int64_t n=1; for(auto s:shape)n*=s;
    memcpy(t.data_ptr(),host,n*sizeof(float));
    return t;
}

// ---------------------------------------------------------------------------
// point_cloud_parameters (verbatim interface/gaussian_model.cpp)
// ---------------------------------------------------------------------------
static GaussianParameters point_cloud_parameters(const at::Tensor& points, const at::Tensor& colors, double opacity, double sh_c0) {
    int64_t n=points.size(0);
    auto xyz=points.contiguous();
    auto dist2=at::empty({n},xyz.options());
    at::Tensor scratch; auto scratch_opt=xyz.options().dtype(at::kByte);
    auto allocate=[&](size_t bytes)->char*{ scratch=at::empty({(int64_t)bytes},scratch_opt); return (char*)scratch.data_ptr(); };
    SimpleKNN::knn((int)n,(const float3*)xyz.data_ptr<float>(),dist2.data_ptr<float>(),allocate,c10::cuda::getCurrentCUDAStream());
    auto attr=STORAGE::CreateFromPcdCUDA(colors,dist2,1e-7,opacity,sh_c0);
    return GaussianParameters{xyz,attr.opacity_logits,attr.scales,attr.rotations,attr.features_dc,attr.sh_rest.slice(0,0,n).detach()};
}

// ---------------------------------------------------------------------------
// PLY export (standard 3DGS float PLY; SH dequantized via STORAGE::readFeatures)
// ---------------------------------------------------------------------------
static void save_ply(const std::string& path, const GaussianParameters& p) {
    int64_t n=p.xyz.size(0);
    std::vector<float> xyz(n*3),dc(n*3),feat(n*16*3),scale(n*3),rot(n*4),opac(n);
    cudaMemcpy(xyz.data(),p.xyz.data_ptr(),n*3*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(dc.data(),p.dc.data_ptr(),n*3*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(scale.data(),p.scaling.data_ptr(),n*3*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(rot.data(),p.rotation.data_ptr(),n*4*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(opac.data(),p.opacity.data_ptr(),n*4,cudaMemcpyDeviceToHost);
    auto feat_t=at::empty({n,16,3},at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    STORAGE::readFeatures((const int8_t*)p.sh_rest.data_ptr(),p.dc.data_ptr<float>(),n,feat_t.data_ptr<float>(),0);
    cudaMemcpy(feat.data(),feat_t.data_ptr(),n*16*3*4,cudaMemcpyDeviceToHost);
    FILE* f=fopen(path.c_str(),"wb");
    fprintf(f,"ply\nformat binary_little_endian 1.0\nelement vertex %lld\n",(long long)n);
    fprintf(f,"property float x\nproperty float y\nproperty float z\n");
    for(int i=0;i<3;i++) fprintf(f,"property float f_dc_%d\n",i);
    for(int i=0;i<45;i++) fprintf(f,"property float f_rest_%d\n",i);
    fprintf(f,"property float opacity\n");
    for(int i=0;i<3;i++) fprintf(f,"property float scale_%d\n",i);
    for(int i=0;i<4;i++) fprintf(f,"property float rot_%d\n",i);
    fprintf(f,"end_header\n");
    for(int64_t i=0;i<n;i++){
        fwrite(&xyz[i*3],4,3,f); fwrite(&dc[i*3],4,3,f);
        for(int c=0;c<3;c++) for(int k=1;k<16;k++) fwrite(&feat[(i*16+k)*3+c],4,1,f);
        fwrite(&opac[i],4,1,f); fwrite(&scale[i*3],4,3,f); fwrite(&rot[i*4],4,4,f);
    }
    fclose(f);
}

// ---------------------------------------------------------------------------
// Camera assembly helpers
// ---------------------------------------------------------------------------
struct CamSrc { int uid; int model; int h,w; float tanfovx,tanfovy; double Rwc[9]; double T[3]; Image img; };
struct BuiltCam { instantgs::Camera cam; int res_h, res_w; };

// pack one camera's transforms (verbatim packCameraTransforms per-camera)
static void pack_transforms(const CamSrc& cd, float view[16], float center[3], float rotation[9]) {
    double Rcw[3][3]; for(int r=0;r<3;r++) for(int c=0;c<3;c++) Rcw[r][c]=cd.Rwc[c*3+r]; // rotations = R_wc^T
    double pose[16];
    for(int r=0;r<4;r++) for(int c=0;c<4;c++)
        pose[r*4+c]=(r<3&&c<3)? Rcw[c][r] : (c==3&&r<3)? cd.T[r] : (r==3&&c==3)? 1.0 : 0.0;
    double inv1[16],mm[16]; inv4(pose,inv1); inv4(inv1,mm);
    for(int r=0;r<4;r++) for(int c=0;c<4;c++) view[r*4+c]=(float)mm[c*4+r];
    for(int r=0;r<3;r++){
        double second=Rcw[r][1]*cd.T[1];
        double cen=0.0+std::fma(Rcw[r][2],cd.T[2],std::fma(Rcw[r][0],cd.T[0],second));
        center[r]=(float)(-cen);
        for(int c=0;c<3;c++) rotation[r*3+c]=(float)mm[r*4+c];
    }
}

int main(int argc, char** argv) {
    const auto t_wall0 = std::chrono::steady_clock::now();
    Opt opt;
    auto parse_list_int=[&](const std::string& v){ std::vector<int> r; size_t p=0; while(p<v.size()){ size_t q=v.find(',',p); r.push_back(std::atoi(v.substr(p,q-p).c_str())); if(q==std::string::npos)break; p=q+1;} return r; };
    for(int i=1;i<argc;i++){
        std::string a=argv[i]; auto next=[&]()->std::string{return i+1<argc?argv[++i]:"";};
        // ---- igs-native compat: spgs drives `train --data X --output Y --algo upstream ...`
        if(a=="train") continue;
        else if(a=="--data") opt.source_path=next();
        else if(a=="--output") opt.model_path=next();
        else if(a=="--algo"){ std::string v=next(); if(v!="upstream") fprintf(stderr,"[warn] --algo '%s' ignored (upstream core only)\n",v.c_str()); }
        else if(a=="--threads") next();
        else if(a=="--log-every") next();
        else if(a=="--version"){ fprintf(stdout,"igs-native 0.6.0 (torch-free; verbatim InstantGS upstream core)\n"); return 0; }
        else if(a=="-s"||a=="--source") opt.source_path=next();
        else if(a=="-m"||a=="--model") opt.model_path=next();
        else if(a=="--images") opt.images=next();
        else if(a=="--iterations") opt.iterations=std::atoi(next().c_str());
        else if(a=="--eval") opt.eval=true;
        else if(a=="--bench") opt.bench=true;
        else if(a=="--white_background") opt.white_background=true;
        else if(a=="--compact-box-mult") opt.compact_box_mult=std::atof(next().c_str());
        else if(a=="--lambda-dssim") opt.lambda_dssim=std::atof(next().c_str());
        else if(a=="--lambda-l2") opt.lambda_l2=std::atof(next().c_str());
        else if(a=="--ema-decay") opt.ema_decay=std::atof(next().c_str());
        else if(a=="--pcd-init-opacity") opt.pcd_init_opacity=std::atof(next().c_str());
        else if(a=="--densify-until-iter") opt.densify_until_iter=std::atoi(next().c_str());
        else if(a=="--res-downscales"){ opt.res_downscales.clear(); for(int v:parse_list_int(next())) opt.res_downscales.push_back(v); }
        else if(a=="--res-downscale-until-iter") opt.res_downscale_until_iter=parse_list_int(next());
        else if(a=="--batch-sizes") opt.batch_sizes=parse_list_int(next());
        else if(a=="--batch-size-until-iter") opt.batch_size_until_iter=parse_list_int(next());
        else if(a=="--sh-degree-iterations") opt.sh_degree_iterations=parse_list_int(next());
        else if(a=="--prune-iterations") opt.prune_iterations=parse_list_int(next());
        else if(a=="--structure-interval") opt.structure_densification_interval=std::atoi(next().c_str());
        else if(a=="--position-lr-final") opt.position_lr_final=std::atof(next().c_str());
        else if(a=="--scaling-lr-init") opt.scaling_lr_init=std::atof(next().c_str());
        else if(a=="--scaling-lr-final") opt.scaling_lr_final=std::atof(next().c_str());
        else if(a=="--optimizer-prune-fraction") opt.optimizer_prune_fraction=std::atof(next().c_str());
        else if(a=="--lambda-opacity-entropy") opt.lambda_opacity_entropy=std::atof(next().c_str());
        else if(a=="--prune-min-opacity") opt.prune_min_opacity=std::atof(next().c_str());
        else if(a=="--densify-grad-consistency-mult") opt.densify_grad_consistency_threshold_mult=std::atof(next().c_str());
        else if(a=="--structure-child-scale-power") opt.structure_child_scale_power=std::atof(next().c_str());
        else if(a=="--densify-child-shrink") opt.densify_child_shrink=std::atof(next().c_str());
        else if(a=="--densify-child-opacity-scale") opt.densify_child_opacity_scale=std::atof(next().c_str());
        else { fprintf(stderr,"unknown arg %s\n",a.c_str()); return 1; }
    }
    if(opt.source_path.empty()){ fprintf(stderr,"usage: igs-upstream -s <colmap_scene> [-m out] [--iterations N] [--eval] ...\n"); return 1; }

    // ---- load COLMAP ----
    std::string sparse=find_sparse_dir(opt.source_path);
    std::vector<ColmapCamera> cams; std::vector<ColmapImage> imgs; std::vector<ColmapPoint> pts; std::string err;
    if(!read_cameras_bin(sparse+"/cameras.bin",cams,&err)||!read_images_bin(sparse+"/images.bin",imgs,&err)||!read_points3d_bin(sparse+"/points3D.bin",pts,&err)){ fprintf(stderr,"colmap: %s\n",err.c_str()); return 1; }
    std::map<int,ColmapCamera> cam_by_id; for(auto&c:cams)cam_by_id[c.id]=c;
    std::sort(imgs.begin(),imgs.end(),[](const ColmapImage&a,const ColmapImage&b){return a.name<b.name;});
    std::vector<int> train_rows,test_rows;
    for(int i=0;i<(int)imgs.size();++i){ if(opt.eval&&i%8==0)test_rows.push_back(i); else train_rows.push_back(i); }
    fprintf(stderr,"[load] %zu images (%zu train / %zu test), %zu points\n",imgs.size(),train_rows.size(),test_rows.size(),pts.size());

    // ---- radius ----
    std::vector<std::array<float,3>> centers;
    for(int r:train_rows){ auto&im=imgs[r]; float cx=0,cy=0,cz=0;
        for(int k=0;k<3;k++){ cx+=im.R[k*3+0]*im.t[k]; cy+=im.R[k*3+1]*im.t[k]; cz+=im.R[k*3+2]*im.t[k]; }
        centers.push_back({-cx,-cy,-cz}); }
    float mean[3]={0,0,0}; for(auto&c:centers)for(int k=0;k<3;k++)mean[k]+=c[k]; for(int k=0;k<3;k++)mean[k]/=centers.size();
    double radius=0; for(auto&c:centers){ double d=0; for(int k=0;k<3;k++){double e=c[k]-mean[k];d+=e*e;} radius=std::max(radius,std::sqrt(d)); } radius*=1.1;
    fprintf(stderr,"[load] extent=%.6f\n",radius);

    // ---- points / colors ----
    int64_t np=pts.size(); std::vector<float> pxyz(np*3),pcol(np*3);
    for(int64_t i=0;i<np;i++)for(int k=0;k<3;k++){ pxyz[i*3+k]=pts[i].xyz[k]; pcol[i*3+k]=pts[i].rgb[k]/255.0f; }
    auto points=upload_f32(pxyz.data(),{np,3}); auto colors=upload_f32(pcol.data(),{np,3});

    // ---- init gaussians ----
    const double sh_c0=0.5/std::sqrt(M_PI);
    GaussianParameters gp=point_cloud_parameters(points,colors,opt.pcd_init_opacity,sh_c0);
    auto sh_degree=std::make_shared<ActiveShDegree>(ActiveShDegree{0});
    TrainingSchedule sched=training_schedule(opt);
    bool structure=false,densification=false;
    for(auto&[it,ev]:sched.density_iterations){ structure|=ev.structure_densify; densification|=ev.long_axis_split; }
    densification|=structure;
    StorageSettings ss{opt.probe_split_ratio_threshold,opt.adam_beta1,opt.adam_beta2,opt.adam_eps,opt.feature_lr,opt.feature_rest_lr,opt.opacity_lr};
    auto storage=createTrainingStorage(gp,ss,RetainedStatistics{structure,densification},opt.initial_capacity,
        lr_steps(opt.position_lr_init*radius,opt.position_lr_final*radius,opt.iterations),
        lr_steps(opt.scaling_lr_init,opt.scaling_lr_final,opt.iterations),
        lr_steps(opt.rotation_lr_init,opt.rotation_lr_final,opt.iterations));
    std::vector<float> pT(np*3); for(int64_t i=0;i<np;i++)for(int k=0;k<3;k++)pT[k*np+i]=pxyz[i*3+k];
    auto points_T=host_f32(pT.data(),{3,np});
    addInitialGaussians(*storage,sh_degree->value,!opt.no_sample_bbox_faces,points_T);
    fprintf(stderr,"[init] gaussians=%lld\n",(long long)storage->gaussian_count);

    // ---- source cameras (full res) ----
    std::vector<CamSrc> src;
    for(int r:train_rows){ auto&im=imgs[r]; auto&cc=cam_by_id[im.camera_id]; CamSrc cd; cd.uid=(int)src.size(); cd.h=cc.height; cd.w=cc.width;
        cd.model=cc.model;
        cd.tanfovx=(float)((double)cc.width/(2.0*cc.fx)); cd.tanfovy=(float)((double)cc.height/(2.0*cc.fy));
        for(int k=0;k<9;k++)cd.Rwc[k]=im.R[k]; for(int k=0;k<3;k++)cd.T[k]=im.t[k];
        src.push_back(std::move(cd)); }
    int64_t ncam=src.size();
    par_for(ncam,[&](int64_t i){
        std::string path=opt.source_path+"/"+opt.images+"/"+imgs[train_rows[i]].name;
        if(!load_image(path,src[i].img)){ fprintf(stderr,"image fail %s\n",path.c_str()); std::exit(1); }
    });

    // ---- transforms (stacked, full-res order) ----
    std::vector<float> view_all(ncam*16),center_all(ncam*3),rot_all(ncam*9);
    std::vector<std::array<float,16>> views(ncam); std::vector<std::array<float,3>> centersF(ncam); std::vector<std::array<float,9>> rots(ncam);
    for(int64_t i=0;i<ncam;i++){ pack_transforms(src[i],views[i].data(),centersF[i].data(),rots[i].data());
        for(int k=0;k<16;k++)view_all[i*16+k]=views[i][k]; for(int k=0;k<3;k++)center_all[i*3+k]=centersF[i][k]; for(int k=0;k<9;k++)rot_all[i*9+k]=rots[i][k]; }
    auto stacked=std::make_pair(upload_f32(view_all.data(),{ncam,4,4}),upload_f32(center_all.data(),{ncam,3}));

    // ---- image stacks per resolution level ----
    // level 0 = full res; levels 1.. = downscales (sched.resolution_schedule scales)
    std::vector<double> scales; for(auto&[sc,en]:sched.resolution_schedule) scales.push_back(sc);
    int nlevels=1+(int)scales.size();
    // images_per_level[level][cam] = Image
    std::vector<std::vector<Image>> imgs_level(nlevels);
    imgs_level[0].resize(ncam); for(int64_t i=0;i<ncam;i++) imgs_level[0][i]=src[i].img;
    for(int l=0;l<(int)scales.size();++l){ imgs_level[l+1].resize(ncam);
        par_for(ncam,[&](int64_t i){ imgs_level[l+1][i]=downscale_aa(src[i].img,scales[l]); }); }
    // upload stack per level: pack CHW on host in parallel, one H2D per level
    std::vector<at::Tensor> stacks(nlevels);
    std::vector<int> stackH(nlevels),stackW(nlevels);
    for(int l=0;l<nlevels;l++){
        int H=imgs_level[l][0].h,W=imgs_level[l][0].w; stackH[l]=H; stackW[l]=W;
        auto stack=at::empty({ncam,3,H,W},at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
        std::vector<uint8_t> host((size_t)ncam*3*H*W);
        par_for(ncam,[&](int64_t i){ const Image&im=imgs_level[l][i]; size_t base=(size_t)i*3*H*W;
            for(int64_t p=0;p<(int64_t)H*W;p++) for(int c=0;c<3;c++) host[base+(size_t)c*H*W+p]=im.rgb[p*3+c]; });
        cudaMemcpyAsync(stack.data_ptr(),host.data(),host.size(),cudaMemcpyHostToDevice,c10::cuda::getCurrentCUDAStream());
        cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream());
        stacks[l]=stack;
    }
    // resolution_cameras[level][cam] = BuiltCam
    std::vector<std::vector<BuiltCam>> resolution_cameras(nlevels);
    for(int l=0;l<nlevels;l++){
        resolution_cameras[l].resize(ncam);
        for(int64_t i=0;i<ncam;i++){
            instantgs::Camera cam; cam.uid=src[i].uid; cam.image_height=stackH[l]; cam.image_width=stackW[l];
            cam.world_view_transform=upload_f32(views[i].data(),{4,4});
            cam.camera_center=upload_f32(centersF[i].data(),{3});
            cam.view_rotation=upload_f32(rots[i].data(),{3,3});
            cam.tanfovx=src[i].tanfovx; cam.tanfovy=src[i].tanfovy; cam.model=src[i].model;
            cam.image_stack_index={stacks[l],(int64_t)i};
            cam.target=stacks[l].select(0,(int64_t)i);
            resolution_cameras[l][i]=BuiltCam{std::move(cam),stackH[l],stackW[l]};
        }
    }

    // ---- sample_camera_batches (verbatim) ----
    PyRng rng; rng.seed(0);
    std::vector<int> rows(ncam); std::iota(rows.begin(),rows.end(),0);
    std::vector<int> stack(rows.rbegin(),rows.rend());
    // shapes from full-res resolution_key (height,width)
    std::map<std::array<int,2>,int> ids; std::vector<int> shapes(ncam);
    for(int64_t i=0;i<ncam;i++){ auto key=std::array<int,2>{src[i].h,src[i].w}; auto it=ids.find(key); if(it==ids.end()){ int id=(int)ids.size(); ids[key]=id; shapes[i]=id;} else shapes[i]=it->second; }
    std::map<int,int> counts; for(int s:shapes)counts[s]++;
    std::vector<std::set<int>> used(nlevels);
    std::vector<std::pair<int,std::vector<int>>> raw;
    for(int iteration=1;iteration<opt.iterations;iteration++){
        auto [size,ridx]=sched.iteration_plan[iteration];
        std::vector<int> batch;
        while((int)batch.size()<size){
            if(stack.empty()) stack=shuffled_stack(rng,rows);
            if(batch.empty()){ batch.push_back(stack.back()); stack.pop_back(); continue; }
            int shape=shapes[batch[0]];
            if((int)batch.size()==counts[shape]) break;
            int found=-1;
            for(int j=(int)stack.size()-1;j>=0;--j){ int row=stack[j]; if(shapes[row]==shape&&std::find(batch.begin(),batch.end(),row)==batch.end()){found=j;break;} }
            if(found<0){ auto sh=shuffled_stack(rng,rows); stack.insert(stack.begin(),sh.begin(),sh.end()); continue; }
            int row=stack[found]; batch.push_back(row); stack[found]=stack.back(); stack.pop_back();
        }
        for(int b:batch)used[ridx].insert(b);
        raw.emplace_back(iteration,std::move(batch));
    }
    std::vector<instantgs::Camera> selected; std::vector<std::map<int,int>> indices(nlevels);
    for(int l=0;l<nlevels;l++){
        std::vector<int> drawn(used[l].begin(),used[l].end()); std::sort(drawn.begin(),drawn.end());
        for(int row:drawn){ indices[l][row]=(int)selected.size(); selected.push_back(resolution_cameras[l][row].cam); }
    }
    std::vector<std::pair<int64_t,std::vector<size_t>>> batches;
    for(auto&[it,batch]:raw){ int ridx=sched.iteration_plan[it].second; std::vector<size_t> rb; for(int b:batch)rb.push_back((size_t)indices[ridx][b]); batches.emplace_back((int64_t)it,std::move(rb)); }
    fprintf(stderr,"[batch] %zu batches, %zu selected cameras, %d levels\n",batches.size(),selected.size(),nlevels);

    // ---- background ----
    std::array<float,3> bg_color=opt.white_background?std::array<float,3>{1,1,1}:std::array<float,3>{0,0,0};
    auto background=upload_f32(bg_color.data(),{3});

    // ---- compile + prepare ----
    CompiledSchedule cs=compile_schedule(opt,sched,radius);
    TrainingInputs inputs;
    inputs.storage=storage; inputs.sh_degree=sh_degree; inputs.background=background; inputs.bg_color=bg_color;
    inputs.extent=radius; inputs.compact_box_mult=(float)opt.compact_box_mult; inputs.freq_transmittance_threshold=opt.freq_transmittance_threshold;
    float dssim=(float)opt.lambda_dssim;
    inputs.loss=TrainingLossSettings{(float)(0.01*0.01),(float)(0.03*0.03),1.0f-dssim,dssim,(float)opt.lambda_l2};
    inputs.freq=FreqSettings{opt.freq_opacity_threshold,0.1*cs.density.structure.selection.structure_grad_threshold,opt.eta_high_threshold,opt.eta_low_threshold,opt.probe_radius};
    inputs.schedule=cs; inputs.seed=0; inputs.batches=batches; inputs.cameras=selected; inputs.stacked=stacked;

    fprintf(stderr,"[prepare] building training state...\n");
    auto state=prepareTrainingState(inputs);
    fprintf(stderr,"[train] start %d iterations (structure tensor %.4fs)\n",opt.iterations,state->structure_tensor_time_sec);
    double t_train=0, t_densify=0;
    for(int it=1;it<opt.iterations;it++){
        auto _t0=std::chrono::steady_clock::now();
        state->train_step((size_t)it);
        auto _t1=std::chrono::steady_clock::now();
        t_train+=std::chrono::duration<double>(_t1-_t0).count();
        if(sched.density_iterations.count(it)){
            long long before=(long long)storage->gaussian_count;
            state->densify_and_prune((size_t)it);
            auto _t2=std::chrono::steady_clock::now();
            t_densify+=std::chrono::duration<double>(_t2-_t1).count();
            fprintf(stderr,"[densify] iter %d  %lld -> %lld\n",it,before,(long long)storage->gaussian_count);
        }
        if(it%100==0) fprintf(stderr,"[train] iter %d  gaussians=%lld\n",it,(long long)state->parameters.xyz.size(0));
    }
    fprintf(stderr,"[time] train_step=%.3fs densify=%.3fs\n",t_train,t_densify);
    state->finalize_training();
    fprintf(stderr,"[done] final gaussians=%lld\n",(long long)state->parameters.xyz.size(0));
    if(!opt.bench){ system(("mkdir -p "+opt.model_path).c_str());
    std::string ply=opt.model_path+"/point_cloud.ply";
    save_ply(ply,state->parameters);
    fprintf(stderr,"[save] %s\n",ply.c_str());
    { const double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-t_wall0).count();
      const long long g=(long long)state->parameters.xyz.size(0);
      FILE* rf=fopen((opt.model_path+"/result.json").c_str(),"wb");
      if(rf){ fprintf(rf,"{\n  \"seconds\": %.3f,\n  \"train_step_seconds\": %.3f,\n  \"gaussians\": %lld,\n  \"iterations\": %d,\n  \"algo\": \"upstream\"\n}\n",secs,t_train,g,opt.iterations); fclose(rf); } } }

    // ---- render eval (PSNR on full-res views) ----
    if(!opt.bench){
        ForwardScratch scratch(background.options());
        int K=std::min<int>(8,(int)ncam); double psnr_sum=0; int cnt=0;
        for(int i=0;i<K;i++){
            instantgs::Camera cam; cam.uid=src[i].uid; cam.image_height=src[i].h; cam.image_width=src[i].w;
            cam.world_view_transform=upload_f32(views[i].data(),{4,4});
            cam.camera_center=upload_f32(centersF[i].data(),{3});
            cam.view_rotation=upload_f32(rots[i].data(),{3,3});
            cam.tanfovx=src[i].tanfovx; cam.tanfovy=src[i].tanfovy; cam.model=src[i].model;
            cam.image_stack_index={stacks[0],(int64_t)i}; cam.target=stacks[0].select(0,(int64_t)i);
            auto out=at::empty({3,src[i].h,src[i].w},at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
            renderForward<FORWARD::Variant::kRender>(background,state->parameters,cam,3,(float)opt.compact_box_mult,scratch,out,(float)radius);
            cudaDeviceSynchronize();
            std::vector<uint8_t> got((size_t)3*src[i].h*src[i].w);
            cudaMemcpy(got.data(),out.data_ptr(),got.size(),cudaMemcpyDeviceToHost);
            double mse=0; size_t n=(size_t)src[i].h*src[i].w;
            for(size_t p=0;p<n;p++) for(int c=0;c<3;c++){ double d=(double)got[(c*src[i].h)*src[i].w+p]-src[i].img.rgb[p*3+c]; mse+=d*d; }
            mse/=(n*3); double psnr=10.0*std::log10(255.0*255.0/std::max(1e-10,mse));
            fprintf(stderr,"[eval] view %d  PSNR=%.3f dB\n",i,psnr); psnr_sum+=psnr; cnt++;
            if(i==0){
                FILE* fr=fopen((opt.model_path+"/preview_render.ppm").c_str(),"wb");
                fprintf(fr,"P6\n%d %d\n255\n",src[i].w,src[i].h);
                for(size_t p=0;p<n;p++){ uint8_t px[3]={got[p],got[n+p],got[2*n+p]}; fwrite(px,1,3,fr); } fclose(fr);
                FILE* ft=fopen((opt.model_path+"/preview_target.ppm").c_str(),"wb");
                fprintf(ft,"P6\n%d %d\n255\n",src[i].w,src[i].h);
                fwrite(src[i].img.rgb.data(),1,n*3,ft); fclose(ft);
            }
        }
        if(cnt) fprintf(stderr,"[eval] mean PSNR=%.3f dB over %d views\n",psnr_sum/cnt,cnt);
    }
    state->release_buffers();
    return 0;
}