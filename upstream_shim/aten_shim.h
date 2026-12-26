// aten_shim.h — torch-free ATen/c10 compatibility layer.
// Lets the VERBATIM InstantGS C++/CUDA core compile & link without PyTorch.
// Implements only the ATen surface InstantGS actually uses: Tensor as a strided
// buffer view over a refcounted Storage, plus the CUDA guard/stream helpers.
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>
#include <array>
#include <stdexcept>
#include <sstream>
#include <string>
#include <algorithm>
#include <tuple>
#include <map>
#include <mutex>
namespace c10 { namespace cuda { inline cudaStream_t main_stream(); } }

// ------------------------------------------------------------------ error macros
namespace c10 {
inline void cudaCheck(cudaError_t e, const char* expr, const char* file, int line)
{
    if (e != cudaSuccess) {
        std::ostringstream os;
        os << "CUDA error " << cudaGetErrorString(e) << " (" << (int)e << ") at " << file << ":" << line
           << " for " << expr;
        throw std::runtime_error(os.str());
    }
}
inline void torchCheckFail(const char* file, int line, const std::string& msg)
{
    std::ostringstream os; os << "Check failed at " << file << ":" << line << ": " << msg;
    throw std::runtime_error(os.str());
}
template <class... Args>
inline std::string msgCat(Args&&... args)
{
    std::ostringstream os; (os << ... << args); return os.str();
}
}  // namespace c10
#define C10_CUDA_CHECK(expr) ::c10::cudaCheck((expr), #expr, __FILE__, __LINE__)
#define TORCH_CHECK(cond, ...) \
    do { if (!(cond)) ::c10::torchCheckFail(__FILE__, __LINE__, ::c10::msgCat(__VA_ARGS__)); } while (0)
#define TORCH_INTERNAL_ASSERT(cond, ...) TORCH_CHECK(cond, __VA_ARGS__)

namespace c10 {
// ------------------------------------------------------------------ device / dtype
enum class DeviceType : int8_t { CPU = 0, CUDA = 1 };
using DeviceIndex = int8_t;
struct Device {
    DeviceType type = DeviceType::CPU;
    DeviceIndex index = -1;
    Device() = default;
    Device(DeviceType t, DeviceIndex i = -1) : type(t), index(i) {}
    bool is_cuda() const { return type == DeviceType::CUDA; }
    bool is_cpu() const { return type == DeviceType::CPU; }
    bool operator==(const Device& o) const { return type == o.type && index == o.index; }
    bool operator!=(const Device& o) const { return !(*this == o); }
};

enum class ScalarType : int8_t { Byte = 0, Char, Short, Int, Long, Half, Float, Double, Bool };
inline size_t scalarTypeSize(ScalarType t)
{
    switch (t) {
        case ScalarType::Byte: case ScalarType::Char: case ScalarType::Bool: return 1;
        case ScalarType::Short: case ScalarType::Half: return 2;
        case ScalarType::Int: case ScalarType::Float: return 4;
        case ScalarType::Long: case ScalarType::Double: return 8;
    }
    return 0;
}
template <class T> struct CppTypeToScalarType;
template <> struct CppTypeToScalarType<float> { static constexpr ScalarType value = ScalarType::Float; };
template <> struct CppTypeToScalarType<double> { static constexpr ScalarType value = ScalarType::Double; };
template <> struct CppTypeToScalarType<int8_t> { static constexpr ScalarType value = ScalarType::Char; };
template <> struct CppTypeToScalarType<uint8_t> { static constexpr ScalarType value = ScalarType::Byte; };
template <> struct CppTypeToScalarType<int16_t> { static constexpr ScalarType value = ScalarType::Short; };
template <> struct CppTypeToScalarType<int32_t> { static constexpr ScalarType value = ScalarType::Int; };
template <> struct CppTypeToScalarType<int64_t> { static constexpr ScalarType value = ScalarType::Long; };
template <> struct CppTypeToScalarType<bool> { static constexpr ScalarType value = ScalarType::Bool; };

// ------------------------------------------------------------------ DataPtr / Storage
struct DataPtr {
    void* ptr_ = nullptr;
    void* ctx_ = nullptr;
    void (*deleter_)(void*) = nullptr;
    Device device_{};
    DataPtr() = default;
    DataPtr(void* p, void* c, void (*d)(void*), Device dev) : ptr_(p), ctx_(c), deleter_(d), device_(dev) {}
    void* get() const { return ptr_; }
    Device device() const { return device_; }
    template <class T> T* cast_context(void (*expected)(void*)) const {
        return (ctx_ && deleter_ == expected) ? static_cast<T*>(ctx_) : nullptr;
    }
    void release() { if (deleter_ && ctx_) deleter_(ctx_); ptr_ = ctx_ = nullptr; deleter_ = nullptr; }
};
struct StorageImpl {
    DataPtr data_ptr_;
    size_t nbytes_ = 0;
    ~StorageImpl() { data_ptr_.release(); }
};
class Storage {
public:
    struct use_byte_size_t {};
    std::shared_ptr<StorageImpl> impl_;
    Storage() = default;
    Storage(use_byte_size_t, size_t nbytes, DataPtr ptr) : impl_(std::make_shared<StorageImpl>()) {
        impl_->data_ptr_ = ptr; impl_->nbytes_ = nbytes;
    }
    bool defined() const { return impl_ != nullptr; }
    DataPtr& data_ptr() { return impl_->data_ptr_; }
    const DataPtr& data_ptr() const { return impl_->data_ptr_; }
    void set_nbytes(size_t n) { impl_->nbytes_ = n; }
    size_t nbytes() const { return impl_ ? impl_->nbytes_ : 0; }
    void* data() const { return impl_ ? impl_->data_ptr_.get() : nullptr; }
};

// ------------------------------------------------------------------ IntArrayRef
class IntArrayRef {
public:
    const int64_t* data_ = nullptr;
    size_t size_ = 0;
    IntArrayRef() = default;
    IntArrayRef(const int64_t* d, size_t n) : data_(d), size_(n) {}
    IntArrayRef(const std::vector<int64_t>& v) : data_(v.data()), size_(v.size()) {}
    template <size_t N> IntArrayRef(const std::array<int64_t, N>& a) : data_(a.data()), size_(N) {}
    IntArrayRef(std::initializer_list<int64_t> l) : data_(l.begin()), size_(l.size()) {}
    const int64_t* data() const { return data_; }
    size_t size() const { return size_; }
    int64_t operator[](size_t i) const { return data_[i]; }
    const int64_t* begin() const { return data_; }
    const int64_t* end() const { return data_ + size_; }
    std::vector<int64_t> vec() const { return std::vector<int64_t>(data_, data_ + size_); }
};
inline std::ostream& operator<<(std::ostream& os, const IntArrayRef& a)
{
    os << "[";
    for (size_t i = 0; i < a.size(); ++i) { if (i) os << ", "; os << a[i]; }
    return os << "]";
}

// ------------------------------------------------------------------ TensorOptions
struct TensorOptions {
    ScalarType dtype_ = ScalarType::Float;
    Device device_{};
    TensorOptions() = default;
    TensorOptions dtype(ScalarType t) const { TensorOptions o = *this; o.dtype_ = t; return o; }
    TensorOptions device(Device d) const { TensorOptions o = *this; o.device_ = d; return o; }
    TensorOptions device(DeviceType t, int idx = -1) const {
        TensorOptions o = *this; o.device_ = Device(t, (int8_t)idx); return o;
    }
    ScalarType dtype() const { return dtype_; }
    Device device() const { return device_; }
};

// ------------------------------------------------------------------ TensorImpl / Tensor
struct TensorImpl {
    Storage storage_;
    std::vector<int64_t> sizes_;
    std::vector<int64_t> strides_;
    int64_t storage_offset_ = 0;
    ScalarType dtype_ = ScalarType::Float;
    Device device_{};
    bool defined_ = true;
};
}  // namespace c10

using c10::ScalarType;
using c10::Device;
using c10::DeviceType;
using c10::TensorOptions;
using c10::IntArrayRef;
using c10::Storage;
using c10::DataPtr;
using c10::TensorImpl;

// device helpers implemented in aten_shim_kernels.cu
void shimContigCopy(void* dst, const void* src, const int64_t* sizes, const int64_t* strides,
                    int64_t offset, size_t elem, int ndim, int64_t numel, bool cuda);
void shimFill(void* p, double value, ScalarType dtype, int64_t numel, bool cuda);
void shimArange(void* p, int64_t numel, ScalarType dtype, bool cuda);
void shimCast(void* dst, const void* src, ScalarType from, ScalarType to, int64_t numel, bool cuda);

inline std::vector<int64_t> contigStrides(const std::vector<int64_t>& sizes)
{
    std::vector<int64_t> s(sizes.size());
    int64_t acc = 1;
    for (int i = (int)sizes.size() - 1; i >= 0; --i) { s[i] = acc; acc *= sizes[i]; }
    return s;
}
inline int64_t numelOf(const std::vector<int64_t>& sizes)
{
    int64_t n = 1; for (int64_t v : sizes) n *= v; return n;
}

inline void* allocBytes(size_t bytes, Device dev, void** ctx_out);
void freeBytes(void* ctx);

// CPU accessor proxy (matches at::Tensor::accessor<T,N>() semantics).
template <class T, int N>
struct AccessorBase {
    char* base;
    const std::vector<int64_t>* sizes;
    const std::vector<int64_t>* strides;
    int d;
    int64_t off;
    auto operator[](int64_t i) const {
        int64_t o = off + i * (*strides)[d];
        if constexpr (N == 1) return *reinterpret_cast<T*>(base + o * (int64_t)sizeof(T));
        else return AccessorBase<T, N - 1>{base, sizes, strides, d + 1, o};
    }
    int64_t size(int k) const { return (*sizes)[d + k]; }
};

class Tensor {
public:
    mutable std::shared_ptr<TensorImpl> impl_;
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> p) : impl_(std::move(p)) {}

    bool defined() const { return impl_ != nullptr && impl_->defined_; }
    void reset() { impl_.reset(); }
    Tensor detach() const { return *this; }
    TensorImpl* unsafeGetTensorImpl() const { return impl_.get(); }

    int64_t dim() const { return (int64_t)impl_->sizes_.size(); }
    int64_t size(int i) const { return impl_->sizes_[i]; }
    IntArrayRef sizes() const { return IntArrayRef(impl_->sizes_); }
    IntArrayRef strides() const { return IntArrayRef(impl_->strides_); }
    int64_t stride(int i) const { return impl_->strides_[i]; }
    int64_t storage_offset() const { return impl_->storage_offset_; }
    int64_t numel() const { return impl_ ? numelOf(impl_->sizes_) : 0; }
    size_t element_size() const { return scalarTypeSize(impl_->dtype_); }
    size_t nbytes() const { return (size_t)numel() * element_size(); }
    ScalarType dtype() const { return impl_->dtype_; }
    ScalarType scalar_type() const { return impl_->dtype_; }
    Device device() const { return impl_->device_; }
    int get_device() const { return impl_->device_.is_cuda() ? impl_->device_.index : -1; }
    bool is_cuda() const { return impl_->device_.is_cuda(); }
    bool is_cpu() const { return impl_->device_.is_cpu(); }
    TensorOptions options() const { TensorOptions o; o.dtype_ = impl_->dtype_; o.device_ = impl_->device_; return o; }
    Storage& storage() { return impl_->storage_; }
    const Storage& storage() const { return impl_->storage_; }

    void* data_ptr() const {
        return static_cast<char*>(impl_->storage_.data_ptr().get()) + impl_->storage_offset_ * element_size();
    }
    template <class T> T* data_ptr() const { return static_cast<T*>(data_ptr()); }
    template <class T> const T* const_data_ptr() const { return static_cast<const T*>(data_ptr()); }
    template <class T> T* mutable_data_ptr() const { return static_cast<T*>(data_ptr()); }

    template <class T, int N> auto accessor() const {
        return AccessorBase<T, N>{static_cast<char*>(data_ptr()), &impl_->sizes_, &impl_->strides_, 0, 0};
    }

    bool is_contiguous() const {
        auto cs = contigStrides(impl_->sizes_);
        return cs == impl_->strides_;
    }

    bool has_storage() const { return impl_ && impl_->storage_.data_ptr().get(); }

    // ---- set_ overloads (const: Tensor is a handle, mutates shared impl IN PLACE to preserve identity) ----
    void set_() const { ensureImpl(); impl_->defined_ = false; impl_->storage_ = Storage(); impl_->sizes_.clear(); impl_->strides_.clear(); impl_->storage_offset_ = 0; }
    void set_(Storage s, int64_t offset, IntArrayRef sizes) const {
        ensureImpl();
        impl_->defined_ = true;
        impl_->storage_ = std::move(s);
        impl_->storage_offset_ = offset;
        impl_->sizes_ = sizes.vec();
        impl_->strides_ = contigStrides(impl_->sizes_);
    }
    void set_(Storage s, int64_t offset, IntArrayRef sizes, IntArrayRef strides) const {
        ensureImpl();
        impl_->defined_ = true;
        impl_->storage_ = std::move(s);
        impl_->storage_offset_ = offset;
        impl_->sizes_ = sizes.vec();
        impl_->strides_ = strides.vec();
    }
    void set_(const Tensor& t) const {
        if (!t.defined()) { set_(); return; }
        ensureImpl();
        *impl_ = *t.impl_;
    }

    Tensor new_empty(IntArrayRef shape) const;
    std::vector<Tensor> split_with_sizes(IntArrayRef lengths, int dim = 0) const;
    std::tuple<Tensor, Tensor> min(int dim) const;
    std::tuple<Tensor, Tensor> max(int dim) const;

    // ---- views ----
    Tensor slice(int dim, int64_t start, int64_t end) const {
        auto ni = std::make_shared<TensorImpl>(*impl_);
        if (end < 0) end += ni->sizes_[dim];
        if (start < 0) start += ni->sizes_[dim];
        ni->storage_offset_ += start * ni->strides_[dim];
        ni->sizes_[dim] = end - start;
        return Tensor(ni);
    }
    Tensor narrow(int dim, int64_t start, int64_t len) const { return slice(dim, start, start + len); }
    Tensor select(int dim, int64_t idx) const {
        auto ni = std::make_shared<TensorImpl>(*impl_);
        ni->storage_offset_ += idx * ni->strides_[dim];
        ni->sizes_.erase(ni->sizes_.begin() + dim);
        ni->strides_.erase(ni->strides_.begin() + dim);
        return Tensor(ni);
    }
    Tensor view(IntArrayRef shape) const {
        auto ni = std::make_shared<TensorImpl>(*impl_);
        ni->sizes_ = shape.vec();
        ni->strides_ = contigStrides(ni->sizes_);
        return Tensor(ni);
    }
    Tensor view(ScalarType t) const {
        auto ni = std::make_shared<TensorImpl>(*impl_);
        size_t old_e = scalarTypeSize(ni->dtype_), new_e = scalarTypeSize(t);
        int last = (int)ni->sizes_.size() - 1;
        ni->sizes_[last] = ni->sizes_[last] * (int64_t)old_e / (int64_t)new_e;
        ni->storage_offset_ = ni->storage_offset_ * (int64_t)old_e / (int64_t)new_e;
        ni->dtype_ = t;
        ni->strides_ = contigStrides(ni->sizes_);
        return Tensor(ni);
    }
    Tensor as_strided(IntArrayRef sizes, IntArrayRef strides, int64_t offset) const {
        auto ni = std::make_shared<TensorImpl>(*impl_);
        ni->sizes_ = sizes.vec();
        ni->strides_ = strides.vec();
        ni->storage_offset_ = offset;
        return Tensor(ni);
    }
    Tensor as_strided(IntArrayRef sizes, IntArrayRef strides) const {
        return as_strided(sizes, strides, impl_->storage_offset_);
    }

    Tensor contiguous() const;
    Tensor cpu() const;
    Tensor to(ScalarType t) const;
    Tensor to(Device d) const;
    const Tensor& copy_(const Tensor& src) const;

private:
    void ensureImpl() const { if (!impl_) impl_ = std::make_shared<TensorImpl>(); }
};

// ------------------------------------------------------------------ allocation
// Caching allocator: reuse freed device blocks instead of cudaFree (which forces
// a device sync). Single-stream training => reuse on the same stream is ordered
// and safe. This removes the per-iteration malloc/free sync overhead.
struct AllocCtx { void* ptr; bool cuda; size_t bytes; };
namespace alloc_pool {
inline std::mutex& mu() { static std::mutex m; return m; }
inline std::map<size_t, std::vector<void*>>& fl() { static std::map<size_t, std::vector<void*>> f; return f; }
inline size_t roundSize(size_t b) {
    if (b <= (1u << 20)) return (b + 511) & ~511ull;
    return (b + (2u << 20) - 1) & ~((2u << 20) - 1ull);
}
inline void* get(size_t bytes, size_t& key) {
    std::lock_guard<std::mutex> g(mu());
    auto& f = fl();
    // Exact-size LIFO first: steady-state alloc/free patterns then reuse the SAME
    // pointer every iteration, so CUDA-graph node params stay unchanged and the
    // per-iteration cudaGraphExecKernelNodeSetParams updates are skipped.
    auto ex = f.find(bytes);
    if (ex != f.end() && !ex->second.empty()) {
        void* p = ex->second.back(); ex->second.pop_back();
        key = bytes;
        if (ex->second.empty()) f.erase(ex);
        return p;
    }
    auto it = f.lower_bound(bytes);
    if (it != f.end() && !it->second.empty()) {
        void* p = it->second.back(); it->second.pop_back();
        key = it->first;
        if (it->second.empty()) f.erase(it);
        return p;
    }
    return nullptr;
}
inline void put(void* p, size_t bytes) { std::lock_guard<std::mutex> g(mu()); fl()[bytes].push_back(p); }
inline void drain() {
    std::lock_guard<std::mutex> g(mu());
    for (auto& kv : fl()) for (void* p : kv.second) cudaFree(p);
    fl().clear();
}
}  // namespace alloc_pool
inline void freeBytes(void* ctx) {
    auto* a = static_cast<AllocCtx*>(ctx);
    if (a->cuda) alloc_pool::put(a->ptr, a->bytes); else std::free(a->ptr);
    delete a;
}
inline void* allocBytes(size_t bytes, Device dev, void** ctx_out)
{
    auto* a = new AllocCtx();
    a->cuda = dev.is_cuda();
    if (bytes == 0) bytes = 1;
    if (a->cuda) {
        size_t r = alloc_pool::roundSize(bytes);
        size_t key = r;
        void* p = alloc_pool::get(r, key);
        if (!p) C10_CUDA_CHECK(cudaMalloc(&p, r));
        a->ptr = p; a->bytes = key;
    } else { a->ptr = std::malloc(bytes); a->bytes = bytes; }
    *ctx_out = a;
    return a->ptr;
}

namespace detail {
inline Tensor makeTensor(IntArrayRef shape, const TensorOptions& opt)
{
    auto impl = std::make_shared<TensorImpl>();
    impl->sizes_ = shape.vec();
    impl->strides_ = contigStrides(impl->sizes_);
    impl->dtype_ = opt.dtype_;
    impl->device_ = opt.device_;
    if (impl->device_.is_cuda() && impl->device_.index < 0) impl->device_.index = 0;
    size_t bytes = (size_t)numelOf(impl->sizes_) * scalarTypeSize(opt.dtype_);
    void* ctx = nullptr;
    void* p = allocBytes(bytes, impl->device_, &ctx);
    impl->storage_ = Storage(Storage::use_byte_size_t(), bytes,
                             DataPtr(p, ctx, &freeBytes, impl->device_));
    return Tensor(impl);
}
}  // namespace detail

inline Tensor Tensor::new_empty(IntArrayRef shape) const { return detail::makeTensor(shape, options()); }

inline Tensor Tensor::contiguous() const
{
    if (is_contiguous()) return *this;
    Tensor out = detail::makeTensor(sizes(), options());
    shimContigCopy(out.data_ptr(), data_ptr(), impl_->sizes_.data(), impl_->strides_.data(),
                   0, element_size(), dim(), numel(), is_cuda());
    return out;
}
inline Tensor Tensor::cpu() const
{
    if (is_cpu()) return *this;
    Tensor c = contiguous();
    Tensor out = detail::makeTensor(sizes(), options().device(DeviceType::CPU));
    C10_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), c.data_ptr(), nbytes(), cudaMemcpyDeviceToHost, c10::cuda::main_stream()));
    C10_CUDA_CHECK(cudaStreamSynchronize(c10::cuda::main_stream()));
    return out;
}
inline Tensor Tensor::to(ScalarType t) const
{
    if (dtype() == t) return *this;
    Tensor c = contiguous();
    Tensor out = detail::makeTensor(sizes(), options().dtype(t));
    shimCast(out.data_ptr(), c.data_ptr(), dtype(), t, numel(), is_cuda());
    return out;
}
inline Tensor Tensor::to(Device d) const
{
    if (device() == d) return *this;
    Tensor c = contiguous();
    Tensor out = detail::makeTensor(sizes(), options().device(d));
    if (is_cuda() && d.is_cpu()) {
        C10_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), c.data_ptr(), nbytes(), cudaMemcpyDeviceToHost, c10::cuda::main_stream()));
        C10_CUDA_CHECK(cudaStreamSynchronize(c10::cuda::main_stream()));
    } else if (is_cpu() && d.is_cuda()) C10_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), c.data_ptr(), nbytes(), cudaMemcpyHostToDevice, c10::cuda::main_stream()));
    else C10_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), c.data_ptr(), nbytes(), cudaMemcpyDeviceToDevice, c10::cuda::main_stream()));
    return out;
}
inline const Tensor& Tensor::copy_(const Tensor& src) const
{
    Tensor s = src.contiguous();
    size_t bytes = nbytes();
    if (is_cuda() && s.is_cuda()) {
        if (dtype() == s.dtype()) C10_CUDA_CHECK(cudaMemcpyAsync(data_ptr(), s.data_ptr(), bytes, cudaMemcpyDeviceToDevice, c10::cuda::main_stream()));
        else shimCast(data_ptr(), s.data_ptr(), s.dtype(), dtype(), numel(), true);
    } else if (is_cuda()) {
        Tensor tmp = s.to(dtype());
        C10_CUDA_CHECK(cudaMemcpyAsync(data_ptr(), tmp.data_ptr(), bytes, cudaMemcpyHostToDevice, c10::cuda::main_stream()));
    } else if (s.is_cuda()) {
        Tensor h = s.cpu().to(dtype());
        std::memcpy(data_ptr(), h.data_ptr(), bytes);
    } else {
        Tensor tmp = s.to(dtype());
        std::memcpy(data_ptr(), tmp.data_ptr(), bytes);
    }
    return *this;
}

// ------------------------------------------------------------------ reductions / splits
inline std::tuple<Tensor, Tensor> detail_reduce(const Tensor& t, int dim, bool isMin)
{
    Tensor host = t.cpu().contiguous().to(ScalarType::Double);
    const double* h = host.const_data_ptr<double>();
    auto sizes = t.sizes().vec();
    const int64_t D = sizes[dim];
    std::vector<int64_t> osizes;
    for (size_t i = 0; i < sizes.size(); ++i) if ((int)i != dim) osizes.push_back(sizes[i]);
    if (osizes.empty()) osizes.push_back(1);
    const int64_t on = numelOf(osizes);
    int64_t inner = 1; for (size_t i = dim + 1; i < sizes.size(); ++i) inner *= sizes[i];
    int64_t outer = 1; for (int i = 0; i < dim; ++i) outer *= sizes[i];
    std::vector<double> vals(on); std::vector<int64_t> idx(on);
    for (int64_t o = 0; o < outer; ++o) for (int64_t in = 0; in < inner; ++in) {
        double best = isMin ? 1e308 : -1e308; int64_t bi = 0;
        for (int64_t k = 0; k < D; ++k) {
            double v = h[(o * D + k) * inner + in];
            if (isMin ? v < best : v > best) { best = v; bi = k; }
        }
        vals[o * inner + in] = best; idx[o * inner + in] = bi;
    }
    Tensor vhost = detail::makeTensor(osizes, TensorOptions().dtype(ScalarType::Double));
    std::memcpy(vhost.data_ptr(), vals.data(), on * 8);
    Tensor vcast = vhost.to(t.dtype());
    Tensor vt = detail::makeTensor(osizes, t.options());
    Tensor it = detail::makeTensor(osizes, t.options().dtype(ScalarType::Long));
    if (vt.is_cuda()) {
        C10_CUDA_CHECK(cudaMemcpy(vt.data_ptr(), vcast.data_ptr(), vt.nbytes(), cudaMemcpyHostToDevice));
        C10_CUDA_CHECK(cudaMemcpy(it.data_ptr(), idx.data(), it.nbytes(), cudaMemcpyHostToDevice));
    } else {
        std::memcpy(vt.data_ptr(), vcast.data_ptr(), vt.nbytes());
        std::memcpy(it.data_ptr(), idx.data(), it.nbytes());
    }
    return {vt, it};
}
inline std::vector<Tensor> Tensor::split_with_sizes(IntArrayRef lengths, int dim) const
{
    std::vector<Tensor> out;
    int64_t start = 0;
    for (size_t i = 0; i < lengths.size(); ++i) { out.push_back(narrow(dim, start, lengths[i])); start += lengths[i]; }
    return out;
}
inline std::tuple<Tensor, Tensor> Tensor::min(int dim) const { return detail_reduce(*this, dim, true); }
inline std::tuple<Tensor, Tensor> Tensor::max(int dim) const { return detail_reduce(*this, dim, false); }

// ------------------------------------------------------------------ free functions
namespace at {
using ::Tensor;
using c10::ScalarType;
using c10::Device;
using c10::DeviceType;
using c10::TensorOptions;
using c10::IntArrayRef;
using c10::Storage;
using c10::DataPtr;
using c10::TensorImpl;
constexpr ScalarType kByte = ScalarType::Byte;
constexpr ScalarType kChar = ScalarType::Char;
constexpr ScalarType kShort = ScalarType::Short;
constexpr ScalarType kInt = ScalarType::Int;
constexpr ScalarType kLong = ScalarType::Long;
constexpr ScalarType kHalf = ScalarType::Half;
constexpr ScalarType kFloat = ScalarType::Float;
constexpr ScalarType kDouble = ScalarType::Double;
constexpr ScalarType kBool = ScalarType::Bool;
constexpr DeviceType kCUDA = DeviceType::CUDA;
constexpr DeviceType kCPU = DeviceType::CPU;
struct Half { uint16_t x; };
struct NoGradGuard { NoGradGuard() {} ~NoGradGuard() {} };

inline Tensor empty(IntArrayRef shape, const TensorOptions& opt = TensorOptions())
{
    return detail::makeTensor(shape, opt);
}
inline Tensor empty(IntArrayRef shape, ScalarType t)
{
    return detail::makeTensor(shape, TensorOptions().dtype(t));
}
inline Tensor empty_like(const Tensor& t) { return detail::makeTensor(t.sizes(), t.options()); }
inline Tensor empty_like(const Tensor& t, const TensorOptions& opt) { return detail::makeTensor(t.sizes(), opt); }
inline Tensor zeros(IntArrayRef shape, const TensorOptions& opt = TensorOptions())
{
    Tensor t = detail::makeTensor(shape, opt);
    shimFill(t.data_ptr(), 0.0, opt.dtype_, t.numel(), t.is_cuda());
    return t;
}
inline Tensor full(IntArrayRef shape, double value, const TensorOptions& opt)
{
    Tensor t = detail::makeTensor(shape, opt);
    shimFill(t.data_ptr(), value, opt.dtype_, t.numel(), t.is_cuda());
    return t;
}
inline Tensor arange(int64_t end, const TensorOptions& opt)
{
    Tensor t = detail::makeTensor({end}, opt);
    shimArange(t.data_ptr(), end, opt.dtype_, t.is_cuda());
    return t;
}
inline void arange_out(Tensor& out, int64_t end)
{
    shimArange(out.data_ptr(), end, out.dtype(), out.is_cuda());
}
inline Tensor tensor(const std::vector<int64_t>& data, const TensorOptions& opt)
{
    Tensor t = detail::makeTensor({(int64_t)data.size()}, opt.dtype(kLong));
    if (t.is_cuda()) C10_CUDA_CHECK(cudaMemcpy(t.data_ptr(), data.data(), data.size() * 8, cudaMemcpyHostToDevice));
    else std::memcpy(t.data_ptr(), data.data(), data.size() * 8);
    return t;
}
}  // namespace at

// ------------------------------------------------------------------ c10::cuda helpers
namespace c10 { namespace cuda {
inline int current_device() { int d = 0; cudaGetDevice(&d); return d; }
// Dedicated NON-blocking stream. Returning the legacy default stream (0) would
// implicitly synchronize with every side stream upstream uses, serializing the
// whole pipeline. A private non-blocking stream avoids that.
inline cudaStream_t main_stream() {
    static cudaStream_t s = [] { cudaStream_t t = nullptr; cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking); return t; }();
    return s;
}
struct CUDAStream {
    cudaStream_t s = main_stream();
    cudaStream_t stream() const { return s; }
    operator cudaStream_t() const { return s; }
};
inline CUDAStream getCurrentCUDAStream() { return CUDAStream(); }
struct CUDAGuard {
    int prev_ = -1;
    explicit CUDAGuard(Device d) {
        if (d.is_cuda()) {
            cudaGetDevice(&prev_);
            int idx = d.index >= 0 ? d.index : 0;
            if (idx != prev_) cudaSetDevice(idx);
        }
    }
    explicit CUDAGuard(int idx) { cudaGetDevice(&prev_); if (idx != prev_) cudaSetDevice(idx); }
    ~CUDAGuard() { if (prev_ >= 0) cudaSetDevice(prev_); }
};
namespace CUDACachingAllocator { inline void emptyCache() { alloc_pool::drain(); } }
}}  // namespace c10::cuda

namespace at { using c10::cuda::CUDAGuard; }