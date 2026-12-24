#pragma once
// Zero-overhead host ELF loader & kernel launch bridge for acc-a5 compiled Ascend A5 kernels.
//
// Loads each ELF binary once via aclrtBinaryLoadFromData + aclrtBinaryGetFunction
// (supporting Cube-only, Vector-only, and Mixed AIC+AIV ELFs) and launches via
// aclrtLaunchKernelWithHostArgs on the caller's aclrtStream (100% NPUGraph capture-compatible).

#include <acl/acl.h>
#include <dlfcn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace tpot41 {
namespace acc_a5 {

enum class CoreType : uint8_t {
    Cube = 0,
    Vector = 1,
    Mixed = 2,
};

inline uint32_t to_acl_magic(CoreType core) noexcept {
    switch (core) {
        case CoreType::Cube:
            return ACL_RT_BINARY_MAGIC_ELF_CUBE_CORE;
        case CoreType::Vector:
            return ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        case CoreType::Mixed:
        default:
            return ACL_RT_BINARY_MAGIC_ELF_AICORE;
    }
}

// Resolve the base ELF directory:
//   1. TPOT41_ACC_A5_ELF_DIR environment variable (if set and non-empty)
//   2. <dir containing this .so>/elfs  (via dladdr, fully relocatable)
//   3. Compile-time TPOT41_ACC_A5_ELF_DIR_DEFAULT fallback
inline const std::string& default_elf_dir() {
    static const std::string dir = []() -> std::string {
        if (const char* env = std::getenv("TPOT41_ACC_A5_ELF_DIR"); env && env[0] != '\0') {
            return std::string(env);
        }
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&default_elf_dir), &info) != 0 && info.dli_fname) {
            std::string so_path(info.dli_fname);
            const auto slash = so_path.find_last_of('/');
            if (slash != std::string::npos) {
                return so_path.substr(0, slash) + "/elfs";
            }
        }
#ifdef TPOT41_ACC_A5_ELF_DIR_DEFAULT
        return std::string(TPOT41_ACC_A5_ELF_DIR_DEFAULT);
#else
        return std::string("elfs");
#endif
    }();
    return dir;
}

inline std::string resolve_elf_path(const char* rel_or_abs_path) {
    if (!rel_or_abs_path || rel_or_abs_path[0] == '\0') {
        return {};
    }
    if (rel_or_abs_path[0] == '/') {
        return std::string(rel_or_abs_path);
    }
    const std::string& base = default_elf_dir();
    if (!base.empty() && base.back() == '/') {
        return base + rel_or_abs_path;
    }
    return base + "/" + rel_or_abs_path;
}

// Cached loaded binary handle (kept alive for process lifetime to avoid redundant loads).
struct LoadedBinary {
    std::vector<char> image;
    aclrtBinHandle bin = nullptr;
    CoreType core = CoreType::Mixed;

    LoadedBinary() = default;
    LoadedBinary(const LoadedBinary&) = delete;
    LoadedBinary& operator=(const LoadedBinary&) = delete;

    ~LoadedBinary() {
        if (bin != nullptr) {
            aclrtBinaryUnLoad(bin);
            bin = nullptr;
        }
    }
};

class BinaryRegistry {
public:
    static BinaryRegistry& instance() {
        static BinaryRegistry reg;
        return reg;
    }

    int load_from_data(const std::string& key,
                       const void* data,
                       size_t size,
                       CoreType core,
                       aclrtBinHandle* out_bin) {
        if (!data || size == 0 || !out_bin) {
            return -1;
        }
        std::lock_guard<std::mutex> lock(mu_);
        auto it = bins_.find(key);
        if (it != bins_.end()) {
            *out_bin = it->second->bin;
            return 0;
        }

        auto entry = std::make_unique<LoadedBinary>();
        entry->core = core;
        entry->image.resize(size);
        std::memcpy(entry->image.data(), data, size);

        aclrtBinaryLoadOption magic_opt{};
        magic_opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        magic_opt.value.magic = to_acl_magic(core);
        aclrtBinaryLoadOptions opts{};
        opts.options = &magic_opt;
        opts.numOpt = 1;

        aclError err = aclrtBinaryLoadFromData(
            entry->image.data(), entry->image.size(), &opts, &entry->bin);
        if (err != ACL_SUCCESS || entry->bin == nullptr) {
            const char* msg = aclGetRecentErrMsg();
            std::fprintf(stderr,
                         "[acc-a5] aclrtBinaryLoadFromData(%s, core=%u) failed (%d): %s\n",
                         key.c_str(), static_cast<unsigned>(core), static_cast<int>(err),
                         msg ? msg : "");
            return -2;
        }
        *out_bin = entry->bin;
        bins_.emplace(key, std::move(entry));
        return 0;
    }

    int load_from_file(const char* rel_or_abs_path, CoreType core, aclrtBinHandle* out_bin) {
        if (!rel_or_abs_path || !out_bin) {
            return -1;
        }
        const std::string full_path = resolve_elf_path(rel_or_abs_path);
        const std::string key = full_path + "#" + std::to_string(static_cast<unsigned>(core));
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = bins_.find(key);
            if (it != bins_.end()) {
                *out_bin = it->second->bin;
                return 0;
            }
        }

        std::ifstream file(full_path, std::ios::binary);
        if (!file) {
            std::fprintf(stderr, "[acc-a5] failed to open ELF file: %s\n", full_path.c_str());
            return -3;
        }
        std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
        if (bytes.empty()) {
            std::fprintf(stderr, "[acc-a5] empty ELF file: %s\n", full_path.c_str());
            return -4;
        }
        return load_from_data(key, bytes.data(), bytes.size(), core, out_bin);
    }

private:
    std::mutex mu_;
    std::unordered_map<std::string, std::unique_ptr<LoadedBinary>> bins_;
};

// Natural C-struct ABI argument packer (zero heap allocation, stack-resident).
namespace detail {

template <typename T>
using decayed_arg_t = std::conditional_t<
    std::is_pointer_v<std::decay_t<T>>,
    uintptr_t,
    std::conditional_t<std::is_same_v<std::decay_t<T>, std::nullptr_t>,
                       uintptr_t,
                       std::decay_t<T>>>;

constexpr size_t align_up(size_t offset, size_t alignment) noexcept {
    return (offset + alignment - 1u) & ~(alignment - 1u);
}

template <typename... Args>
struct ArgPackLayout;

template <>
struct ArgPackLayout<> {
    static constexpr size_t size = 0;
    static constexpr size_t max_align = 1;
};

template <typename First, typename... Rest>
struct ArgPackLayout<First, Rest...> {
private:
    using F = decayed_arg_t<First>;
    static constexpr size_t f_align = alignof(F);
    using Tail = ArgPackLayout<Rest...>;

public:
    static constexpr size_t max_align = (f_align > Tail::max_align) ? f_align : Tail::max_align;
    static constexpr size_t size = []() constexpr {
        size_t off = 0;
        const size_t aligns[] = {alignof(decayed_arg_t<First>), alignof(decayed_arg_t<Rest>)...};
        const size_t sizes[] = {sizeof(decayed_arg_t<First>), sizeof(decayed_arg_t<Rest>)...};
        for (size_t i = 0; i < 1 + sizeof...(Rest); ++i) {
            off = align_up(off, aligns[i]);
            off += sizes[i];
        }
        return align_up(off, max_align);
    }();
};

inline void pack_one(uint8_t* /*buf*/, size_t& /*off*/) noexcept {}

template <typename First, typename... Rest>
inline void pack_one(uint8_t* buf, size_t& off, First&& first, Rest&&... rest) noexcept {
    using F = decayed_arg_t<First>;
    static_assert(std::is_trivially_copyable_v<F>, "kernel arguments must be trivially copyable");
    off = align_up(off, alignof(F));
    F val{};
    if constexpr (std::is_pointer_v<std::decay_t<First>>) {
        val = reinterpret_cast<uintptr_t>(first);
    } else if constexpr (std::is_same_v<std::decay_t<First>, std::nullptr_t>) {
        val = 0;
    } else {
        val = static_cast<F>(first);
    }
    std::memcpy(buf + off, &val, sizeof(F));
    off += sizeof(F);
    if constexpr (sizeof...(Rest) > 0) {
        pack_one(buf, off, std::forward<Rest>(rest)...);
    }
}

}  // namespace detail

// Zero-overhead handle for a single acc-a5 compiled kernel function.
// Construct as a function-local `static Kernel k("op/kernel.elf", "kernel_sym", CoreType::Mixed);`
// so binary loading & symbol resolution happen exactly once, and every subsequent launch
// is a single aclrtLaunchKernelWithHostArgs call (NPUGraph capture-compatible).
class Kernel {
public:
    Kernel(const char* elf_path, const char* func_name, CoreType core = CoreType::Mixed)
        : elf_path_(elf_path), func_name_(func_name), core_(core) {}

    Kernel(const char* key,
           const void* elf_data,
           size_t elf_size,
           const char* func_name,
           CoreType core = CoreType::Mixed)
        : elf_path_(key),
          func_name_(func_name),
          core_(core),
          embedded_data_(elf_data),
          embedded_size_(elf_size) {}

    int ensure_loaded() noexcept {
        std::call_once(init_flag_, [this]() {
            aclrtBinHandle bin = nullptr;
            int rc = 0;
            if (embedded_data_ != nullptr && embedded_size_ > 0) {
                rc = BinaryRegistry::instance().load_from_data(
                    elf_path_, embedded_data_, embedded_size_, core_, &bin);
            } else {
                rc = BinaryRegistry::instance().load_from_file(elf_path_, core_, &bin);
            }
            if (rc != 0 || bin == nullptr) {
                init_rc_ = rc != 0 ? rc : -5;
                return;
            }
            aclError err = aclrtBinaryGetFunction(bin, func_name_, &func_);
            if (err != ACL_SUCCESS || func_ == nullptr) {
                const char* msg = aclGetRecentErrMsg();
                std::fprintf(stderr,
                             "[acc-a5] aclrtBinaryGetFunction(%s, %s) failed (%d): %s\n",
                             elf_path_, func_name_, static_cast<int>(err), msg ? msg : "");
                init_rc_ = -6;
                return;
            }
            init_rc_ = 0;
        });
        return init_rc_;
    }

    int launch_raw(uint32_t block_dim,
                   aclrtStream stream,
                   void* args,
                   size_t args_size) noexcept {
        const int rc = ensure_loaded();
        if (rc != 0) {
            return rc;
        }
        aclError err = aclrtLaunchKernelWithHostArgs(
            func_, block_dim, stream, nullptr, args, args_size, nullptr, 0);
        if (err != ACL_SUCCESS) {
            const char* msg = aclGetRecentErrMsg();
            std::fprintf(stderr,
                         "[acc-a5] aclrtLaunchKernelWithHostArgs(%s, blocks=%u) failed (%d): %s\n",
                         func_name_, block_dim, static_cast<int>(err), msg ? msg : "");
            return static_cast<int>(err);
        }
        return 0;
    }

    template <typename... Args>
    int launch(uint32_t block_dim, aclrtStream stream, Args&&... args) noexcept {
        if constexpr (sizeof...(Args) == 0) {
            return launch_raw(block_dim, stream, nullptr, 0);
        } else {
            using Layout = detail::ArgPackLayout<Args...>;
            alignas(Layout::max_align) uint8_t buf[Layout::size];
            std::memset(buf, 0, Layout::size);
            size_t off = 0;
            detail::pack_one(buf, off, std::forward<Args>(args)...);
            return launch_raw(block_dim, stream, buf, Layout::size);
        }
    }

    aclrtFuncHandle handle() noexcept {
        return (ensure_loaded() == 0) ? func_ : nullptr;
    }

private:
    const char* elf_path_ = nullptr;
    const char* func_name_ = nullptr;
    CoreType core_ = CoreType::Mixed;
    const void* embedded_data_ = nullptr;
    size_t embedded_size_ = 0;
    std::once_flag init_flag_;
    aclrtFuncHandle func_ = nullptr;
    int init_rc_ = 0;
};

}  // namespace acc_a5
}  // namespace tpot41
