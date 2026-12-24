// thread_local variables with GCC on Windows (MinGW), where GCC emulates them with the function below.
//
// GCC's own version (libgcc, emutls.c) keeps them in memory that a pthread key destructor frees. The C++ destructors of the
// same variables run later, when Windows calls the TLS callbacks of the program: every thread that ends after using a
// thread_local vector then reads freed memory and mostly crashes. Seen when a thread pool or a scheduler stops.
//
// This version is linked in its place. It frees the memory of a thread in the last TLS callback, after all destructors.
// The interface is fixed by the compiler: __emutls_object is what GCC emits for each thread_local variable.
#if defined(__MINGW32__) && defined(__GNUC__) && !defined(__clang__)

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct Slots {
    std::size_t count;
    void*       at[1];              // `count` variables of this thread, null until used
};

SRWLOCK lock = SRWLOCK_INIT;
std::uintptr_t last_index = 0;      // variables numbered so far, from 1
DWORD slots_key = TLS_OUT_OF_INDEXES;

void free_thread() noexcept {
    const DWORD key = __atomic_load_n(&slots_key, __ATOMIC_ACQUIRE);
    if (key == TLS_OUT_OF_INDEXES) return;
    auto* s = static_cast<Slots*>(TlsGetValue(key));
    if (!s) return;
    TlsSetValue(key, nullptr);
    for (std::size_t i = 0; i < s->count; ++i)
        if (s->at[i]) _aligned_free(s->at[i]);
    std::free(s);
}

void NTAPI on_thread_end(PVOID, DWORD reason, PVOID) {
    if (reason == DLL_THREAD_DETACH) free_thread();
}

} // namespace

// Windows calls the entries of .CRT$XL? in the order of their names; the ones that run destructors come before Y.
extern "C" {

__attribute__((section(".CRT$XLY"), used)) PIMAGE_TLS_CALLBACK drex_tls_thread_end = on_thread_end;

struct __emutls_object {
    std::uintptr_t size, align;
    union { std::uintptr_t index; void* unused; } loc;
    const void* initial;            // null = zeros
};

void* __emutls_get_address(__emutls_object* v) {
    std::uintptr_t index = __atomic_load_n(&v->loc.index, __ATOMIC_ACQUIRE);
    if (index == 0) {
        AcquireSRWLockExclusive(&lock);
        if (slots_key == TLS_OUT_OF_INDEXES) {
            const DWORD key = TlsAlloc();
            if (key == TLS_OUT_OF_INDEXES) std::abort();
            __atomic_store_n(&slots_key, key, __ATOMIC_RELEASE);
        }
        index = v->loc.index;
        if (index == 0) __atomic_store_n(&v->loc.index, index = ++last_index, __ATOMIC_RELEASE);
        ReleaseSRWLockExclusive(&lock);
    }
    // Reading a TLS value clears the error code of the thread, which callers may still want
    const DWORD error = GetLastError();
    auto* s = static_cast<Slots*>(TlsGetValue(slots_key));
    if (!s || s->count < index) {
        const std::size_t old = s ? s->count : 0, count = index + 32;
        s = static_cast<Slots*>(std::realloc(s, offsetof(Slots, at) + count * sizeof(void*)));
        if (!s) std::abort();
        std::memset(&s->at[old], 0, (count - old) * sizeof(void*));
        s->count = count;
        TlsSetValue(slots_key, s);
    }
    void*& p = s->at[index - 1];
    if (!p) {
        p = _aligned_malloc(v->size, v->align < 16 ? 16 : v->align);
        if (!p) std::abort();
        if (v->initial) std::memcpy(p, v->initial, v->size);
        else            std::memset(p, 0, v->size);
    }
    SetLastError(error);
    return p;
}

void __emutls_register_common(__emutls_object* v, std::uintptr_t size, std::uintptr_t align, void* initial) {
    if (v->size < size) { v->size = size; v->initial = nullptr; }
    if (v->align < align) v->align = align;
    if (initial && size == v->size) v->initial = initial;
}

} // extern "C"

#endif
