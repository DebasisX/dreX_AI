# Add a C ABI function

1. **Declare** it in `drex/execution/c_api.h` with `DREX_API`. Only add; never change an existing signature.
   If it takes a struct that may grow, give the struct a leading `size_t struct_size`.
2. **Implement** it in `drex/execution/runtime.cpp` inside the `extern "C"` block. Wrap the body in
   `drex_c_guard(h, <error value>, [&] { ... })` so no exception crosses the boundary, store failures in
   `h->last_error`, and return a negative value on error.
3. **Bind** it in the Python SDK (`python/drex/__init__.py`): set `argtypes`/`restype` in `_DrexCLib`. If
   older libraries lack it, guard with `hasattr(lib, "<name>")` as for `drex_version` and `drex_tune`. Add
   the method or function and document it in [reference/python-sdk.md](../reference/python-sdk.md).
4. **Test** it in `python/tests/test_shared_lib.py` (registered in ctest as `python_shared_lib`) and, for
   behaviour the C++ suites can check directly, in `tests/execution/test_runtime.cpp`.
5. **Document** it in [reference/c-api.md](../reference/c-api.md). If the Android app needs it, add an
   `external fun` in `DrexNativeEngine.kt` and the matching `Java_com_drex_ai_engine_DrexNativeEngine_<name>`
   in `android/app/src/main/cpp/drex_jni.cpp` ([android.md](../android.md)).
