# android: the dreX_AI app

Jetpack Compose + Kotlin app that runs the engine on the phone through JNI (`app/src/main/cpp/drex_jni.cpp`).
The native library is built from the same engine sources as the desktop build
([`cmake/DrexSources.cmake`](../cmake/DrexSources.cmake)).

```bash
scripts/build/build_android.sh apk     # or scripts\build\build_android.bat apk  ->  dreX_AI.apk
```

Layout, JNI API, the in-app profiler, QNN HTP setup and the first-run workflow:
[docs/android.md](../docs/android.md).
