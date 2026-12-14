plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.drex.ai"
    compileSdk = 35
    ndkVersion = "27.2.12479018"
    val envNdk = System.getenv("ANDROID_NDK_HOME") ?: (project.findProperty("ndkPath") as? String)
    if (!envNdk.isNullOrBlank() && file(envNdk).exists()) {
        ndkPath = envNdk
    }

    defaultConfig {
        applicationId = "com.drex.ai"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                val cmakeArgs = mutableListOf("-DANDROID_STL=c++_shared")
                val envQnn = System.getenv("QNN_SDK_ROOT")
                    ?: (project.findProperty("qnnSdkRoot") as? String)
                if (!envQnn.isNullOrBlank() && file(envQnn).exists()) {
                    cmakeArgs += "-DDREX_QNN_SDK_ROOT=${envQnn.replace("\\", "/")}"
                }
                arguments += cmakeArgs
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    packaging {
        jniLibs {
            // Required for Qualcomm Hexagon DSP FastRPC to load libQnnHtpV79Skel.so from nativeLibraryDir
            useLegacyPackaging = true
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.qualcomm.qti:qnn-runtime:2.53.0")
}
