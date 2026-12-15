plugins {
    alias(libs.plugins.android.application)
}

// ABIs to package. Phones are arm64-v8a; pass -Psfmscan.abis=arm64-v8a,x86_64 for an emulator.
val abis = (findProperty("sfmscan.abis") as String? ?: "arm64-v8a").split(",").map { it.trim() }

android {
    namespace = "app.sfmscan"
    compileSdk {
        version = release(37) { minorApiLevel = 0 }
    }
    buildToolsVersion = "37.0.0"
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "app.sfmscan"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += abis }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_shared")
                cppFlags += listOf("-std=c++17")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "4.1.2"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Signed with the debug key so `installRelease` works on a development phone.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        prefab = true
    }

    packaging {
        jniLibs { useLegacyPackaging = false }
    }
}

// The repository's tools/ folder (tools/bundle/README.md, tools/scanq) as assets: every capture
// bundle the app makes carries them (CaptureBundle.kt).
androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addStaticSourceDirectory(rootProject.file("tools").path)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity)
    implementation(libs.camerax.core)
    implementation(libs.camerax.camera2)
    implementation(libs.camerax.lifecycle)
    implementation(libs.camerax.view)
    implementation(libs.opencv)
}
