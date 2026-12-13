plugins {
    alias(libs.plugins.android.application) apply false
    // Declared, not applied: pins the Kotlin version that AGP's built-in Kotlin support uses.
    alias(libs.plugins.kotlin.android) apply false
}
