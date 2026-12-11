plugins {
    alias(libs.plugins.android.library)
    `maven-publish`
}

android {
    namespace = "ch.srf.cloudrecognizer"
    compileSdk = 36
    resourcePrefix = "cloudrecognizer_"

    defaultConfig {
        minSdk = 26
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    implementation(libs.litert)
    testImplementation(libs.junit)
    testImplementation(libs.json)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.junit)
    androidTestImplementation(libs.junit)
}

publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = System.getenv("GROUP") ?: "ch.srf"
            artifactId = "cloudrecognizer"
            version = System.getenv("VERSION") ?: "0.1.0"
            afterEvaluate { from(components["release"]) }
        }
    }
}
