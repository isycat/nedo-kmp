rootProject.name = "nedo-kmp"

pluginManagement {
    repositories {
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenCentral()
    }
}

include(":nedo-exact")
include(":nedo-sim")
include(":nedo-weights")
include(":nedo-gpu")
include(":nedo-native")
include(":nedo-jvm")
