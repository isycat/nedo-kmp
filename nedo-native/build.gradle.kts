import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.NativeBuildType
import org.jetbrains.kotlin.konan.target.HostManager

// The simulation as a library with a C interface, one for each platform, which nedo-jvm carries and calls.
// Each is linked, and tested, on the machine that it is for. -PcrossLink links whatever else this machine can.
val crossLink = providers.gradleProperty("crossLink").isPresent

kotlin {
    targets.withType<KotlinNativeTarget>().configureEach {
        binaries.sharedLib(listOf(NativeBuildType.RELEASE)) {
            baseName = "nedo"
            val linksHere = konanTarget == HostManager.host || (crossLink && HostManager().isEnabled(konanTarget))
            linkTaskProvider.configure { enabled = linksHere }
        }
    }
    sourceSets.nativeMain {
        // Both sides of the interface pack and unpack with the same code.
        kotlin.srcDir("../nedo-jvm/src/parcel/kotlin")
        dependencies { implementation(project(":nedo-gpu")) }
    }
}
