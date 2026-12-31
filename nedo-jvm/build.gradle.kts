import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.konan.target.HostManager
import org.jetbrains.kotlin.konan.target.KonanTarget

plugins {
    alias(libs.plugins.kotlin.jvm)
}

/** Where each platform's native library lies in the jar, and where its build leaves it. */
class Platform(val folder: String, val target: String, val file: String) {
    val link = ":nedo-native:linkReleaseShared" + target.replaceFirstChar(Char::uppercase)
    val built = "bin/$target/releaseShared"
}

val platforms = mapOf(
    KonanTarget.LINUX_X64 to Platform("linux-x64", "linuxX64", "libnedo.so"),
    KonanTarget.MINGW_X64 to Platform("windows-x64", "mingwX64", "nedo.dll"),
    KonanTarget.MACOS_ARM64 to Platform("macos-arm64", "macosArm64", "libnedo.dylib"),
)

/**
 * The native libraries that go into the jar: the one for this machine, or with `-PnativeLibraries=folder` those of every
 * platform from that folder, where CI puts the ones it has tested.
 */
val nativeLibraries by tasks.registering(Sync::class) {
    description = "Collects the native libraries for the jar."
    into(layout.buildDirectory.dir("native"))
    val prebuilt = providers.gradleProperty("nativeLibraries").orNull
    if (prebuilt != null) {
        val folder = rootProject.layout.projectDirectory.dir(prebuilt)
        val expected = platforms.values.map { folder.file("${it.folder}/${it.file}").asFile }
        doFirst { expected.forEach { check(it.isFile) { "$it is missing, and a release has every platform's library" } } }
        from(folder) { into("com/isycat/nedo/native") }
    } else {
        platforms[HostManager.host]?.let { here ->
            dependsOn(here.link)
            from(project(":nedo-native").layout.buildDirectory.dir(here.built)) {
                include(here.file)
                into("com/isycat/nedo/native/${here.folder}")
            }
        }
    }
}

/** Tests that nedo-gpu runs on every other platform, which are to pass here word for word: the interface is the same. */
val sharedTests by tasks.registering(Sync::class) {
    description = "Takes over tests from nedo-gpu."
    from(project(":nedo-gpu").layout.projectDirectory.dir("src/commonTest/kotlin")) { include("**/ReadmeTest.kt", "**/GpuViewTest.kt") }
    into(layout.buildDirectory.dir("generated/sharedTests"))
}

kotlin {
    explicitApi()
    jvmToolchain(25)
    compilerOptions {
        // The first Java whose foreign function interface is final.
        jvmTarget = JvmTarget.JVM_22
        freeCompilerArgs.add("-Xjdk-release=22")
    }
    sourceSets.main { kotlin.srcDir("src/parcel/kotlin") }
    sourceSets.test { kotlin.srcDir(sharedTests) }
}

java {
    sourceCompatibility = JavaVersion.VERSION_22
    targetCompatibility = JavaVersion.VERSION_22
    withSourcesJar()
}

sourceSets.main { resources.srcDir(nativeLibraries) }

// The libraries are no sources.
tasks.named<Jar>("sourcesJar") { exclude("com/isycat/nedo/native/**") }

dependencies {
    api(project(":nedo-sim"))
    testImplementation(project(":nedo-weights"))
    testImplementation(kotlin("test"))
}

tasks.test {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    // LoadingTest looks at what is left there.
    systemProperty("java.io.tmpdir", temporaryDir.path)
    testLogging.showStandardStreams = true
    // Asked for by CallTimings.
    inputs.property("timings", providers.environmentVariable("NEDO_TIMINGS").orElse(""))
}

publishing.publications.register<MavenPublication>("jvm") { from(components["java"]) }
