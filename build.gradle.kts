import io.gitlab.arturbosch.detekt.Detekt
import io.gitlab.arturbosch.detekt.extensions.DetektExtension
import io.gitlab.arturbosch.detekt.getSupportedKotlinVersion
import org.gradle.api.tasks.testing.logging.TestExceptionFormat
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.TestExecutable
import org.jetbrains.kotlin.konan.target.HostManager
import org.jlleitschuh.gradle.ktlint.KtlintExtension

plugins {
    base
    alias(libs.plugins.kotlin.multiplatform) apply false
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.ktlint) apply false
    alias(libs.plugins.detekt) apply false
}

group = "com.isycat"
version = providers.gradleProperty("publishVersion").getOrElse("0.1.0-SNAPSHOT")

val detektSources = listOf(
    "commonMain", "commonTest", "nativeMain", "nativeTest", "vulkanMain", "linuxMain", "mingwMain", "macosMain", "wasmJsMain", "wasmJsTest",
    "main", "test", "parcel",
).map { "src/$it/kotlin" }

/** The modules that programs on the JVM use as they are, compiled for it. */
val sharedWithJvm = setOf("nedo-exact", "nedo-sim", "nedo-weights")

val lint by tasks.registering {
    group = "verification"
    description = "Runs ktlint and detekt across every module."
}

subprojects {
    group = rootProject.group
    version = rootProject.version

    // nedo-jvm is for the JVM alone, and nedo-native is the library inside it, which is not published by itself.
    val multiplatform = name != "nedo-jvm"
    val native = name == "nedo-native"
    if (multiplatform) apply(plugin = "org.jetbrains.kotlin.multiplatform")
    apply(plugin = "org.jlleitschuh.gradle.ktlint")
    apply(plugin = "io.gitlab.arturbosch.detekt")
    if (!native) apply(plugin = "maven-publish")

    if (multiplatform) configure<KotlinMultiplatformExtension> {
        explicitApi()
        compilerOptions { freeCompilerArgs.add("-Xexpect-actual-classes") }
        linuxX64()
        mingwX64()
        macosArm64()
        @OptIn(ExperimentalWasmDsl::class)
        if (!native) wasmJs { nodejs() }
        if (project.name in sharedWithJvm) {
            jvm {
                compilerOptions {
                    jvmTarget = JvmTarget.JVM_17
                    freeCompilerArgs.add("-Xjdk-release=17")
                }
            }
        }

        targets.withType<KotlinNativeTarget>().configureEach {
            binaries.withType<TestExecutable>().configureEach {
                val runsHere = konanTarget == HostManager.host
                linkTaskProvider.configure { enabled = runsHere }
                // The tests run whole simulations, which an unoptimised binary takes many times longer over.
                freeCompilerArgs += "-opt"
            }
        }

        sourceSets.named("commonTest") {
            dependencies { implementation(kotlin("test")) }
        }
    }

    configure<KtlintExtension> {
        version.set(rootProject.libs.versions.ktlint.asProvider())
        coloredOutput.set(false)
        filter { exclude { "generated" in it.file.path } }
    }

    configure<DetektExtension> {
        buildUponDefaultConfig = true
        parallel = true
        config.setFrom(rootProject.file("config/detekt/detekt.yml"))
        source.setFrom(detektSources)
    }

    configurations.matching { it.name == "detekt" }.configureEach {
        resolutionStrategy.eachDependency {
            if (requested.group == "org.jetbrains.kotlin") useVersion(getSupportedKotlinVersion())
        }
    }

    tasks.withType<Detekt>().configureEach { jvmTarget = "21" }

    // Says why a test failed where only the log can be read.
    tasks.withType<AbstractTestTask>().configureEach { testLogging.exceptionFormat = TestExceptionFormat.FULL }

    if (!native) configure<PublishingExtension> {
        repositories {
            maven {
                name = "Isycat"
                url = uri("https://repo.isycat.com")
                credentials(HttpHeaderCredentials::class) {
                    name = "Authorization"
                    value = "Bearer " + System.getenv("ISYCAT_REPO_MASTER_TOKEN").orEmpty()
                }
                authentication { create<HttpHeaderAuthentication>("header") }
            }
        }
        publications.withType<MavenPublication>().configureEach {
            pom {
                name = project.name
                description = "Cloth simulation in Kotlin Multiplatform, a port of the Neural Deformable Optimizer (NeDO)"
                url = "https://github.com/isycat/nedo-kmp"
                licenses {
                    license {
                        name = "AGPL-3.0-only"
                        url = "https://www.gnu.org/licenses/agpl-3.0.html"
                    }
                }
                scm { url = "https://github.com/isycat/nedo-kmp" }
            }
        }
    }

    lint {
        dependsOn(tasks.named("ktlintCheck"), tasks.named("detekt"))
    }
}
