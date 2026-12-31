val publishedWeights by tasks.registering(EmbedFile::class) {
    description = "Embeds the NeDO authors' published optimizer weights in this module."
    file = rootProject.layout.projectDirectory.file("third-party/nedo/checkpoints/2026-12-05.pt")
    origin = "third-party/nedo/checkpoints/2026-12-05.pt"
    packageName = "com.isycat.nedo.weights"
    objectName = "PublishedWeightsFile"
    output = layout.buildDirectory.dir("generated/weights/kotlin")
}

kotlin {
    sourceSets.named("commonMain") {
        kotlin.srcDir(publishedWeights)
        dependencies { api(project(":nedo-sim")) }
    }
}
