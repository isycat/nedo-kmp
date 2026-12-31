val parityFixture by tasks.registering(JsonToKotlin::class) {
    description = "Turns the network parity fixture into a Kotlin value for the tests."
    file = rootProject.layout.projectDirectory.file("third-party/nedo-web-sim/tests/fixtures/gnn-parity.json")
    origin = "third-party/nedo-web-sim/tests/fixtures/gnn-parity.json"
    packageName = "com.isycat.nedo.sim.generated"
    objectName = "NetworkParityFixture"
    output = layout.buildDirectory.dir("generated/fixtures/kotlin")
}

kotlin {
    sourceSets.named("commonMain") {
        dependencies { api(project(":nedo-exact")) }
    }
    sourceSets.named("commonTest") {
        kotlin.srcDir(parityFixture)
        dependencies { implementation(project(":nedo-weights")) }
    }
}
