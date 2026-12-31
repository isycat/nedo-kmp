package com.isycat.nedo.gpu

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.listDirectoryEntries
import kotlin.test.Test
import kotlin.test.assertEquals

/** What a machine without a GPU can check too: that the library in the jar loads, answers, and leaves nothing lying around. */
class LoadingTest {
    @Test
    fun theLibraryLoadsAndSaysWhetherThereIsAGpu() {
        var told = 0
        openGpu(onError = { error(it) }) { gpu ->
            told++
            println(gpu?.name ?: "no GPU here, and no stand-in")
            gpu?.close()
        }
        assertEquals(1, told)
        // Windows keeps one file, which it uses again.
        val left = Path.of(System.getProperty("java.io.tmpdir")).listDirectoryEntries("nedo*")
        val kept = left.filter { Files.isRegularFile(it) && it.fileName.toString().endsWith(".dll") }
        assertEquals(kept, left)
    }
}
