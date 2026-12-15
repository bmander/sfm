package app.sfmscan

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.core.content.FileProvider
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * A finished scan's capture bundle (tools/bundle/README.md), as one zip: what the scanner solved
 * (Native.buildBundle), the recording under capture/, and README.md and tools/scanq from the
 * app's assets (the repository's tools/ folder). Everything in the zip sits under one folder
 * named like the zip. Only the newest zip is kept in the app's files: Save copies it to
 * Downloads, Share hands it to another app.
 */
object CaptureBundle {
    private const val TAG = "sfmscan"
    private const val AUTHORITY = "app.sfmscan.files"  // the FileProvider in AndroidManifest.xml

    /** Progress over the whole build: [fraction] 0 to 1, or < 0 while a stage's length is unknown. */
    fun interface Progress {
        fun update(fraction: Float, stage: String)
    }

    class Result(val zip: File, val summary: String)

    /**
     * Waits for [rec] to finish writing (it must be closed), has the scanner write the bundle's
     * own files, and packs them with the recording. Blocks for seconds to minutes: not on the UI
     * thread. Throws on failure.
     */
    fun build(context: Context, rec: DatasetRecorder, progress: Progress): Result {
        progress.update(-1f, "Saving the last frames")
        rec.awaitWritten()
        val name = "sfm-bundle-" + rec.dir.name
        val root = File(context.getExternalFilesDir(null), "bundles")
        root.listFiles()?.forEach { it.deleteRecursively() }  // the last scan's bundle
        val work = File(root, name)
        check(work.mkdirs()) { "cannot create $work" }
        try {
            val summary = Native.buildBundle(rec.dir.path, work.path) { f, stage ->
                progress.update(if (f < 0) -1f else 0.4f * f, stage)
            }
            Log.i(TAG, "bundle: $summary")
            val zip = File(root, "$name.zip")
            pack(context, work, rec.dir, zip, name) { f -> progress.update(0.4f + 0.6f * f, "Packing") }
            return Result(zip, summary)
        } finally {
            work.deleteRecursively()
        }
    }

    private class Entry(val path: String, val size: Long, val open: () -> InputStream)

    private fun pack(context: Context, work: File, recording: File, zip: File, top: String, progress: (Float) -> Unit) {
        val entries = ArrayList<Entry>()
        work.listFiles()?.sortedBy { it.name }?.forEach { f -> entries += Entry("$top/${f.name}", f.length()) { f.inputStream() } }
        recording.walkTopDown().filter { it.isFile }.sortedBy { it.path }.forEach { f ->
            entries += Entry("$top/capture/" + f.relativeTo(recording).path, f.length()) { f.inputStream() }
        }
        val assets = context.assets
        entries += Entry("$top/README.md", 0) { assets.open("bundle/README.md") }
        fun addAssets(dir: String, to: String) {
            for (n in assets.list(dir).orEmpty()) {
                val sub = assets.list("$dir/$n").orEmpty()
                if (sub.isNotEmpty()) addAssets("$dir/$n", "$to/$n") else entries += Entry("$to/$n", 0) { assets.open("$dir/$n") }
            }
        }
        addAssets("scanq", "$top/tools/scanq")
        val total = entries.sumOf { it.size }.coerceAtLeast(1)
        var done = 0L
        var shown = -1
        val buf = ByteArray(1 shl 16)
        ZipOutputStream(BufferedOutputStream(FileOutputStream(zip), 1 shl 16)).use { out ->
            for (e in entries) {
                // The images are JPEGs already: stored as they are, which costs no time.
                out.setLevel(if (e.path.endsWith(".jpg")) Deflater.NO_COMPRESSION else Deflater.BEST_SPEED)
                out.putNextEntry(ZipEntry(e.path))
                e.open().use { input ->
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        val pct = (100 * done / total).toInt()
                        if (pct != shown) {
                            shown = pct
                            progress(done.toFloat() / total)
                        }
                    }
                }
                out.closeEntry()
            }
        }
    }

    /** Copies [zip] into Downloads. Blocks; returns where it went. */
    fun saveToDownloads(context: Context, zip: File): String {
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, zip.name)
            put(MediaStore.Downloads.MIME_TYPE, "application/zip")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = checkNotNull(resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)) { "Downloads refused the file" }
        try {
            checkNotNull(resolver.openOutputStream(uri)) { "cannot write to Downloads" }.use { out ->
                zip.inputStream().use { it.copyTo(out, 1 shl 16) }
            }
            resolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
        return "Downloads/${zip.name}"
    }

    /** The share sheet for [zip]: Drive, mail, nearby devices, ... */
    fun shareIntent(context: Context, zip: File): Intent {
        val uri: Uri = FileProvider.getUriForFile(context, AUTHORITY, zip)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, zip.nameWithoutExtension)
            clipData = ClipData.newRawUri(zip.name, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Send the bundle")
    }
}
