package app.sfmscan

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Process
import android.util.Log
import androidx.camera.core.ImageProxy
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.min

/**
 * Development aid: writes one scan as a dataset for offline work (the host harness reads it).
 *
 *   calib.txt       "key value..." lines: width, height, fx, fy, cx, cy, R_cam_imu (9, row-major),
 *                   p_cam_imu (3, metres), sensor_orientation, time_offset (s),
 *                   timestamp_source (realtime: frame and IMU times share a clock; else unknown), device,
 *                   and the frames' geometry:
 *                     frame_geometry  corrected (distortion correction applied: the frames are
 *                                     pinhole images with fx fy cx cy), raw (no correction: the
 *                                     frames keep the lens distortion) or unknown (mode not reported)
 *                     distortion_correction_mode  OFF / FAST / HIGH_QUALITY / unsupported / unreported,
 *                                     at scan start, and distortion_correction_mode_source (whose
 *                                     capture result said so)
 *                     distortion_opencv k1 k2 p1 p2 k3  only when frame_geometry is raw and fx fy cx
 *                                     cy are a calibration (per-frame or static: the distortion
 *                                     reported with that same K): the frames are distorted by
 *                                     this model about fx fy cx cy, in OpenCV's order and convention
 *                                     (normalised coordinates, so unchanged by the stream's scaling;
 *                                     cv::undistortPoints(pts, K, d) gives pinhole points). The live
 *                                     scan gives the same values to the scanner (sfm::Config::
 *                                     distortion), which undistorts every frame. Absent: no
 *                                     distortion model applies, the host must not undistort.
 *                     intrinsics_source  where fx fy cx cy came from: per_frame_calibration (the
 *                                     capture results' LENS_INTRINSIC_CALIBRATION under the focus
 *                                     lock: it follows the focus), factory_calibration (the static
 *                                     characteristic) or nominal (lens focal length and pixel pitch)
 *                     intrinsics_nominal, intrinsics_factory  fx fy cx cy of the nominal values and of
 *                                     the static calibration, mapped to the stream, for comparison
 *                     intrinsics_per_frame_raw  with per_frame_calibration: the calibration used,
 *                                     unmapped (fx fy cx cy s, pre-correction active-array pixels),
 *                                     and intrinsics_per_frame_from how it was chosen (median of
 *                                     the first results under the focus lock, or a fallback)
 *                   and the focus (informational: with per_frame_calibration the K is already the
 *                   one the camera reports for this focus; the static one holds for another):
 *                     focus_distance_diopters  the distance the scan's focus is held at (the manual
 *                                     lock's, else the scan's first capture result's); absent if
 *                                     not reported
 *                     focus_distance_calibration  uncalibrated (diopters are arbitrary units, only
 *                                     ordered), approximate, calibrated, or unknown
 *                                     (LENS_INFO_FOCUS_DISTANCE_CALIBRATION)
 *                     focal_length_mm  the lens focal length (LENS_FOCAL_LENGTH)
 *   frames.csv      "#index,timestamp_ns,file", one line per frame
 *   frames/NNNNNN.jpg  colour, sensor orientation, the pixels the tracker saw
 *   video.mp4, video.csv  when the camera streamed a whole multiple of the tracker's size: the
 *                   frames at that full size as H.264, and each video frame's timestamp_ns
 *                   (see VideoEncoder); the tracker saw them shrunk (Native.downscaleYuv)
 *   gyro.csv, accel.csv, gravity.csv   "#timestamp_ns,x,y,z", Android device axes, SI units
 *   frame_meta.csv  one row per frame of frames.csv, same timestamp_ns, from that frame's capture
 *                   result (unpinned: the logical camera's; pinned: the sensor and lens values only
 *                   from the pinned physical camera's own result, the request modes from it or else
 *                   from the logical camera's). Columns, empty when the camera does not report the
 *                   value:
 *                     timestamp_ns, exposure_ns, iso, frame_duration_ns, rolling_shutter_skew_ns,
 *                     focal_length_mm, aperture, focus_distance_diopters,
 *                     lens_state (0 stationary, 1 moving), af_mode, af_state (Camera2 constants),
 *                     ois_mode (0 off, 1 on), ois_data_mode (0 off, 1 on), ois_samples (count in
 *                     this result, rows in ois.csv), video_stabilization_mode (0 off, 1 on,
 *                     2 preview stabilization), distortion_correction_mode (0 off, 1 fast, 2 high
 *                     quality), zoom_ratio, crop_left, crop_top, crop_right, crop_bottom (the crop
 *                     region applied, in active-array pixels, or pre-correction active-array pixels
 *                     when distortion correction is off), fps_min, fps_max (AE target range),
 *                     active_physical_id (the logical camera's active lens), metadata_camera_id
 *                     (whose result the row came from), autoframing (0 off),
 *                     then, appended later so that readers indexing the columns above still work,
 *                     the capture's own lens calibration when its result carries one:
 *                     lens_intrinsic_fx, _fy, _cx, _cy, _s (LENS_INTRINSIC_CALIBRATION,
 *                     pre-correction active-array pixels), lens_distortion_k1, _k2, _k3, _p1, _p2
 *                     (LENS_DISTORTION), lens_pose_tx, _ty, _tz (LENS_POSE_TRANSLATION, m); from the
 *                     pinned camera's own result only when pinned,
 *                     then, appended after those, exposure control (see Exposure.kt):
 *                     exposure_cap_ns (the exposure time the request held: AE off or AE
 *                     exposure-time priority; empty when the camera's AE chose it), ae_mode,
 *                     ae_priority_mode (0 off, 1 sensitivity, 2 exposure time; Android 16+),
 *                     scene_flicker (0 none, 1 50 Hz, 2 60 Hz). exposure_ns and iso stay what
 *                     the frame actually used, and timestamp_ns the start of the first row's
 *                     exposure, in every mode;
 *                     then noise_reduction_mode (0 OFF, 1 FAST, 2 HIGH_QUALITY, 3 MINIMAL, 4
 *                     ZERO_SHUTTER_LAG) and edge_mode (0 OFF, 1 FAST, 2 HIGH_QUALITY, 3
 *                     ZERO_SHUTTER_LAG) as the result reports them, asked for or not
 *                   The skew is over the whole active-array height, which the 4:3 stream covers.
 *                   A frame whose capture result never arrived has only its timestamp.
 *   ois.csv         "#frame_timestamp_ns,timestamp_ns,x_shift_px,y_shift_px": every OIS position
 *                   sample of every capture result from the start of the recording (not only of
 *                   recorded frames), when the camera reports them. Shifts of the optical centre
 *                   in pre-correction active-array pixels, +x right, +y down; times on the frame
 *                   clock. Absent when the camera has no OIS data.
 *   camera_info.txt "key value..." lines: the static camera facts (camera ids, which physical
 *                   camera was streamed, the requested capture settings, focus lock, available OIS /
 *                   stabilization / distortion / AF / noise reduction / edge modes and frame-rate
 *                   ranges, pixel, active and
 *                   pre-correction arrays, reported intrinsic calibration [fx fy cx cy s] and
 *                   distortion [k1 k2 k3 p1 p2] (pre-correction active-array pixels), lens pose
 *                   reference / translation / rotation (quaternion x y z w), timestamp source,
 *                   sensitivity_range, max_analog_sensitivity, exposure_time_range_ns,
 *                   max_frame_duration_ns, available AE / antibanding / scene / AE priority
 *                   modes), and the exposure setting: exposure_policy (auto | cap | manual),
 *                   exposure_route (none | priority | manual), exposure_cap_ns (first cap; 0 with
 *                   the camera's AE), exposure_cap_steps_ns, exposure_gain_step (largest gain change per send
 *                   of the manual route, or none), exposure_flicker_hz (50 | 60 and
 *                   whether forced, from the camera, or the default), scene_flicker_at_start.
 *                   Keys without a prefix describe the camera the frames came from; "logical_"
 *                   keys the logical camera when that is a different one.
 *
 * Frames from a different lens than the one calib.txt was computed for (a logical multi-camera
 * that switched lenses mid-scan) are left out of the recording, as they are left out of tracking.
 *
 * Nothing here may hold up the camera thread: a frame costs it one copy of the YUV planes into a
 * pooled buffer, and the JPEG encoding and all file writes happen on this recorder's own
 * low-priority thread. The pool bounds the memory; when it is empty (the writer has fallen
 * behind) the frame is left out of the recording, never out of tracking, and counted.
 */
class DatasetRecorder(val dir: File) {

    private class Frame(val tNs: Long, val w: Int, val h: Int, val nv21: ByteArray)

    private val free = ArrayBlockingQueue<ByteArray>(POOL)
    private val queue = ArrayBlockingQueue<Frame>(POOL)
    private var allocated = 0  // camera thread only

    // Guarded by `lock`: the camera thread and the sensor thread append, the writer drains.
    private val lock = Any()
    private var closed = false
    private var calib: String? = null
    private var gyroText = StringBuilder()
    private var accelText = StringBuilder()
    private var gravityText = StringBuilder()
    private var oisText = StringBuilder()
    private var cameraInfo: String? = null
    // Capture metadata waiting for its frame (by sensor timestamp), and the newest seen.
    private val metas = object : LinkedHashMap<Long, FrameMeta>() {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, FrameMeta>?) = size > META_KEEP
    }
    private var newestMetaNs = Long.MIN_VALUE
    private var dropped = 0

    private val worker = thread(name = "dataset") { run() }
    @Volatile private var video: VideoEncoder? = null

    /** Starts video.mp4 at the camera's full size. Camera thread, before the first frame. */
    fun startVideo(width: Int, height: Int, bitRate: Int) {
        if (video != null) return
        video = try {
            VideoEncoder(File(dir, "video.mp4"), File(dir, "video.csv"), width, height, bitRate)
        } catch (e: Exception) {
            Log.e(TAG, "video: cannot start an encoder for ${width}x$height; recording without video", e)
            null
        }
    }

    /** One full-size frame into the video. Camera thread; never blocks. */
    fun addVideoFrame(image: ImageProxy, tNs: Long) {
        video?.encode(image, tNs)
    }

    /** calib.txt contents, written once. */
    fun setCalibration(text: String) {
        synchronized(lock) { calib = text }
    }

    /** camera_info.txt contents, written once. */
    fun setCameraInfo(text: String) {
        synchronized(lock) { cameraInfo = text }
    }

    /** One capture result's metadata. Camera callback thread, every capture; cheap. */
    fun addMeta(m: FrameMeta) = synchronized(lock) {
        if (closed) return@synchronized
        metas[m.tNs] = m
        if (m.tNs > newestMetaNs) newestMetaNs = m.tNs
        m.ois?.forEach { o ->
            oisText.append(m.tNs).append(',').append(o.timestamp).append(',')
                .append(o.xshift).append(',').append(o.yshift).append('\n')
        }
    }

    fun gyro(tNs: Long, x: Float, y: Float, z: Float) = synchronized(lock) { line(gyroText, tNs, x, y, z) }
    fun accel(tNs: Long, x: Float, y: Float, z: Float) = synchronized(lock) { line(accelText, tNs, x, y, z) }
    fun gravity(tNs: Long, x: Float, y: Float, z: Float) = synchronized(lock) { line(gravityText, tNs, x, y, z) }

    private fun line(sb: StringBuilder, tNs: Long, x: Float, y: Float, z: Float) {
        if (!closed) sb.append(tNs).append(',').append(x).append(',').append(y).append(',').append(z).append('\n')
    }

    /** Queues a copy of a YUV_420_888 frame. Camera thread; never blocks. */
    fun addFrame(image: ImageProxy, tNs: Long) = queueFrame(image.width, image.height, tNs) { toNv21(image, it) }

    /**
     * Queues a copy of a frame already in NV21 ([w] x [h], [nv21] from position 0): the shrunk
     * frame the tracker saw. Camera thread; never blocks.
     */
    fun addFrame(nv21: ByteBuffer, w: Int, h: Int, tNs: Long) =
        queueFrame(w, h, tNs) { nv21.duplicate().apply { position(0) }.get(it, 0, it.size) }

    private inline fun queueFrame(w: Int, h: Int, tNs: Long, fill: (ByteArray) -> Unit) {
        val size = w * h * 3 / 2
        var buf = free.poll()
        if (buf != null && buf.size != size) buf = ByteArray(size)
        if (buf == null && allocated < POOL) {
            allocated++
            buf = ByteArray(size)
        }
        synchronized(lock) {
            if (closed) return
            if (buf == null) {
                dropped++
                return
            }
        }
        fill(buf)
        synchronized(lock) {
            if (closed || !queue.offer(Frame(tNs, w, h, buf))) dropped++
        }
    }

    /** No more data. The writers finish what is queued in the background, then log a summary. */
    fun close() {
        synchronized(lock) { closed = true }
        video?.close()
    }

    /** Frames queued and not yet written. */
    fun pending(): Int = queue.size

    /** Blocks until the writers have written everything queued and closed their files (after [close]). */
    fun awaitWritten() {
        worker.join()
        video?.awaitWritten()
    }

    // ---------------------------------------------------------------- writer thread

    private fun run() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        var written = 0
        var calibDone = false
        var gyroOut: BufferedWriter? = null
        var accelOut: BufferedWriter? = null
        var gravityOut: BufferedWriter? = null
        var framesOut: BufferedWriter? = null
        var metaOut: BufferedWriter? = null
        var oisOut: BufferedWriter? = null
        var cameraInfoDone = false
        var metaMissing = 0
        val awaiting = ArrayDeque<Long>()  // written frames whose frame_meta row is not out yet
        val metaRows = StringBuilder()
        try {
            val framesDir = File(dir, "frames")
            check(framesDir.mkdirs() || framesDir.isDirectory) { "cannot create $framesDir" }
            fun open(name: String, header: String) =
                File(dir, name).bufferedWriter(bufferSize = 1 shl 16).also { it.write(header + "\n") }
            framesOut = open("frames.csv", "#index,timestamp_ns,file")
            gyroOut = open("gyro.csv", "#timestamp_ns,x,y,z")
            accelOut = open("accel.csv", "#timestamp_ns,x,y,z")
            gravityOut = open("gravity.csv", "#timestamp_ns,x,y,z")
            metaOut = open("frame_meta.csv", FrameMeta.CSV_HEADER)
            while (true) {
                val f = queue.poll(100, TimeUnit.MILLISECONDS)
                if (f != null) {
                    val name = String.format(java.util.Locale.US, "frames/%06d.jpg", written)
                    FileOutputStream(File(dir, name)).use { out ->
                        YuvImage(f.nv21, ImageFormat.NV21, f.w, f.h, null)
                            .compressToJpeg(Rect(0, 0, f.w, f.h), JPEG_QUALITY, out)
                    }
                    free.offer(f.nv21)
                    framesOut.write("$written,${f.tNs},$name\n")
                    awaiting.addLast(f.tNs)
                    written++
                }
                // Swap the text buffers out under the lock, write them outside it.
                val c: String?
                val g: StringBuilder
                val a: StringBuilder
                val gr: StringBuilder
                val o: StringBuilder
                val info: String?
                val done: Boolean
                synchronized(lock) {
                    c = if (calibDone) null else calib
                    info = if (cameraInfoDone) null else cameraInfo
                    g = gyroText.also { gyroText = StringBuilder(it.capacity()) }
                    a = accelText.also { accelText = StringBuilder(it.capacity()) }
                    gr = gravityText.also { gravityText = StringBuilder(it.capacity()) }
                    o = oisText.also { oisText = StringBuilder(it.capacity()) }
                    done = closed && queue.isEmpty()
                    // frame_meta rows in frame order. Results arrive in capture order, so once a
                    // newer one has arrived, a frame with none yet will never get one.
                    while (awaiting.isNotEmpty()) {
                        val t = awaiting.first()
                        val m = metas.remove(t)
                        if (m != null) {
                            m.csvRow(metaRows)
                        } else if (newestMetaNs > t || done) {
                            FrameMeta.missingRow(t, metaRows)
                            metaMissing++
                        } else {
                            break
                        }
                        awaiting.removeFirst()
                    }
                }
                if (c != null) {
                    File(dir, "calib.txt").writeText(c)
                    calibDone = true
                }
                if (info != null) {
                    File(dir, "camera_info.txt").writeText(info)
                    cameraInfoDone = true
                }
                gyroOut.append(g)
                accelOut.append(a)
                gravityOut.append(gr)
                if (o.isNotEmpty()) {
                    val out = oisOut ?: open("ois.csv", "#frame_timestamp_ns,timestamp_ns,x_shift_px,y_shift_px")
                    oisOut = out
                    out.append(o)
                }
                metaOut.append(metaRows)
                metaRows.setLength(0)
                if (done) break
            }
        } catch (e: Exception) {
            Log.e(TAG, "dataset: writing $dir failed", e)
            synchronized(lock) { closed = true }
        } finally {
            for (w in listOf(framesOut, gyroOut, accelOut, gravityOut, metaOut, oisOut)) {
                try {
                    w?.close()
                } catch (e: Exception) {
                    Log.e(TAG, "dataset: closing a file in $dir failed", e)
                }
            }
        }
        val lost = synchronized(lock) { dropped }
        Log.i(TAG, "dataset: $written frames written to $dir, $lost dropped from the recording" +
            (if (calibDone) "" else "; no calib.txt (no frame was processed)") +
            "; frame_meta.csv: ${written - metaMissing} rows with capture metadata, $metaMissing without" +
            (if (oisOut != null) "; ois.csv written" else "; no OIS samples"))
    }

    private companion object {
        const val TAG = "sfmscan"
        const val POOL = 8  // frames in flight: 8 x 460 kB at 640x480
        const val JPEG_QUALITY = 95
        const val META_KEEP = 256  // capture results kept for frames still in the writer's queue (~8 s)

        /** YUV_420_888 planes (any strides) into an NV21 array: full Y, then interleaved V, U. */
        fun toNv21(image: ImageProxy, out: ByteArray) {
            val w = image.width
            val h = image.height
            val p = image.planes
            val y = p[0].buffer.duplicate()
            val yStride = p[0].rowStride
            if (yStride == w) {
                y.position(0)
                y.get(out, 0, w * h)
            } else {
                for (r in 0 until h) {
                    y.position(r * yStride)
                    y.get(out, r * w, w)
                }
            }
            val u = p[1].buffer.duplicate()
            val v = p[2].buffer.duplicate()
            val rowStride = p[1].rowStride
            val pixelStride = p[1].pixelStride
            val cw = w / 2
            val ch = h / 2
            val uRow = ByteArray(rowStride)
            val vRow = ByteArray(rowStride)
            var o = w * h
            for (r in 0 until ch) {
                // The last row of a plane may stop short of the full stride.
                val n = min(rowStride, u.capacity() - r * rowStride)
                rowInto(u, r * rowStride, uRow, n)
                rowInto(v, r * rowStride, vRow, min(n, v.capacity() - r * rowStride))
                for (c in 0 until cw) {
                    out[o++] = vRow[c * pixelStride]
                    out[o++] = uRow[c * pixelStride]
                }
            }
        }

        private fun rowInto(b: ByteBuffer, at: Int, dst: ByteArray, n: Int) {
            b.position(at)
            b.get(dst, 0, n)
        }
    }
}
