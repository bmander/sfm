package app.sfmscan

import android.graphics.Bitmap
import java.nio.ByteBuffer

/** The C++ scanner. See app/src/main/cpp/jni.cpp. */
object Native {
    init {
        System.loadLibrary("sfmscan")
    }

    const val STATE_INITIALIZING = 0
    const val STATE_TRACKING = 1
    const val STATE_LOST = 2
    const val STATE_FINISHED = 3
    const val STATE_COASTING = 4  // metric, map not seen this frame: pose carried on by the IMU

    // Status index 7, sfm::InertialState.
    const val INERTIAL_OFF = 0
    const val INERTIAL_ALIGNING = 1  // IMU arriving, scale not known yet
    const val INERTIAL_METRIC = 2    // the model is in metres

    const val STATUS_SIZE = 8
    const val META_SIZE = 11
    const val CHUNK_RECORD_BYTES = 80

    /**
     * Starts a new scan for frames of this size and these pinhole intrinsics, in pixels.
     * `imu` is null for a visual-only scan, or R_cam_imu (9, row-major), p_cam_imu (3, metres)
     * the initial time offset td (seconds, t_imu = t_camera + td), see sfm::ImuConfig, and the
     * rolling-shutter readout of a frame (seconds, 0 when unknown; sfm::Config::readoutS).
     * `focusDiopters` (1/m) and `focalLengthMm`: the locked focus distance and the lens focal
     * length, 0 when unknown (sfm::Config; informational, the K passed is already the one for
     * the locked focus). `distortion`: null for pinhole frames
     * (distortion correction on), else the frames' distortion about this K in OpenCV order
     * (k1 k2 p1 p2 k3), which the scanner then removes from every frame (sfm::Config::distortion).
     */
    external fun start(
        width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float, imu: DoubleArray?,
        focusDiopters: Double, focalLengthMm: Double, distortion: DoubleArray?,
    )

    /**
     * Feeds one YUV_420_888 frame. `up` is gravity-up in camera coordinates (orients the view
     * until the model is metric, then the scanner's own gravity takes over). `timestamp` is the
     * frame's sensor timestamp in seconds on the IMU clock, before the time offset; negative when
     * it cannot be compared with the IMU's, which keeps that frame visual-only. Returns the
     * tracked features as (x, y, kind) triples in image pixels; kind is 1 once a feature has a
     * 3D point.
     */
    external fun processYuv(
        y: ByteBuffer, yStride: Int, u: ByteBuffer, v: ByteBuffer, uvRowStride: Int,
        uvPixelStride: Int, width: Int, height: Int, upX: Float, upY: Float, upZ: Float,
        timestamp: Double,
    ): FloatArray?

    /**
     * Shrinks a YUV_420_888 frame by the whole factor [s] into NV21 in [out] (a direct buffer of
     * (w/s)(h/s)3/2 bytes), each pixel the mean of an s x s block: the same field of view as a
     * stream at that size. w and h must be multiples of 2s. False if a buffer is too small.
     */
    external fun downscaleYuv(
        y: ByteBuffer, yStride: Int, u: ByteBuffer, v: ByteBuffer, uvRowStride: Int, uvPixelStride: Int,
        width: Int, height: Int, s: Int, out: ByteBuffer,
    ): Boolean

    /** Copies a YUV 4:2:0 frame between planes with their own strides (into an encoder's input). */
    external fun copyYuv(
        sy: ByteBuffer, syStride: Int, su: ByteBuffer, sv: ByteBuffer, scStride: Int, scPix: Int,
        dy: ByteBuffer, dyStride: Int, du: ByteBuffer, dv: ByteBuffer, dcStride: Int, dcPix: Int,
        width: Int, height: Int,
    ): Boolean

    /** Feeds one ARGB_8888 bitmap frame (replay of recorded frames). */
    external fun processBitmap(bitmap: Bitmap, upX: Float, upY: Float, upZ: Float, timestamp: Double): FloatArray?

    /**
     * The control points (long-lived map points looked for in every frame) of the last frame
     * given to [processYuv]; call from the same thread. [CONTROL_HEADER] values: points expected
     * in view, looked for and found over the last second, median offset in pixels (-1 unknown),
     * rejoined, merged, drift corrections. Then [CONTROL_STRIDE] per point: kind (0 followed,
     * 1 looked for and found, 2 not found, 3 in view but not checked), x, y where the map puts it,
     * x, y where it was found, confidence in its 3D position (0 to 1).
     */
    external fun controlMarks(): FloatArray?
    const val CONTROL_HEADER = 7
    const val CONTROL_STRIDE = 6

    /** The opaque triangles in view in that frame: x, y of three corners each. Same thread. */
    external fun meshInView(): FloatArray?

    /** One gyroscope sample: seconds, rad/s in device axes. Any thread, in time order. */
    external fun addGyro(t: Double, x: Float, y: Float, z: Float)

    /** One accelerometer sample: seconds, m/s^2 in device axes. Any thread, in time order. */
    external fun addAccel(t: Double, x: Float, y: Float, z: Float)

    /** No more frames; dense reconstruction of the keyframes already taken carries on. */
    external fun finish()

    /** Discards the scan. */
    external fun reset()

    /**
     * Fills out[0..7]: state (STATE_*, sfm::State 0-4), keyframes, sparse points, dense points,
     * tracks, mapped, dense queue, inertial state (INERTIAL_*).
     */
    external fun status(out: IntArray): Boolean

    /**
     * The scanner's inertial status line (sfm::describe, as logged), " | "-separated segments:
     * "inertial Metric: <waiting>", then once Metric "IMU check x1.007 +- 2.3%, 0 withdrawn", ...
     * Null when no scan is running.
     */
    external fun inertialSummary(): String?

    /**
     * Pins the latest model for drawing and fills meta[0..10]: sparse point count, line vertex
     * count, centre xyz, radius, up xyz, point spacing, metric (1 if the coordinates are metres).
     * The return value changes with every new model (the scan in the high 32 bits); what
     * changed is in [chunkTable].
     * GL thread only; the buffers below stay valid until the next call.
     */
    external fun acquireSnapshot(meta: FloatArray): Long

    /** The sparse points, world coordinates. 16 bytes per vertex: float x, y, z, then R, G, B, A bytes. */
    external fun pointsBuffer(): ByteBuffer?

    /**
     * The pinned model's point sets, [CHUNK_RECORD_BYTES] each, native byte order:
     * int key, int count, long version, float model[16] (column-major). Record 0 is the sparse
     * points (key -1, identity model, the version changes when they do); then one record per
     * keyframe with dense points (key = keyframe index), in keyframe order. A set's vertices
     * change only with its version; the model matrix (world from the set's coordinates) can
     * change at any time, e.g. when the map is rescaled.
     */
    external fun chunkTable(): ByteBuffer?

    /** Vertices of record i of [chunkTable] (16 bytes each, as [pointsBuffer]), or null if empty. */
    external fun chunkBuffer(i: Int): ByteBuffer?

    external fun linesBuffer(): ByteBuffer?

    /** The held snapshot's surface (three vertices a triangle) and its version. GL thread. */
    external fun meshBuffer(): ByteBuffer?
    external fun meshVersion(): Long

    /** The keyframe whose image is at each place of the surface's textures, -1 none. */
    external fun meshPhotos(): IntArray?

    /** Writes that image into the direct buffer [to], scaled to [width] x [height], RGB 565. */
    external fun meshPhoto(place: Int, width: Int, height: Int, to: ByteBuffer): Boolean

    external fun savePly(path: String): Boolean

    /** Progress of [buildBundle]: [fraction] 0 to 1 of [stage], or < 0 while unknown. */
    fun interface BundleProgress {
        fun update(fraction: Float, stage: String)
    }

    /**
     * The finished scan's capture bundle (sfm::writeBundle) written into [out], which must exist,
     * for the recording in [recording] (whose frames.csv must be complete). Waits for the scanner's
     * last solves first. Blocks for seconds: call it off the UI thread. Returns a summary; throws
     * on failure.
     */
    external fun buildBundle(recording: String, out: String, progress: BundleProgress?): String
}
