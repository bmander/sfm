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

    /**
     * Starts a new scan for frames of this size and these pinhole intrinsics, in pixels.
     * `imu` is null for a visual-only scan, or R_cam_imu (9, row-major), p_cam_imu (3, metres)
     * and the initial time offset td (seconds, t_imu = t_camera + td): see sfm::ImuConfig.
     * `focusDiopters` (1/m) and `focalLengthMm`: the locked focus distance and the lens focal
     * length, 0 when unknown (sfm::Config, for a focus correction of the intrinsics that core
     * applies only when its focusCorrection flag is on).
     */
    external fun start(
        width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float, imu: DoubleArray?,
        focusDiopters: Double, focalLengthMm: Double,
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

    /** Feeds one ARGB_8888 bitmap frame (replay of recorded frames). */
    external fun processBitmap(bitmap: Bitmap, upX: Float, upY: Float, upZ: Float, timestamp: Double): FloatArray?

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

    const val INERTIAL_VALUES_SIZE = 6

    /**
     * Fills out[0..5] from sfm::InertialStatus: inertial state (INERTIAL_*), attempted (1 if the
     * last alignment / refinement ran), scale (Aligning: metres per map unit found; Metric: the
     * correction the last refinement found, 1 = agrees), scaleSigma (relative, < 0 unknown),
     * withdrawals (Metric claims withdrawn so far), withdrawnScale (the correction asked for the
     * last time).
     */
    external fun inertialValues(out: DoubleArray): Boolean

    /**
     * Pins the latest model for drawing and fills meta[0..10]: point count, line vertex count,
     * centre xyz, radius, up xyz, point spacing, metric (1 if the coordinates are metres).
     * The return value changes when the points change.
     * GL thread only; the two buffers below stay valid until the next call.
     */
    external fun acquireSnapshot(meta: FloatArray): Long

    /** 16 bytes per vertex: float x, y, z, then R, G, B, A bytes. */
    external fun pointsBuffer(): ByteBuffer?

    external fun linesBuffer(): ByteBuffer?

    external fun savePly(path: String): Boolean
}
