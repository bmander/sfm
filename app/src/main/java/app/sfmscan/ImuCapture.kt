package app.sfmscan

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.util.Log
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

/**
 * Gyroscope and accelerometer at the fastest rate the platform allows, plus the gravity sensor
 * for the scanner's `up` hint, all delivered on one dedicated thread.
 *
 * Sensor choice: the scanner estimates the IMU biases itself, as slowly drifting random walks.
 * The calibrated TYPE_GYROSCOPE (and, on many phones, TYPE_ACCELEROMETER) has a bias estimate
 * subtracted by the platform that can jump whenever the platform's own calibration updates, and
 * a step in the input bias looks to the estimator like a sudden real rotation or acceleration.
 * The uncalibrated types keep factory and temperature compensation but leave the drift in, so
 * the bias the scanner sees changes only as slowly as the hardware's. They are used when the
 * phone has them, with the calibrated types as a fallback.
 *
 * Rate: SENSOR_DELAY_FASTEST with no batching. Apps targeting Android 12+ are held to 200 Hz
 * unless they declare HIGH_SAMPLING_RATE_SENSORS (a normal, install-time permission, declared in
 * the manifest); phone IMUs typically run at 400 Hz or more, and VIO benefits from the extra
 * samples. If the user has switched off microphone access in quick settings, Android caps motion
 * sensors at 200 Hz regardless; the measured rate is logged per scan.
 *
 * Samples are kept in a short ring buffer while the camera is live, so a scan starts with the
 * second of IMU data before its first frame (the scanner wants motion data from before the frame
 * it starts on). Forwarding to the scanner and to a dataset recording happens under one lock,
 * which keeps each sensor's samples in time order across the hand-over from buffer to live.
 */
class ImuCapture(context: Context) {

    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyro: Sensor? =
        sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED) ?: sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accel: Sensor? =
        sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED) ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gravitySensor: Sensor? = sm.getDefaultSensor(Sensor.TYPE_GRAVITY)

    /** Both motion sensors exist. Without them the scan is visual-only. */
    val available = gyro != null && accel != null

    /** Latest gravity-up in device coordinates (TYPE_GRAVITY reads +9.8 along up). */
    @Volatile var gravity = floatArrayOf(0f, 0f, 0f)
        private set

    private var thread: HandlerThread? = null

    // Everything below is guarded by `lock`.
    private val lock = Any()
    private val gyroRing = Ring(RING_SIZE)
    private val accelRing = Ring(RING_SIZE)
    private var scanActive = false
    private var forward = false              // send samples to Native
    private var recorder: DatasetRecorder? = null
    private val gyroStats = Stats()
    private val accelStats = Stats()
    private var lags = FloatArray(256)       // ms, newest IMU sample minus frame time, per frame
    private var lagCount = 0
    private var newestGyroNs = Long.MIN_VALUE
    private var newestAccelNs = Long.MIN_VALUE

    init {
        Log.i(TAG, "imu: gyro ${describe(gyro)}; accel ${describe(accel)}; gravity ${describe(gravitySensor)}")
    }

    private fun describe(s: Sensor?) = if (s == null) "none" else
        "${s.stringType} '${s.name}' minDelay ${s.minDelay} us (max ${if (s.minDelay > 0) 1_000_000 / s.minDelay else 0} Hz)"

    /** Registers or unregisters the listeners. UI thread. */
    fun setActive(active: Boolean) {
        if (active == (thread != null)) return
        if (active) {
            // Above normal priority: a late sample is a sample the scanner has to do without.
            val t = HandlerThread("imu", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
            val h = Handler(t.looper)
            thread = t
            for (s in listOfNotNull(gyro, accel)) {
                sm.registerListener(listener, s, SensorManager.SENSOR_DELAY_FASTEST, 0, h)
            }
            gravitySensor?.let { sm.registerListener(listener, it, SensorManager.SENSOR_DELAY_GAME, 0, h) }
        } else {
            sm.unregisterListener(listener)
            thread?.quitSafely()
            thread = null
        }
    }

    private val listener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val v = e.values
            when (e.sensor.type) {
                Sensor.TYPE_GRAVITY -> {
                    gravity = floatArrayOf(v[0], v[1], v[2])
                    synchronized(lock) { recorder?.gravity(e.timestamp, v[0], v[1], v[2]) }
                }
                // values[0..2] for both the calibrated and the uncalibrated types; the
                // uncalibrated ones add the platform's bias estimate in values[3..5], unused.
                gyro?.type -> synchronized(lock) {
                    gyroRing.add(e.timestamp, v[0], v[1], v[2])
                    newestGyroNs = e.timestamp
                    if (scanActive) take(GYRO, e.timestamp, v[0], v[1], v[2])
                }
                accel?.type -> synchronized(lock) {
                    accelRing.add(e.timestamp, v[0], v[1], v[2])
                    newestAccelNs = e.timestamp
                    if (scanActive) take(ACCEL, e.timestamp, v[0], v[1], v[2])
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    /** One sample into the scanner and the recording. Holds `lock`. */
    private fun take(kind: Int, tNs: Long, x: Float, y: Float, z: Float) {
        if (kind == GYRO) {
            gyroStats.add(tNs)
            if (forward) Native.addGyro(tNs * 1e-9, x, y, z)
            recorder?.gyro(tNs, x, y, z)
        } else {
            accelStats.add(tNs)
            if (forward) Native.addAccel(tNs * 1e-9, x, y, z)
            recorder?.accel(tNs, x, y, z)
        }
    }

    /**
     * Starts handing samples to the scanner (when [forwardToScanner]) and to [rec], beginning with
     * the buffered ones from [fromNs] on. Camera thread, right after Native.start and before the
     * first frame, so the scanner has those samples before it sees the frame.
     */
    fun beginScan(fromNs: Long, forwardToScanner: Boolean, rec: DatasetRecorder?) {
        synchronized(lock) {
            scanActive = true
            forward = forwardToScanner && available
            recorder = rec
            gyroStats.reset()
            accelStats.reset()
            lagCount = 0
            gyroRing.forEachFrom(fromNs) { t, x, y, z -> take(GYRO, t, x, y, z) }
            accelRing.forEachFrom(fromNs) { t, x, y, z -> take(ACCEL, t, x, y, z) }
        }
    }

    /**
     * Notes how far the newest IMU sample the scanner has is ahead of a frame about to be
     * processed (negative: the frame's own motion has not arrived yet). Camera thread.
     */
    fun frameArrived(frameNs: Long) {
        synchronized(lock) {
            if (!scanActive || newestGyroNs == Long.MIN_VALUE || newestAccelNs == Long.MIN_VALUE) return
            if (lagCount == lags.size) lags = lags.copyOf(lags.size * 2)
            lags[lagCount++] = (min(newestGyroNs, newestAccelNs) - frameNs) / 1e6f
        }
    }

    /** Stops forwarding and logs the scan's IMU rates and frame lag. */
    fun endScan() {
        val summary: String
        synchronized(lock) {
            if (!scanActive) return
            scanActive = false
            forward = false
            recorder = null
            val l = lags.copyOf(lagCount).also { it.sort() }
            fun pct(p: Float) = if (l.isEmpty()) Float.NaN else l[((l.size - 1) * p).toInt()]
            summary = String.format(
                Locale.US,
                "imu scan: gyro %s; accel %s; newest IMU sample minus frame time over %d frames: " +
                    "median %.1f ms, p10 %.1f ms, p90 %.1f ms, min %.1f ms",
                gyroStats, accelStats, l.size, pct(0.5f), pct(0.1f), pct(0.9f), pct(0f),
            )
        }
        Log.i(TAG, summary)
    }

    /** Fixed-size ring of (t, x, y, z) samples. */
    private class Ring(val size: Int) {
        private val t = LongArray(size)
        private val v = FloatArray(size * 3)
        private var next = 0
        private var count = 0

        fun add(tNs: Long, x: Float, y: Float, z: Float) {
            t[next] = tNs
            v[3 * next] = x
            v[3 * next + 1] = y
            v[3 * next + 2] = z
            next = (next + 1) % size
            count = min(count + 1, size)
        }

        fun forEachFrom(fromNs: Long, f: (Long, Float, Float, Float) -> Unit) {
            for (k in 0 until count) {
                val i = (next - count + k + size) % size
                if (t[i] >= fromNs) f(t[i], v[3 * i], v[3 * i + 1], v[3 * i + 2])
            }
        }
    }

    /** Sample count, span and largest gap of one sensor over a scan. */
    private class Stats {
        var n = 0
        var first = 0L
        var last = 0L
        var maxGap = 0L

        fun reset() {
            n = 0
            maxGap = 0
        }

        fun add(tNs: Long) {
            if (n == 0) first = tNs else maxGap = max(maxGap, tNs - last)
            last = tNs
            n++
        }

        override fun toString(): String {
            val span = (last - first) / 1e9
            val hz = if (n > 1 && span > 0) (n - 1) / span else 0.0
            return String.format(Locale.US, "%d samples over %.1f s = %.1f Hz, largest gap %.1f ms", n, span, hz, maxGap / 1e6)
        }
    }

    private companion object {
        const val TAG = "sfmscan"
        const val GYRO = 0
        const val ACCEL = 1
        const val RING_SIZE = 1024  // about 2 s at 500 Hz; the scan takes 1 s of it
    }
}
