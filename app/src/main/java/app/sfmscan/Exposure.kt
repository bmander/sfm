package app.sfmscan

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.util.Range
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/*
 * Exposure time held short, gain carrying the brightness (`--es exposure cap`).
 *
 * Why: left to itself, auto-exposure on the Pixel runs the shutter for the whole frame period
 * (25-33 ms at 30 fps indoors, ISO stopping at 376), and the rotational blur of a hand-held scan
 * over that time is 2-4 px median, 4-10 px at the 90th percentile, at 640 px. That wipes out
 * corners exactly when the camera turns. A short exposure with more gain trades blur for noise,
 * which corner tracking tolerates much better.
 *
 * The cap is one flicker period of the mains lighting, 1/120 s (60 Hz) or 1/100 s (50 Hz), not
 * shorter: rows of a rolling-shutter sensor start 15.5 ms apart top to bottom, so an exposure that
 * is not a whole number of flicker periods sees a different share of each lamp cycle per row,
 * i.e. bright and dark bands, and at 30 fps under 60 Hz light (120 Hz flicker, 4 cycles per
 * frame) those bands stand still in the image, a fixed pattern under the moving scene that optical
 * flow cannot tell from texture. A whole period integrates every row over a full cycle. When the
 * gain runs out (dark scene) the cap steps up by whole periods, back down when there is room.
 * `--ei exposure_cap_us N` sets a different first cap (e.g. 5000, for a comparison recording:
 * less blur, flicker bands possible); steps above it are still whole periods.
 *
 * Two ways to hold it, chosen per camera:
 *  - PRIORITY (Android 16+, when CONTROL_AE_AVAILABLE_PRIORITY_MODES lists it): AE stays on in
 *    CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY; the app sets SENSOR_EXPOSURE_TIME,
 *    the camera's own AE picks the gain (and the frame duration, which the 30-30 fps range pins).
 *  - MANUAL (fallback, or `--es exposure manual`): AE off (MANUAL_SENSOR), fixed exposure and
 *    frame duration, and the gain from a loop on the analysis frames' mean brightness. The
 *    camera's own AE runs for the first START_RESULTS results after binding (about 2/3 s, also
 *    long enough for its 50/60 Hz flicker reading), and its exposure x gain sets the first gain,
 *    so the frames do not start dark or blown out. With AE off the camera no longer reports
 *    flicker; `--ei flicker_hz` forces the choice.
 * `--es exposure auto` (the default for now) leaves the camera's AE alone, as before.
 *
 * Nothing here changes what is recorded per frame: exposure_ns and iso are the capture result's
 * values, SENSOR_TIMESTAMP stays the start of the first row's exposure. A shorter exposure moves
 * the frame's effective time (timestamp + exposure / 2 + skew / 2) earlier; that is for the
 * estimator to use, from frame_meta.csv.
 *
 * Thread use: [configure] and [requestOptions] on the UI thread; [onResult] on the camera thread,
 * [setLuma] on the analysis thread; the state they share is guarded by `this`.
 */

enum class ExposurePolicy { AUTO, CAP, MANUAL;
    companion object {
        fun parse(s: String?): ExposurePolicy? = when (s?.lowercase(Locale.US)) {
            null, "", "auto" -> AUTO
            "cap" -> CAP
            "manual" -> MANUAL
            else -> null
        }
    }
}

enum class ExposureRoute { NONE, PRIORITY, MANUAL }

/** What a capture result changed: [resend] the request options; [log] says why (null: routine gain). */
class ExposureUpdate(val resend: Boolean, val log: String?)

class ExposureControl(
    val policy: ExposurePolicy,
    /** First cap asked for, ns, or null for one flicker period. */
    private val capNsRequested: Long?,
    /** 50 or 60 to force the mains frequency, or null to take it from the camera (default 60). */
    private val flickerHzForced: Int?,
) {
    var route = ExposureRoute.NONE
        private set
    /** Why the route is what it is, for the log and camera_info. */
    var routeNote = "auto exposure (default)"
        private set

    private var isoRange: Range<Int>? = null
    private var exposureRange: Range<Long>? = null
    private var frameDurationNs = 1_000_000_000L / 30

    // Guarded by this.
    private var flickerHz = flickerHzForced ?: 60
    private var flickerSource = if (flickerHzForced != null) "forced" else "default"
    private var steps = LongArray(0)
    private var step = 0
    private var iso = 0                 // MANUAL: the gain asked for
    // MANUAL: true until the camera's own AE has run for START_RESULTS results; its exposure x
    // gain then gives the first gain (no dark or blown-out first second), see onResult.
    private var starting = false
    private val startProducts = ArrayList<Double>()
    private var luma = Float.NaN        // latest analysis frame, 0..255
    private var lumaIso = 0             // the gain and exposure that frame was taken with (0: unknown)
    private var lumaExpNs = 0L
    private var flicker50Run = 0
    private val winIso = IntArray(WINDOW)
    private val winLuma = FloatArray(WINDOW)
    private var winN = 0
    private var prevWindowIso = -1
    private var darkStalled = 0
    private var roomBelow = 0
    private var stepUpIso = -1          // median ISO when the last step up was taken
    private var sinceIsoChange = 0

    /** Cap in force, ns; 0 when the camera's own AE runs. */
    val capNs: Long @Synchronized get() = if (route == ExposureRoute.NONE || steps.isEmpty()) 0 else steps[step]

    /**
     * Picks the route for the bound camera: [request] receives the capture requests (the logical
     * camera), [stream] produces the frames (a pinned physical camera, or the same). [fps]: the
     * session's AE target frame-rate range (its upper end sets the frame duration). UI thread.
     */
    @Synchronized
    fun configure(request: CameraCharacteristics, stream: CameraCharacteristics, fps: Range<Int>?) {
        isoRange = stream.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            ?: request.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        exposureRange = stream.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            ?: request.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        frameDurationNs = 1_000_000_000L / (fps?.upper ?: 30)
        val manualSensor = request.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
        val priority = Build.VERSION.SDK_INT >= 36 &&
            priorityModes(request)?.contains(CameraMetadata.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY) == true
        val manualOk = manualSensor && isoRange != null &&
            request.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AE_MODE_OFF) == true
        route = when (policy) {
            ExposurePolicy.AUTO -> ExposureRoute.NONE
            ExposurePolicy.CAP -> if (priority) ExposureRoute.PRIORITY else if (manualOk) ExposureRoute.MANUAL else ExposureRoute.NONE
            ExposurePolicy.MANUAL -> if (manualOk) ExposureRoute.MANUAL else ExposureRoute.NONE
        }
        routeNote = when {
            policy == ExposurePolicy.AUTO -> "auto exposure (default; --es exposure cap to hold it short)"
            route == ExposureRoute.PRIORITY -> "AE exposure-time priority (camera AE picks the gain)"
            route == ExposureRoute.MANUAL && policy == ExposurePolicy.CAP ->
                "manual exposure and gain (AE off): the camera does not list exposure-time priority " +
                    "(priority modes ${priorityModes(request)?.joinToString(",", "[", "]") ?: "not reported"})"
            route == ExposureRoute.MANUAL -> "manual exposure and gain (AE off), as asked (--es exposure manual)"
            else -> "auto exposure: --es exposure ${policy.name.lowercase(Locale.US)} asked for, but the camera has neither " +
                "exposure-time priority nor manual sensor control (manual sensor $manualSensor, ISO range $isoRange)"
        }
        makeSteps()
        step = 0
        iso = isoRange?.let { min(max(INITIAL_ISO, it.lower), it.upper) } ?: INITIAL_ISO
        starting = route == ExposureRoute.MANUAL
        startProducts.clear()
        resetWindow()
        stepUpIso = -1
    }

    /** The options this route adds to the repeating request (none for NONE). UI thread. */
    @Synchronized
    fun requestOptions(): List<Pair<CaptureRequest.Key<*>, Any>> = when (route) {
        ExposureRoute.NONE -> emptyList()
        ExposureRoute.PRIORITY -> if (Build.VERSION.SDK_INT >= 36) listOf(
            CaptureRequest.CONTROL_AE_MODE to CaptureRequest.CONTROL_AE_MODE_ON,
            CaptureRequest.CONTROL_AE_PRIORITY_MODE to CaptureRequest.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY,
            CaptureRequest.SENSOR_EXPOSURE_TIME to steps[step],
        ) else emptyList()
        ExposureRoute.MANUAL -> if (starting) emptyList() else listOf(
            CaptureRequest.CONTROL_AE_MODE to CaptureRequest.CONTROL_AE_MODE_OFF,
            CaptureRequest.SENSOR_EXPOSURE_TIME to steps[step],
            CaptureRequest.SENSOR_SENSITIVITY to iso,
            CaptureRequest.SENSOR_FRAME_DURATION to frameDurationNs,
        )
    }

    /**
     * Mean brightness of the latest analysis frame (0..255), and the gain and exposure time its
     * capture result reports (null when that result has not been seen). Analysis thread.
     */
    @Synchronized
    fun setLuma(v: Float, frameIso: Int?, frameExposureNs: Long?) {
        luma = v
        lumaIso = frameIso ?: 0
        lumaExpNs = frameExposureNs ?: 0L
    }

    /**
     * One capture result: [exposureNs] and [iso] as the frame used them, [sceneFlicker] the
     * camera's STATISTICS_SCENE_FLICKER (null when not reported). Returns what changed, or null.
     * Camera thread.
     */
    @Synchronized
    fun onResult(exposureNs: Long?, isoNow: Int?, sceneFlicker: Int?): ExposureUpdate? {
        if (route == ExposureRoute.NONE) return null
        var change: String? = null
        var gain = false
        // Mains frequency from the camera, once: 50 Hz reported steadily switches the periods.
        if (flickerHzForced == null && flickerHz == 60) {
            flicker50Run = if (sceneFlicker == CameraMetadata.STATISTICS_SCENE_FLICKER_50HZ) flicker50Run + 1 else 0
            if (flicker50Run >= FLICKER_RESULTS) {
                flickerHz = 50
                flickerSource = "camera"
                val old = steps[step]
                makeSteps()
                step = steps.indexOfFirst { it >= old }.let { if (it < 0) steps.size - 1 else it }
                change = "the camera reports 50 Hz flicker: cap now ${ms(steps[step])} ms"
            }
        }
        if (isoNow == null || exposureNs == null) return update(change, gain)
        if (starting) {
            // The camera's AE converges over the first frames: the later results count.
            startProducts += exposureNs.toDouble() * isoNow
            if (startProducts.size < START_RESULTS) return update(change, gain)
            val tail = startProducts.takeLast(START_RESULTS / 2).sorted()
            val r = isoRange!!
            iso = min(r.upper, max(r.lower, (tail[tail.size / 2] / steps[step]).toInt()))
            starting = false
            return update("manual exposure starts at ISO $iso, ${ms(steps[step])} ms: the camera's AE had " +
                "exposure x ISO ${"%.0f".format(Locale.US, tail[tail.size / 2] / 1e6)} ms", false)
        }
        winIso[winN] = isoNow
        winLuma[winN] = luma
        winN++
        if (route == ExposureRoute.MANUAL) gain = manualGain()
        if (winN < WINDOW) return update(change, gain)
        val medIso = median(winIso)
        val meanLuma = winLuma.filter { !it.isNaN() }.let { if (it.isEmpty()) Float.NaN else it.average().toFloat() }
        val top = isoRange?.upper ?: Int.MAX_VALUE
        // Out of gain: at the top of the range, or (PRIORITY) the camera's AE no longer raising
        // the gain while the image stays dark (it may stop short of the sensor's range).
        val stalled = prevWindowIso > 0 && abs(medIso - prevWindowIso) <= 0.03 * prevWindowIso
        val dark = !meanLuma.isNaN() && meanLuma < LUMA_DARK
        val exhausted = dark && (medIso >= 0.9 * top || (route == ExposureRoute.PRIORITY && stalled))
        darkStalled = if (exhausted) darkStalled + 1 else 0
        // Room below: the next lower cap would need the gain scaled by its ratio, which must
        // stay well under what the gain reached when it ran out.
        val ceiling = if (stepUpIso > 0) stepUpIso else top
        roomBelow = if (step > 0 && medIso.toDouble() * steps[step] / steps[step - 1] <= 0.6 * ceiling) roomBelow + 1 else 0
        if (darkStalled >= 2 && step < steps.size - 1) {
            step++
            if (route == ExposureRoute.MANUAL) rescaleIso(steps[step - 1], steps[step])
            stepUpIso = medIso
            darkStalled = 0
            change = "gain exhausted (ISO $medIso, mean luma ${"%.0f".format(Locale.US, meanLuma)}): cap up to ${ms(steps[step])} ms"
        } else if (roomBelow >= 3) {
            step--
            if (route == ExposureRoute.MANUAL) rescaleIso(steps[step + 1], steps[step])
            roomBelow = 0
            if (step == 0) stepUpIso = -1
            change = "gain to spare (ISO $medIso): cap down to ${ms(steps[step])} ms"
        }
        prevWindowIso = medIso
        resetWindow()
        return update(change, gain)
    }

    private fun update(log: String?, gain: Boolean) = if (log != null || gain) ExposureUpdate(true, log) else null

    /** MANUAL: the same brightness at a new exposure time. */
    private fun rescaleIso(fromNs: Long, toNs: Long) {
        val r = isoRange ?: return
        iso = min(r.upper, max(r.lower, (iso.toDouble() * fromNs / toNs).toInt()))
    }

    /**
     * MANUAL: moves the gain towards the target brightness every few results; true when it
     * changed. The correction is computed from the gain and exposure the measured frame was
     * actually taken with (its capture result), not from the gain last asked for, so the few
     * frames a request takes to show up in the image cannot make it overshoot; a frame whose
     * result is unknown is skipped. Brightness is gamma-encoded, roughly gain^(1/2.2), so the
     * exponent 1.5 closes about two thirds of the gap per step (and is still stable if the
     * response were linear). Bounded to 4x either way per step.
     */
    private fun manualGain(): Boolean {
        val r = isoRange ?: return false
        if (luma.isNaN() || lumaIso <= 0 || lumaExpNs <= 0 || ++sinceIsoChange < GAIN_EVERY) return false
        sinceIsoChange = 0
        val ratio = min(4.0, max(0.25, Math.pow(LUMA_TARGET.toDouble() / max(luma, 1f), GAIN_EXPONENT)))
        val want = min(r.upper, max(r.lower, (lumaIso * (lumaExpNs.toDouble() / steps[step]) * ratio).toInt()))
        if (abs(want - iso) <= 0.04 * iso) return false
        iso = want
        return true
    }

    /** One line: route, cap, mains frequency, and the gain and exposure range seen. Any thread. */
    @Synchronized
    fun describe(): String = buildString {
        append("route ").append(route.name.lowercase(Locale.US))
        if (route != ExposureRoute.NONE) {
            append(", cap ").append(ms(steps[step])).append(" ms (step ").append(step + 1).append(" of ").append(steps.size)
            append(", ").append(flickerHz).append(" Hz ").append(flickerSource).append(')')
            if (route == ExposureRoute.MANUAL) append(", ISO asked ").append(iso)
        }
        append(", ISO range ").append(isoRange ?: "not reported")
        append(", exposure range ").append(exposureRange?.let { "${ms(it.lower)}-${ms(it.upper)} ms" } ?: "not reported")
    }

    /** camera_info.txt lines (see DatasetRecorder). */
    @Synchronized
    fun infoLines(): String = buildString {
        append("exposure_policy ").append(policy.name.lowercase(Locale.US)).append('\n')
        append("exposure_route ").append(route.name.lowercase(Locale.US)).append('\n')
        append("exposure_cap_ns ").append(if (route == ExposureRoute.NONE) 0 else steps[0]).append('\n')
        append("exposure_cap_steps_ns ").append(if (route == ExposureRoute.NONE) "none" else steps.joinToString(" ")).append('\n')
        append("exposure_flicker_hz ").append(flickerHz).append(' ').append(flickerSource).append('\n')
    }

    private fun makeSteps() {
        val period = 1_000_000_000L / (2L * flickerHz)
        // The longest exposure a frame allows: the frame duration, less what the sensor needs
        // between frames, which the camera enforces itself (it clamps a longer request).
        val longest = min(frameDurationNs, exposureRange?.upper ?: frameDurationNs)
        val shortest = exposureRange?.lower ?: 0L
        val first = max(shortest, min(longest, capNsRequested ?: period))
        val list = arrayListOf(first)
        var k = 1L
        while (k * period <= longest) {
            if (k * period > first) list += k * period
            k++
        }
        if (list.last() < longest) list += longest
        steps = list.toLongArray()
    }

    private fun resetWindow() {
        winN = 0
    }

    companion object {
        const val WINDOW = 30            // results per decision, 1 s at 30 fps
        const val FLICKER_RESULTS = 15
        const val GAIN_EVERY = 3
        const val INITIAL_ISO = 400
        const val START_RESULTS = 20     // MANUAL: results of the camera's AE before taking over
        const val GAIN_EXPONENT = 1.5
        const val LUMA_TARGET = 110f     // mean of the frame's centre, 0..255
        const val LUMA_DARK = 70f

        fun ms(ns: Long) = String.format(Locale.US, "%.2f", ns / 1e6)

        fun median(a: IntArray): Int = a.sortedArray()[a.size / 2]

        fun priorityModes(c: CameraCharacteristics): IntArray? =
            if (Build.VERSION.SDK_INT >= 36) c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_PRIORITY_MODES) else null
    }
}
