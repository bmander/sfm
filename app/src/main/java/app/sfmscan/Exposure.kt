package app.sfmscan

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.util.Range
import java.util.Locale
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
 * The decisions (steps, gain loop, scan start) are in ExposureLogic.kt; this file binds them to
 * the camera.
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
 *    frame duration, and the gain from a loop on the analysis frames' brightness (mean of the
 *    whole frame's unclipped part, held back by the 95th percentile; see ExposureLogic). The
 *    camera's own AE runs for the first START_RESULTS results after binding (about 2/3 s, also
 *    long enough for its 50/60 Hz flicker reading), and its exposure x gain sets the first gain,
 *    so the frames do not start dark or blown out. With AE off the camera no longer reports
 *    flicker; `--ei flicker_hz` forces the choice.
 * `--ef exposure_gain_step X` (default 1.25) limits each gain change of the MANUAL loop to a
 * factor X (<= 1: no limit): the tracker assumes constant brightness between consecutive frames.
 * `--es exposure auto` (the default for now) leaves the camera's AE alone, as before.
 *
 * Nothing here changes what is recorded per frame: exposure_ns and iso are the capture result's
 * values, SENSOR_TIMESTAMP stays the start of the first row's exposure. A shorter exposure moves
 * the frame's effective time (timestamp + exposure / 2 + skew / 2) earlier; that is for the
 * estimator to use, from frame_meta.csv.
 *
 * Thread use: [configure], [requestOptions], [scanStart], [scanStop] on the UI thread; [onResult]
 * on the camera thread, [setMeter] on the analysis thread; all guarded by `this`.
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

class ExposureControl(
    val policy: ExposurePolicy,
    /** First cap asked for, ns, or null for one flicker period. */
    private val capNsRequested: Long?,
    /** 50 or 60 to force the mains frequency, or null to take it from the camera (default 60). */
    private val flickerHzForced: Int?,
    /** MANUAL: the largest gain change per send (<= 1: none). */
    private val maxGainStep: Double = ExposureLogic.DEFAULT_GAIN_STEP,
) {
    var route = ExposureRoute.NONE
        private set
    /** Why the route is what it is, for the log and camera_info. */
    var routeNote = "auto exposure (default)"
        private set

    private var isoRange: Range<Int>? = null
    private var exposureRange: Range<Long>? = null
    private var frameDurationNs = 1_000_000_000L / 30
    private var logic: ExposureLogic? = null  // null for NONE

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
        // The longest exposure a frame allows: the frame duration (the camera clamps a request to
        // what the sensor can do between frames).
        logic = if (route == ExposureRoute.NONE) null else ExposureLogic(
            manual = route == ExposureRoute.MANUAL,
            isoMin = isoRange?.lower ?: 50,
            isoMax = isoRange?.upper ?: 3200,
            shortestNs = exposureRange?.lower ?: 0L,
            longestNs = min(frameDurationNs, exposureRange?.upper ?: frameDurationNs),
            capFirstNs = capNsRequested,
            flickerHzForced = flickerHzForced,
            maxGainStep = maxGainStep,
        )
    }

    /** The options this route adds to the repeating request (none for NONE, or while MANUAL starts on AE). UI thread. */
    @Synchronized
    fun requestOptions(): List<Pair<CaptureRequest.Key<*>, Any>> {
        val l = logic ?: return emptyList()
        return when (route) {
            ExposureRoute.NONE -> emptyList()
            ExposureRoute.PRIORITY -> if (Build.VERSION.SDK_INT >= 36) listOf(
                CaptureRequest.CONTROL_AE_MODE to CaptureRequest.CONTROL_AE_MODE_ON,
                CaptureRequest.CONTROL_AE_PRIORITY_MODE to CaptureRequest.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY,
                CaptureRequest.SENSOR_EXPOSURE_TIME to l.capNs,
            ) else emptyList()
            ExposureRoute.MANUAL -> if (l.starting) emptyList() else listOf(
                CaptureRequest.CONTROL_AE_MODE to CaptureRequest.CONTROL_AE_MODE_OFF,
                CaptureRequest.SENSOR_EXPOSURE_TIME to l.capNs,
                CaptureRequest.SENSOR_SENSITIVITY to l.iso,
                CaptureRequest.SENSOR_FRAME_DURATION to frameDurationNs,
            )
        }
    }

    private val meterNs = LongArray(512)
    private var meterN = 0

    /** An analysis frame's brightness ([tNs]: its sensor timestamp), and how long metering it took. Analysis thread. */
    @Synchronized
    fun setMeter(tNs: Long, m: Meter, tookNs: Long) {
        if (meterN < meterNs.size) meterNs[meterN++] = tookNs
        logic?.setMeter(tNs, m)
    }

    /** One capture result ([tNs]: its sensor timestamp). Camera thread. */
    @Synchronized
    fun onResult(tNs: Long, exposureNs: Long?, isoNow: Int?, sceneFlicker: Int?): ExposureUpdate? =
        logic?.onResult(tNs, exposureNs, isoNow, sceneFlicker == CameraMetadata.STATISTICS_SCENE_FLICKER_50HZ)

    /** A scan starts: the cap goes to the lowest step the light allows (sent with the focus lock). UI thread. */
    @Synchronized
    fun scanStart(): ExposureUpdate? = logic?.scanStart()

    @Synchronized
    fun scanStop() {
        logic?.scanStop()
    }

    /**
     * For the status line, since the last call: gain sends (count, largest change, how many the
     * per-send limit cut short), how luma and results were paired, and the metering time.
     */
    @Synchronized
    fun takeStatus(): String {
        val t = meterNs.copyOf(meterN).sorted()
        meterN = 0
        val time = if (t.isEmpty()) "no frames metered" else
            String.format(Locale.US, "metering p50 %.0f us, max %.0f us over %d frames", t[t.size / 2] / 1e3, t.last() / 1e3, t.size)
        val s = logic?.takeStats() ?: return time
        return String.format(
            Locale.US,
            "gain-loop sends %d (largest ISO change %.2fx, %d cut to the %.2fx limit); metered frames paired with their " +
                "result: %d at the frame, %d at the result, %d never; %s",
            s.sends, s.maxRatio, s.limited, maxGainStep, s.pairedAtFrame, s.pairedAtResult, s.unpaired, time,
        )
    }

    /** One line: route, cap, mains frequency, and the gain and exposure ranges. Any thread. */
    @Synchronized
    fun describe(): String = buildString {
        append("route ").append(route.name.lowercase(Locale.US))
        logic?.let { l ->
            append(", cap ").append(ms(l.capNs)).append(" ms (step ").append(l.step + 1).append(" of ").append(l.steps.size)
            append(", ").append(l.flickerHz).append(" Hz ").append(l.flickerSource).append(')')
            if (route == ExposureRoute.MANUAL) append(if (l.starting) ", camera AE still running" else ", ISO asked ${l.iso}")
            append(if (l.scanning) ", scanning" else ", not scanning")
        }
        append(", ISO range ").append(isoRange ?: "not reported")
        append(", exposure range ").append(exposureRange?.let { "${ms(it.lower)}-${ms(it.upper)} ms" } ?: "not reported")
    }

    /** camera_info.txt lines (see DatasetRecorder). */
    @Synchronized
    fun infoLines(): String = buildString {
        val l = logic
        append("exposure_policy ").append(policy.name.lowercase(Locale.US)).append('\n')
        append("exposure_route ").append(route.name.lowercase(Locale.US)).append('\n')
        append("exposure_cap_ns ").append(l?.steps?.get(0) ?: 0).append('\n')
        append("exposure_cap_steps_ns ").append(l?.steps?.joinToString(" ") ?: "none").append('\n')
        append("exposure_gain_step ").append(if (route == ExposureRoute.MANUAL) "$maxGainStep" else "none").append('\n')
        append("exposure_flicker_hz ").append(l?.flickerHz ?: (flickerHzForced ?: 60)).append(' ')
            .append(l?.flickerSource ?: if (flickerHzForced != null) "forced" else "default").append('\n')
    }

    companion object {
        fun ms(ns: Long) = ExposureLogic.ms(ns)

        fun priorityModes(c: CameraCharacteristics): IntArray? =
            if (Build.VERSION.SDK_INT >= 36) c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_PRIORITY_MODES) else null
    }
}
