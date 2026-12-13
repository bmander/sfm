package app.sfmscan

import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/** What a capture result or a scan event changed: [resend] the request options; [log] says why (null: a routine gain change). */
class ExposureUpdate(val resend: Boolean, val log: String?)

/**
 * The exposure cap's decisions, free of Android types so that they can be run off the phone (see
 * Exposure.kt for the why and the two routes). [manual]: the MANUAL route (the app sets the gain);
 * else PRIORITY (the camera's AE sets it). Gain limits [isoMin]..[isoMax]; exposure limits
 * [shortestNs]..[longestNs] (longest: what a frame allows). Not thread-safe: ExposureControl
 * serialises the calls.
 *
 * Steps: the first cap (one flicker period, or [capFirstNs]), then every whole number of flicker
 * periods above it up to [longestNs].
 *  - Up, one step: only while a scan runs, after two one-second windows in which the image is
 *    dark (mean centre luma under LUMA_DARK) and the gain is out (at 90% of the range top, or for
 *    PRIORITY the camera's AE no longer raising it). Outside a scan the preview may simply be
 *    dark: a phone lying face down must not leave the next scan starting at 33 ms.
 *  - Down, as many steps as fit: after one window in which the lowest step's gain for the target
 *    brightness would be at most DOWN_MARGIN of the gain the last step up was taken at (or the
 *    range top). The gap between that and the step-up condition is the hysteresis.
 *  - At scan start: straight to the lowest step whose gain for the target brightness is within
 *    START_MARGIN of the range top, from the newest frame; no hand-over to the camera's AE.
 * Gain (MANUAL): the camera's AE runs for the first START_RESULTS results, and its exposure x gain
 * sets the first gain; then every GAIN_EVERY results the gain moves towards the target brightness,
 * computed from the gain and exposure the measured frame was actually taken with (so request
 * latency cannot make it overshoot), exponent GAIN_EXPONENT for gamma-encoded luma, at most 4x.
 */
class ExposureLogic(
    val manual: Boolean,
    val isoMin: Int,
    val isoMax: Int,
    private val shortestNs: Long,
    private val longestNs: Long,
    private val capFirstNs: Long?,
    private val flickerHzForced: Int?,
) {
    var flickerHz = flickerHzForced ?: 60
        private set
    var flickerSource = if (flickerHzForced != null) "forced" else "default"
        private set
    var steps = LongArray(0)
        private set
    var step = 0
        private set
    /** MANUAL: the gain asked for. */
    var iso = min(max(INITIAL_ISO, isoMin), isoMax)
        private set
    /** MANUAL: the camera's AE still runs (the first START_RESULTS results). */
    var starting = manual
        private set
    var scanning = false
        private set
    val capNs get() = steps[step]

    private val startProducts = ArrayList<Double>()
    private var luma = Float.NaN
    private var lumaIso = 0
    private var lumaExpNs = 0L
    private var lastIso = 0
    private var lastExpNs = 0L
    private var flicker50Run = 0
    private val winIso = IntArray(WINDOW)
    private val winExp = LongArray(WINDOW)
    private val winLuma = FloatArray(WINDOW)
    private var winN = 0
    private var prevWindowIso = -1
    private var darkWindows = 0
    private var stepUpIso = -1
    private var sinceGain = 0
    // Unlogged gain sends since takeSendStats.
    private var gainSends = 0
    private var gainMaxRatio = 1.0

    init {
        makeSteps()
    }

    /** Mean centre luma (0..255) of an analysis frame, and the gain and exposure it was taken with (0: unknown). */
    fun setLuma(v: Float, frameIso: Int, frameExposureNs: Long) {
        luma = v
        lumaIso = frameIso
        lumaExpNs = frameExposureNs
    }

    /** A scan starts: the lowest step the light allows, from the newest frame. */
    fun scanStart(): ExposureUpdate {
        scanning = true
        resetWindow()
        darkWindows = 0
        val from = steps[step]
        val p = product()
        if (starting || p == null) return ExposureUpdate(false, "scan start: cap stays ${ms(from)} ms (no measured frame yet)")
        var k = 0
        while (k < steps.size - 1 && p / steps[k] > START_MARGIN * isoMax) k++
        step = k
        if (step == 0) stepUpIso = -1
        if (manual) iso = clampIso(p / steps[k])
        val gainNote = if (manual) ", ISO $iso" else ""
        return ExposureUpdate(
            true,
            "scan start: cap ${ms(from)} -> ${ms(steps[k])} ms$gainNote (newest frame ISO $lumaIso, " +
                "${ms(lumaExpNs)} ms, luma ${"%.0f".format(Locale.US, luma)})",
        )
    }

    fun scanStop() {
        scanning = false
        darkWindows = 0
    }

    /**
     * One capture result: the exposure and gain the frame used, and whether the camera reported
     * 50 Hz flicker for it.
     */
    fun onResult(exposureNs: Long?, isoNow: Int?, flicker50: Boolean): ExposureUpdate? {
        var log: String? = null
        var gain = false
        if (flickerHzForced == null && flickerHz == 60) {
            flicker50Run = if (flicker50) flicker50Run + 1 else 0
            if (flicker50Run >= FLICKER_RESULTS) {
                flickerHz = 50
                flickerSource = "camera"
                val old = steps[step]
                makeSteps()
                step = steps.indexOfFirst { it >= old }.let { if (it < 0) steps.size - 1 else it }
                log = "the camera reports 50 Hz flicker: cap now ${ms(steps[step])} ms"
            }
        }
        if (isoNow == null || exposureNs == null) return update(log, gain)
        lastIso = isoNow
        lastExpNs = exposureNs
        if (starting) {
            // The camera's AE converges over the first frames: the later results count.
            startProducts += exposureNs.toDouble() * isoNow
            if (startProducts.size < START_RESULTS) return update(log, gain)
            val tail = startProducts.takeLast(START_RESULTS / 2).sorted()
            iso = clampIso(tail[tail.size / 2] / steps[step])
            starting = false
            return ExposureUpdate(
                true,
                "manual exposure starts at ISO $iso, ${ms(steps[step])} ms: the camera's AE had exposure x ISO " +
                    "%.0f ms".format(Locale.US, tail[tail.size / 2] / 1e6),
            )
        }
        winIso[winN] = isoNow
        winExp[winN] = exposureNs
        winLuma[winN] = luma
        winN++
        if (manual) gain = manualGain()
        if (winN < WINDOW) return update(log, gain)

        val medIso = winIso.sortedArray()[WINDOW / 2]
        val medExp = winExp.sortedArray()[WINDOW / 2]
        val lumas = winLuma.filter { !it.isNaN() }
        val meanLuma = if (lumas.isEmpty()) Float.NaN else lumas.average().toFloat()
        val stalled = prevWindowIso > 0 && abs(medIso - prevWindowIso) <= 0.03 * prevWindowIso
        prevWindowIso = medIso
        resetWindow()
        if (meanLuma.isNaN()) return update(log, gain)
        val dark = meanLuma < LUMA_DARK
        val exhausted = dark && (medIso >= 0.9 * isoMax || (!manual && stalled))
        darkWindows = if (exhausted && scanning) darkWindows + 1 else 0
        // Gain the target brightness would need at each step, from this window.
        val p = medExp.toDouble() * medIso * (LUMA_TARGET / max(meanLuma, 1f)).toDouble().pow(GAIN_EXPONENT)
        val ceiling = if (stepUpIso > 0) min(stepUpIso, isoMax) else isoMax
        var down = step
        while (down > 0 && p / steps[down - 1] <= DOWN_MARGIN * ceiling) down--
        val why = "(window: ISO $medIso, ${ms(medExp)} ms, mean luma ${"%.0f".format(Locale.US, meanLuma)})"
        if (darkWindows >= 2 && step < steps.size - 1) {
            val from = steps[step]
            step++
            if (manual) iso = clampIso(iso.toDouble() * from / steps[step])
            stepUpIso = medIso
            darkWindows = 0
            log = "exposure step up: cap ${ms(from)} -> ${ms(steps[step])} ms $why"
        } else if (down < step) {
            val from = steps[step]
            if (manual) iso = clampIso(iso.toDouble() * from / steps[down])
            step = down
            if (step == 0) stepUpIso = -1
            log = "exposure step down: cap ${ms(from)} -> ${ms(steps[step])} ms $why"
        }
        return update(log, gain)
    }

    /** Unlogged gain sends since the last call and the largest single gain change (ratio). */
    fun takeSendStats(): Pair<Int, Double> = Pair(gainSends, gainMaxRatio).also {
        gainSends = 0
        gainMaxRatio = 1.0
    }

    /** exposure x gain the target brightness needs, from the newest frame (null: none measured). */
    private fun product(): Double? {
        if (luma.isNaN() || lumaIso <= 0 || lumaExpNs <= 0) return null
        return lumaExpNs.toDouble() * lumaIso * (LUMA_TARGET / max(luma, 1f)).toDouble().pow(GAIN_EXPONENT)
    }

    private fun manualGain(): Boolean {
        if (luma.isNaN() || lumaIso <= 0 || lumaExpNs <= 0 || ++sinceGain < GAIN_EVERY) return false
        sinceGain = 0
        val ratio = min(4.0, max(0.25, (LUMA_TARGET / max(luma, 1f)).toDouble().pow(GAIN_EXPONENT)))
        val want = clampIso(lumaIso * (lumaExpNs.toDouble() / steps[step]) * ratio)
        if (abs(want - iso) <= 0.04 * iso) return false
        val r = if (want > iso) want.toDouble() / iso else iso.toDouble() / want
        gainMaxRatio = max(gainMaxRatio, r)
        gainSends++
        iso = want
        return true
    }

    private fun update(log: String?, gain: Boolean) = if (log != null || gain) ExposureUpdate(true, log) else null

    private fun clampIso(v: Double) = min(isoMax, max(isoMin, v.toInt()))

    private fun resetWindow() {
        winN = 0
    }

    private fun makeSteps() {
        val period = 1_000_000_000L / (2L * flickerHz)
        val first = max(shortestNs, min(longestNs, capFirstNs ?: period))
        val list = arrayListOf(first)
        var k = 1L
        while (k * period <= longestNs) {
            if (k * period > first) list += k * period
            k++
        }
        // The frame's own limit as a last step, unless a whole period already reaches it (4 x
        // 1/120 s is 33,333,332 ns against a 33,333,333 ns frame).
        if (longestNs - list.last() > period / 4) list += longestNs
        steps = list.toLongArray()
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
        const val DOWN_MARGIN = 0.6
        const val START_MARGIN = 0.9

        fun ms(ns: Long) = String.format(Locale.US, "%.2f", ns / 1e6)
    }
}
