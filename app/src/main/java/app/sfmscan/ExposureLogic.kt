package app.sfmscan

import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/** What a capture result or a scan event changed: [resend] the request options; [log] says why (null: a routine gain change). */
class ExposureUpdate(val resend: Boolean, val log: String?)

/**
 * Brightness of one analysis frame, luma 0..255 over the whole frame: [mean], 95th percentile
 * [p95], and the mean of the samples below CLIPPED ([meanUnclipped]) and their share ([unclipped]).
 */
class Meter(val mean: Float, val p95: Float, val meanUnclipped: Float = mean, val unclipped: Float = 1f)

/** Counters since the last status line (see ExposureLogic.takeStats). */
class ExposureStats(
    /** Gain sends (not logged one by one) and the largest single gain change among them. */
    val sends: Int,
    val maxRatio: Double,
    /** Sends the per-send limit cut short. */
    val limited: Int,
    /** Luma / result pairs completed when the frame was metered (its result had come first) and when its result came. */
    val pairedAtFrame: Int,
    val pairedAtResult: Int,
    /** Metered frames whose result never came (dropped from the pending list). */
    val unpaired: Int,
)

/**
 * The exposure cap's decisions, free of Android types so that they can be run off the phone (see
 * Exposure.kt for the why and the two routes). [manual]: the MANUAL route (the app sets the gain);
 * else PRIORITY (the camera's AE sets it). Gain limits [isoMin]..[isoMax]; exposure limits
 * [shortestNs]..[longestNs] (longest: what a frame allows). [maxGainStep]: the largest gain change
 * one send may make (1.25: +-25%), or <= 1 for none. Not thread-safe: ExposureControl serialises
 * the calls.
 *
 * Metering: each analysis frame's whole-frame luma mean and 95th percentile ([Meter]) are paired
 * with the gain and exposure that frame was taken with, from its own capture result, by sensor
 * timestamp. The result can come before or after the frame reaches the analyser (outside a scan
 * the analyser is idle and usually gets the frame first), so whichever comes second completes the
 * pair; a frame without its result yet never replaces the last complete pair.
 *
 * Gain law (gainRatio): the change of exposure x gain that brings
 *  - the mean of the unclipped part of the frame (below CLIPPED) to LUMA_TARGET (a clipped
 *    window or lamp has no texture to expose for, and would otherwise pull the room down by its
 *    own clipped brightness), but no further than brings
 *  - the 95th percentile to P95_TARGET, the start of the ISP tone curve's shoulder, where texture
 *    is compressed towards white (a frame with a dark screen in the middle and a bright desk
 *    around it otherwise ends up with the desk there); while the 95th percentile is clipped the
 *    true ratio is unknown, so a fixed P95_CLIPPED_RATIO;
 *  - and the highlight limit stops at an unclipped mean of LUMA_FLOOR (about one stop under the
 *    target), so a window or lamp in view does not make the room dark: the room is what the
 *    tracker can use.
 * A frame less than MIN_UNCLIPPED unclipped (pointing into a lamp, or after the lights went up)
 * gets P95_CLIPPED_RATIO.
 * Luma is gamma-encoded; GAIN_EXPONENT 1.5 (below the 2.2 of the encoding) under-corrects, so the
 * loop approaches from one side.
 *
 * Steps: the first cap (one flicker period, or [capFirstNs]), then every whole number of flicker
 * periods above it up to [longestNs].
 *  - Up, one step: only while a scan runs, after two one-second windows in which the image is
 *    dark (mean under LUMA_DARK) and the gain is out (at 90% of the range top, or for PRIORITY the
 *    camera's AE no longer raising it). Outside a scan the preview may simply be dark: a phone
 *    lying face down must not leave the next scan starting at 33 ms.
 *  - Down, as many steps as fit: after one window in which the lowest step's gain for the gain
 *    law would be at most DOWN_MARGIN of the gain the last step up was taken at (or the range
 *    top). The gap between that and the step-up condition is the hysteresis.
 *  - At scan start: straight to the lowest step whose gain for the gain law is within
 *    START_MARGIN of the range top, from the newest complete pair; no hand-over to the camera's AE.
 * Gain (MANUAL): the camera's AE runs for the first START_RESULTS results, and its exposure x gain
 * sets the first gain. Then every GAIN_EVERY results, unless the gain law's value is within
 * DEAD_BAND, the gain moves APPROACH of the way (in log) towards it, by at most [maxGainStep]. The
 * value comes from the gain and exposure the metered frame was actually taken with, so request
 * latency cannot make it overshoot. The tracker assumes constant brightness between consecutive
 * frames, so small frequent changes rather than large rare ones: in the simulation (panning
 * between a dim and a bright part of a room) every 2 / 4% / half the way gives frame-to-frame
 * brightness changes of p95 1.8%, against 4.5% for every 3 / 8% / all the way, and the Pixel's
 * own AE 1.7% on a real recording; for about three times the sends (9 a second while panning).
 */
class ExposureLogic(
    val manual: Boolean,
    val isoMin: Int,
    val isoMax: Int,
    private val shortestNs: Long,
    private val longestNs: Long,
    private val capFirstNs: Long?,
    private val flickerHzForced: Int?,
    val maxGainStep: Double = DEFAULT_GAIN_STEP,
    // The gain loop's cadence (results between evaluations), dead band and the share of the
    // (log) error one send removes; parameters so that the simulation can compare settings.
    private val gainEvery: Int = GAIN_EVERY,
    private val deadBand: Double = DEAD_BAND,
    private val approach: Double = APPROACH,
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

    /** One metered frame with the exposure and gain it was taken with; [result]: index of its capture result. */
    private class Pair(val meter: Meter, val exposureNs: Long, val iso: Int, val result: Long)
    private class Shot(val exposureNs: Long, val iso: Int, val result: Long)

    private var results = 0L
    private val pendingMeters = LinkedHashMap<Long, Meter>()
    private val pendingShots = LinkedHashMap<Long, Shot>()
    private var pair: Pair? = null

    private val startProducts = ArrayList<Double>()
    private var flicker50Run = 0
    private val winIso = IntArray(WINDOW)
    private val winExp = LongArray(WINDOW)
    private var winN = 0
    private val winNeed = ArrayList<Double>()   // exposure x gain the gain law asks for, per new pair
    private val winMean = ArrayList<Float>()
    private val winP95 = ArrayList<Float>()
    private var lastWindowPair = -1L
    private var prevWindowIso = -1
    private var darkWindows = 0
    private var stepUpIso = -1
    private var sinceGain = 0
    // Since takeStats.
    private var gainSends = 0
    private var gainMaxRatio = 1.0
    private var gainLimited = 0
    private var pairedAtFrame = 0
    private var pairedAtResult = 0
    private var unpaired = 0

    init {
        makeSteps()
    }

    /** An analysis frame's brightness; [tNs]: its sensor timestamp. */
    fun setMeter(tNs: Long, m: Meter) {
        val s = pendingShots.remove(tNs)
        if (s != null) {
            pair = Pair(m, s.exposureNs, s.iso, s.result)
            pairedAtFrame++
            return
        }
        pendingMeters[tNs] = m
        while (pendingMeters.size > PENDING) {
            pendingMeters.remove(pendingMeters.keys.first())
            unpaired++
        }
    }

    /** A scan starts: the lowest step the light allows, from the newest complete pair. */
    fun scanStart(): ExposureUpdate {
        scanning = true
        resetWindow()
        darkWindows = 0
        val from = steps[step]
        val p = pair
        if (starting || p == null) {
            return ExposureUpdate(false, "scan start: cap stays ${ms(from)} ms (" +
                (if (starting) "the camera's AE still runs" else "no metered frame paired with its result yet") + ")")
        }
        val need = need(p)
        var k = 0
        while (k < steps.size - 1 && need / steps[k] > START_MARGIN * isoMax) k++
        step = k
        if (step == 0) stepUpIso = -1
        if (manual) iso = clampIso(need / steps[k])
        val gainNote = if (manual) ", ISO $iso" else ""
        return ExposureUpdate(
            true,
            "scan start: cap ${ms(from)} -> ${ms(steps[k])} ms$gainNote (newest metered frame ${results - p.result} results old: " +
                "ISO ${p.iso}, ${ms(p.exposureNs)} ms, ${describe(p.meter)})",
        )
    }

    fun scanStop() {
        scanning = false
        darkWindows = 0
    }

    /**
     * One capture result: its sensor timestamp, the exposure and gain the frame used, and whether
     * the camera reported 50 Hz flicker for it.
     */
    fun onResult(tNs: Long, exposureNs: Long?, isoNow: Int?, flicker50: Boolean): ExposureUpdate? {
        results++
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
        val m = pendingMeters.remove(tNs)
        if (m != null) {
            pair = Pair(m, exposureNs, isoNow, results)
            pairedAtResult++
        } else {
            pendingShots[tNs] = Shot(exposureNs, isoNow, results)
            while (pendingShots.size > PENDING) pendingShots.remove(pendingShots.keys.first())
        }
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
        winN++
        pair?.let { p ->
            if (p.result > lastWindowPair) {
                lastWindowPair = p.result
                winNeed += need(p)
                winMean += p.meter.mean
                winP95 += p.meter.p95
            }
        }
        if (manual) gain = manualGain()
        if (winN < WINDOW) return update(log, gain)

        val medIso = winIso.sortedArray()[WINDOW / 2]
        val medExp = winExp.sortedArray()[WINDOW / 2]
        val stalled = prevWindowIso > 0 && abs(medIso - prevWindowIso) <= 0.03 * prevWindowIso
        prevWindowIso = medIso
        if (winNeed.isEmpty()) {
            resetWindow()
            return update(log, gain)
        }
        val meanLuma = winMean.average().toFloat()
        val p95 = winP95.sorted()[winP95.size / 2]
        val need = winNeed.sorted()[winNeed.size / 2]
        resetWindow()
        val dark = meanLuma < LUMA_DARK
        val exhausted = dark && (medIso >= 0.9 * isoMax || (!manual && stalled))
        darkWindows = if (exhausted && scanning) darkWindows + 1 else 0
        val ceiling = if (stepUpIso > 0) min(stepUpIso, isoMax) else isoMax
        var down = step
        while (down > 0 && need / steps[down - 1] <= DOWN_MARGIN * ceiling) down--
        val why = "(window: ISO $medIso, ${ms(medExp)} ms, mean luma ${"%.0f".format(Locale.US, meanLuma)}, " +
            "p95 ${"%.0f".format(Locale.US, p95)})"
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

    /** Counters since the last call. */
    fun takeStats() = ExposureStats(gainSends, gainMaxRatio, gainLimited, pairedAtFrame, pairedAtResult, unpaired).also {
        gainSends = 0
        gainMaxRatio = 1.0
        gainLimited = 0
        pairedAtFrame = 0
        pairedAtResult = 0
        unpaired = 0
    }

    /** exposure x gain (ns x ISO) the gain law asks for, from a pair. */
    private fun need(p: Pair) = p.exposureNs.toDouble() * p.iso * gainRatio(p.meter)

    private fun manualGain(): Boolean {
        val p = pair ?: return false
        if (++sinceGain < gainEvery) return false
        sinceGain = 0
        // A pair older than this describes a scene the camera has probably left.
        if (results - p.result > PAIR_MAX_AGE) return false
        val target = clampIso(need(p) / steps[step])
        if (abs(ln(target.toDouble() / iso)) <= ln(1 + deadBand)) return false
        var want = clampIso(iso * (target.toDouble() / iso).pow(approach))
        if (maxGainStep > 1.0) {
            val lo = clampIso(iso / maxGainStep)
            val hi = clampIso(iso * maxGainStep)
            if (want > hi || want < lo) {
                want = min(hi, max(lo, want))
                gainLimited++
            }
        }
        if (want == iso) return false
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
        winNeed.clear()
        winMean.clear()
        winP95.clear()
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
        const val GAIN_EVERY = 2
        const val INITIAL_ISO = 400
        const val START_RESULTS = 20     // MANUAL: results of the camera's AE before taking over
        const val GAIN_EXPONENT = 1.5
        const val LUMA_TARGET = 110f     // whole-frame mean, 0..255
        const val LUMA_FLOOR = 80f       // the highlight limit stops here (unclipped mean)
        const val CLIPPED = 245          // luma at and above which a sample counts as clipped
        const val MIN_UNCLIPPED = 0.2f
        const val LUMA_DARK = 70f
        const val P95_TARGET = 225f      // start of the tone curve's shoulder
        const val P95_CLIPPED_RATIO = 0.7
        const val DEAD_BAND = 0.04
        const val APPROACH = 0.5
        const val DEFAULT_GAIN_STEP = 1.25
        const val DOWN_MARGIN = 0.6
        const val START_MARGIN = 0.9
        const val PENDING = 8            // metered frames / results waiting for their other half
        const val PAIR_MAX_AGE = 15      // results

        /** The change of exposure x gain the gain law asks for (see the class comment), 0.25..4. */
        fun gainRatio(m: Meter): Double {
            if (m.unclipped < MIN_UNCLIPPED) return P95_CLIPPED_RATIO
            val mean = max(m.meanUnclipped, 1f).toDouble()
            val toMean = (LUMA_TARGET / mean).pow(GAIN_EXPONENT)
            val toP95 = if (m.p95 >= CLIPPED) P95_CLIPPED_RATIO else (P95_TARGET / max(m.p95, 1f).toDouble()).pow(GAIN_EXPONENT)
            val floor = (LUMA_FLOOR / mean).pow(GAIN_EXPONENT)
            return min(4.0, max(0.25, max(min(toMean, toP95), min(toMean, floor))))
        }

        /** Mean and 95th percentile from a 256-bin luma histogram of [n] samples (null when empty). */
        fun meterOf(hist: IntArray, n: Int): Meter? {
            if (n <= 0) return null
            var sum = 0L
            var low = 0L
            var lowN = 0
            var p95 = -1
            var acc = 0
            val at = (0.95 * n).toInt()
            for (v in 0 until 256) {
                sum += v.toLong() * hist[v]
                if (v < CLIPPED) {
                    low += v.toLong() * hist[v]
                    lowN += hist[v]
                }
                acc += hist[v]
                if (p95 < 0 && acc > at) p95 = v
            }
            return Meter(
                sum.toFloat() / n, max(p95, 0).toFloat(),
                if (lowN > 0) low.toFloat() / lowN else CLIPPED.toFloat(), lowN.toFloat() / n,
            )
        }

        fun describe(m: Meter) = String.format(
            Locale.US, "mean luma %.0f, p95 %.0f, %.0f%% clipped", m.mean, m.p95, 100 * (1 - m.unclipped),
        )

        fun ms(ns: Long) = String.format(Locale.US, "%.2f", ns / 1e6)
    }
}
