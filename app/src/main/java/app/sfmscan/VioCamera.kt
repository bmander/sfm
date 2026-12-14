package app.sfmscan

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OisSample
import android.os.Build
import android.util.Log
import android.util.Range
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/*
 * Camera settings for visual-inertial odometry, and the per-frame evidence that they took effect.
 *
 * VIO compares the camera's rotation between frames, measured from the image, with the rotation
 * the gyroscope integrates. Anything in the camera pipeline that moves the image relative to
 * the sensor body breaks that comparison, and a phone's default preview pipeline does several
 * such things, because they make video look better:
 *  - optical image stabilization (OIS) shifts the lens (or sensor) to cancel hand rotation, up
 *    to about a degree: exactly the rotation VIO needs to see;
 *  - video / preview stabilization (EIS) warps or re-crops each frame for the same purpose;
 *  - a logical multi-camera may switch to another physical lens (close focus, low light,
 *    zoom), which halves or doubles the focal length;
 *  - digital zoom and auto-framing change the crop, i.e. the focal length and principal point;
 *  - autofocus moves the lens, which changes the focal length slightly (focus breathing);
 *  - in dim light AE stretches the frame time to 1/15 s, doubling blur.
 *
 * How the settings reach the camera through CameraX 1.7 (which is built on CameraPipe): options
 * set with Camera2Interop.Extender on a use case are stored with priority ALWAYS_OVERRIDE and
 * win over every value CameraX sets itself (its 3A modes, zoom and frame rate are OPTIONAL), so
 * they are what the repeating request carries. Camera2CameraControl options are OPTIONAL too,
 * merged after CameraX's own, so they override CameraX's AF mode but would lose to an
 * Extender option for the same key; the focus lock (the one setting that changes during a
 * session) therefore goes through Camera2CameraControl and no Extender option touches AF.
 * None of this is trusted: [CameraMonitor] reads every capture result back and logs whether
 * the camera actually did what was asked (the Camera2 docs say several of these modes take a
 * few frames to switch, and the HAL is free to report a different mode than requested).
 */

private const val TAG = "sfmscan"

/** One capture request setting that is set for the whole session, and how to read it back. */
class Setting<T : Any>(
    val name: String,
    val request: CaptureRequest.Key<T>,
    val value: T,
    /** The value the capture result reports, null when it does not report one. */
    val actual: (FrameMeta) -> Any?,
    private val names: Map<Int, String>? = null,
) {
    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    fun <B> applyTo(extender: Camera2Interop.Extender<B>) {
        extender.setCaptureRequestOption(request, value)
    }

    fun matches(meta: FrameMeta): Boolean? {
        val a = actual(meta) ?: return null
        return if (a is Float && value is Float) abs(a - value) < 1e-3f else a == value
    }

    /** The requested value as space-separated numbers, for "key value..." files. */
    fun plainValue(): String = when (val v: Any = value) {
        is Range<*> -> "${v.lower} ${v.upper}"
        is Rect -> "${v.left} ${v.top} ${v.right} ${v.bottom}"
        else -> v.toString()
    }

    fun show(v: Any?): String = when {
        v == null -> "not reported"
        v is Int && names != null -> "${names[v] ?: "?"}($v)"
        else -> v.toString()
    }

    override fun toString() = "$name=${show(value)}"
}

enum class FocusLock { MANUAL, AUTO, NONE }

/** What the app asks of the camera for a session; see [VioCamera.plan]. */
class VioCameraPlan(
    val logicalId: String,
    /** Frames are streamed from this physical camera of the logical camera, or null. */
    val pinnedPhysicalId: String?,
    val settings: List<Setting<*>>,
    /** How focus is held still during a scan (applied at scan start, released at its end). */
    val focusLock: FocusLock,
    /** Human-readable decisions, logged at bind time. */
    val notes: List<String>,
)

object VioCamera {

    val OIS_NAMES = mapOf(0 to "OFF", 1 to "ON")
    val VSTAB_NAMES = mapOf(0 to "OFF", 1 to "ON", 2 to "PREVIEW_STABILIZATION")
    val OIS_DATA_NAMES = mapOf(0 to "OFF", 1 to "ON")
    val DISTORTION_NAMES = mapOf(0 to "OFF", 1 to "FAST", 2 to "HIGH_QUALITY")
    val AF_NAMES = mapOf(0 to "OFF", 1 to "AUTO", 2 to "MACRO", 3 to "CONTINUOUS_VIDEO", 4 to "CONTINUOUS_PICTURE", 5 to "EDOF")
    val AUTOFRAMING_NAMES = mapOf(0 to "OFF", 1 to "ON", 2 to "AUTO")
    val NOISE_REDUCTION_NAMES = mapOf(
        CameraMetadata.NOISE_REDUCTION_MODE_OFF to "OFF", CameraMetadata.NOISE_REDUCTION_MODE_FAST to "FAST",
        CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY to "HIGH_QUALITY", CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL to "MINIMAL",
        CameraMetadata.NOISE_REDUCTION_MODE_ZERO_SHUTTER_LAG to "ZERO_SHUTTER_LAG",
    )
    val EDGE_NAMES = mapOf(
        CameraMetadata.EDGE_MODE_OFF to "OFF", CameraMetadata.EDGE_MODE_FAST to "FAST",
        CameraMetadata.EDGE_MODE_HIGH_QUALITY to "HIGH_QUALITY", CameraMetadata.EDGE_MODE_ZERO_SHUTTER_LAG to "ZERO_SHUTTER_LAG",
    )
    // Launch-setting spellings (`--es noise_reduction X`, `--es edge X`), lower case.
    private val PROCESSING_SPELLINGS = mapOf("off" to "OFF", "fast" to "FAST", "minimal" to "MINIMAL", "hq" to "HIGH_QUALITY", "high_quality" to "HIGH_QUALITY")

    fun names(map: Map<Int, String>, values: IntArray?) =
        values?.joinToString(",", "[", "]") { map[it] ?: "$it" } ?: "not reported"

    /**
     * The physical camera to stream from: the main lens, taken to be the one with the largest
     * sensor (true of every multi-camera phone; the main camera is also what the logical camera
     * shows at zoom 1.0). Logs every physical camera so a wrong pick is visible.
     */
    fun mainPhysicalId(manager: CameraManager, logicalId: String): String? {
        val ids = try {
            manager.getCameraCharacteristics(logicalId).physicalCameraIds
        } catch (e: Exception) {
            return null
        }
        var best: String? = null
        var bestArea = -1f
        for (id in ids) {
            val c = try {
                manager.getCameraCharacteristics(id)
            } catch (e: Exception) {
                continue
            }
            val size = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            val area = if (size != null) size.width * size.height else 0f
            val hfov = if (size != null && focal != null && focal.isNotEmpty()) {
                Math.toDegrees(2 * atan(size.width / (2.0 * focal[0])))
            } else Double.NaN
            Log.i(
                TAG,
                String.format(
                    Locale.US, "physical camera %s of %s: focal %s mm, sensor %s mm, horizontal FOV %.1f deg, " +
                        "OIS modes %s", id, logicalId, focal?.joinToString(), size, hfov,
                    names(OIS_NAMES, c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)),
                ),
            )
            if (area > bestArea) {
                bestArea = area
                best = id
            }
        }
        return best
    }

    /**
     * The session's capture request settings, chosen from what the camera says it supports.
     * [pinnedId]: the physical camera streamed from (null: the logical camera decides).
     * [preferredLensId]: the lens the logical camera should stay on when it is not pinned.
     * [keepOis]: leave OIS on (for A/B recordings that test whether OIS is what hurts).
     * [undistort]: false asks for distortion correction OFF (to see which geometry the frames
     * really have, for diagnosing the lens model).
     */
    fun plan(
        manager: CameraManager, logicalId: String, pinnedId: String?, preferredLensId: String?,
        keepOis: Boolean, lockFocus: Boolean, undistort: Boolean = true,
        noiseReduction: String? = null, edge: String? = null,
    ): VioCameraPlan {
        val lc = manager.getCameraCharacteristics(logicalId)
        val sc = pinnedId?.let { runCatching { manager.getCameraCharacteristics(it) }.getOrNull() } ?: lc
        val settings = ArrayList<Setting<*>>()
        val notes = ArrayList<String>()

        // OIS. The physical camera inherits the logical request's settings (CameraX cannot set
        // per-physical-camera keys), so OFF is asked of the logical camera and checked in the
        // physical results. OFF is always a valid value: a camera without OIS lists only OFF.
        val oisModes = lc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        val streamOisModes = sc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        val oisOn = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
        val ois = if (keepOis && oisModes?.contains(oisOn) == true) oisOn else CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF
        settings += Setting("ois", CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, ois, { it.oisMode }, OIS_NAMES)
        if (keepOis) {
            notes += if (ois == oisOn) "OIS left ON on request (--ez ois true): this session is NOT VIO-grade"
            else "--ez ois true, but the camera has no OIS to leave on (modes ${names(OIS_NAMES, oisModes)})"
        }

        // Video/preview stabilization (EIS): off. It warps and re-crops every frame, and its
        // PREVIEW_STABILIZATION mode also overrides the OIS setting above. Preview is set up with
        // setPreviewStabilizationEnabled(false) as well, so CameraX's own state agrees.
        settings += Setting(
            "video_stabilization", CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
            CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF, { it.vstabMode }, VSTAB_NAMES,
        )

        // OIS position samples: requested whenever available. With OIS off they should be flat,
        // which is direct evidence it really is off; if some lens keeps OIS on regardless, they
        // are what the host needs to compensate for it (shift per sample, in pre-correction
        // active-array pixels).
        val oisData = lc.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES)
        if (oisData?.contains(CameraMetadata.STATISTICS_OIS_DATA_MODE_ON) == true) {
            settings += Setting(
                "ois_data", CaptureRequest.STATISTICS_OIS_DATA_MODE, CameraMetadata.STATISTICS_OIS_DATA_MODE_ON,
                { it.oisDataMode }, OIS_DATA_NAMES,
            )
        } else {
            notes += "no OIS position samples: available OIS data modes ${names(OIS_DATA_NAMES, oisData)}"
        }

        // Zoom 1.0: no digital zoom, and on a logical camera the zoom ratio is what selects the
        // lens, 1.0 being the main one. (A physical stream reports 1.0 in its own results and
        // shows any crop in its crop region, which is recorded.) Before API 30 the crop region
        // is the only zoom control: pin it to the whole active array.
        if (Build.VERSION.SDK_INT >= 30 && lc.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null) {
            settings += Setting("zoom_ratio", CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f, { it.zoomRatio })
        } else {
            lc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.let { a ->
                settings += Setting("crop_region", CaptureRequest.SCALER_CROP_REGION, Rect(0, 0, a.width(), a.height()), { it.crop })
            }
        }

        // Unpinned logical camera: the docs say it may switch lenses when the app changes
        // LENS_FOCAL_LENGTH or the crop; asking for the preferred lens's focal length is the
        // only standard hint towards staying on it. Only when the logical camera lists more
        // than one focal length (otherwise there is nothing to choose) and lists this one.
        if (pinnedId == null && preferredLensId != null) {
            val want = runCatching {
                manager.getCameraCharacteristics(preferredLensId).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            }.getOrNull()
            val listed = lc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            if (want != null && listed != null && listed.size > 1 && listed.any { abs(it - want) < 1e-3f }) {
                settings += Setting("focal_length", CaptureRequest.LENS_FOCAL_LENGTH, want, { it.focalMm })
            }
        }

        // Distortion correction: kept on (FAST, which by definition does not slow the frame
        // rate). It is a fixed warp that does not depend on motion, so it does not disturb VIO,
        // and it makes the frames closer to the pinhole model the tracker assumes. With it off
        // the frames carry the raw lens distortion and the crop/metadata coordinates switch to
        // the pre-correction array. Not HIGH_QUALITY: that may lower the frame rate.
        // --ez undistort false asks for OFF instead: the frames then keep the raw lens geometry,
        // for which the factory intrinsics and distortion coefficients are the model (see
        // MainActivity.chooseIntrinsics). A camera without the key does no correction at all.
        val distortion = lc.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)
        if (!undistort) {
            if (distortion?.contains(CameraMetadata.DISTORTION_CORRECTION_MODE_OFF) == true) {
                settings += Setting(
                    "distortion_correction", CaptureRequest.DISTORTION_CORRECTION_MODE,
                    CameraMetadata.DISTORTION_CORRECTION_MODE_OFF, { it.distortionMode }, DISTORTION_NAMES,
                )
                notes += "distortion correction OFF on request (--ez undistort false): frames keep the raw lens distortion"
            } else {
                notes += "--ez undistort false, but the camera lists distortion correction modes ${names(DISTORTION_NAMES, distortion)}" +
                    (if (distortion == null) " (none: it does no correction, frames are raw anyway)" else "; left at the default")
            }
        } else if (distortion?.contains(CameraMetadata.DISTORTION_CORRECTION_MODE_FAST) == true) {
            settings += Setting(
                "distortion_correction", CaptureRequest.DISTORTION_CORRECTION_MODE,
                CameraMetadata.DISTORTION_CORRECTION_MODE_FAST, { it.distortionMode }, DISTORTION_NAMES,
            )
        } else {
            notes += "distortion correction left at the default: available modes ${names(DISTORTION_NAMES, distortion)}"
        }

        // Frame rate: 30 fps fixed if possible, so dim light raises the gain instead of
        // stretching exposure (and frame time) towards 1/15 s; that keeps blur and the
        // rolling-shutter smear per frame bounded and the frame spacing even. Otherwise the
        // supported range topping out at 30 with the highest floor.
        val ranges = lc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
        val fps = ranges?.filter { it.upper == 30 }?.maxByOrNull { it.lower }
        if (fps != null) {
            settings += Setting("ae_target_fps", CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps, { it.fps })
            if (fps.lower != 30) notes += "no fixed 30 fps range; using $fps (available ${ranges.joinToString()})"
        } else {
            notes += "no frame-rate range ending at 30 fps (available ${ranges?.joinToString()}); left at the default"
        }

        // Auto-framing (API 34) pans and zooms the crop to follow people: off where it exists.
        if (Build.VERSION.SDK_INT >= 34 && lc.get(CameraCharacteristics.CONTROL_AUTOFRAMING_AVAILABLE) == true) {
            settings += Setting(
                "autoframing", CaptureRequest.CONTROL_AUTOFRAMING, CameraMetadata.CONTROL_AUTOFRAMING_OFF,
                { it.autoframing }, AUTOFRAMING_NAMES,
            )
        }

        // Focus: continuous AF while framing (a usable preview), held still from the start of a
        // scan to its end so the focal length cannot breathe under the tracker. Manual focus at
        // the distance the AF had reached is deterministic and its value can be checked in the
        // results; it needs MANUAL_SENSOR and a focusable lens. AF_MODE_AUTO without a trigger
        // is the fallback: the docs say the lens does not move in AUTO until triggered. The
        // cost: depth of field at the 640x480 tracking resolution is roughly +-8 cm at 40 cm for
        // a 7 mm f/1.7 lens, so a scan that moves much closer or farther than where it started
        // goes soft. `--ez lockfocus false` keeps continuous AF (focus distance is recorded per
        // frame either way).
        val afModes = lc.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
        val minFocus = lc.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val manualSensor = lc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
        val focusLock = when {
            !lockFocus -> FocusLock.NONE
            minFocus <= 0f -> FocusLock.NONE  // fixed focus: nothing moves
            manualSensor && afModes?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true -> FocusLock.MANUAL
            afModes?.contains(CameraMetadata.CONTROL_AF_MODE_AUTO) == true -> FocusLock.AUTO
            else -> FocusLock.NONE
        }
        notes += "focus during scans: " + when (focusLock) {
            FocusLock.MANUAL -> "held at the AF distance reached when the scan starts (AF off, manual distance)"
            FocusLock.AUTO -> "held by switching to AF_MODE_AUTO without a trigger (no manual focus control)"
            FocusLock.NONE -> if (!lockFocus) "continuous AF (--ez lockfocus false)" else "not locked (fixed focus or no AF control)"
        }

        // Noise reduction and edge enhancement: the template defaults unless asked otherwise
        // (`--es noise_reduction off|minimal|fast|hq`, `--es edge off|fast|hq`; "default" or
        // absent: neither key is set, as before). With the exposure capped, the gain runs to
        // ISO 3000-6000 in dim rooms and the default denoiser visibly smears fine texture; these
        // settings let a recording compare. A mode the camera does not list is refused (warning,
        // left at the default); what each frame actually used is recorded either way (frame_meta
        // noise_reduction_mode, edge_mode).
        processingSetting(
            "noise_reduction", noiseReduction, CaptureRequest.NOISE_REDUCTION_MODE, NOISE_REDUCTION_NAMES,
            lc.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES), { it.noiseReductionMode },
        )?.let { (s, note) -> s?.let { settings += it }; notes += note }
        processingSetting(
            "edge", edge, CaptureRequest.EDGE_MODE, EDGE_NAMES,
            lc.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES), { it.edgeMode },
        )?.let { (s, note) -> s?.let { settings += it }; notes += note }

        // Deliberately left at the template defaults, which do not move the image geometrically:
        // AE/AWB (brightness and colour only; manual exposure would cut blur further but makes
        // the preview unusable across lighting; see Exposure.kt for the optional cap),
        // antibanding, scene mode. Physical streams cannot be given per-camera
        // settings through CameraX; the logical request's values apply to them.
        if (streamOisModes != null && pinnedId != null) {
            notes += "pinned physical camera $pinnedId OIS modes ${names(OIS_NAMES, streamOisModes)}"
        }
        return VioCameraPlan(logicalId, pinnedId, settings, focusLock, notes)
    }

    /**
     * A processing-mode setting asked for at launch ([asked], e.g. "off"), or null when left at
     * the default ([asked] null or "default"). Otherwise the setting (null when refused) and a
     * note; a refusal is also logged as a warning.
     */
    private fun processingSetting(
        name: String, asked: String?, key: CaptureRequest.Key<Int>, modeNames: Map<Int, String>,
        available: IntArray?, actual: (FrameMeta) -> Any?,
    ): Pair<Setting<Int>?, String>? {
        val a = asked?.lowercase(Locale.US)
        if (a == null || a == "" || a == "default") return null
        val wantName = PROCESSING_SPELLINGS[a]
        val mode = modeNames.entries.firstOrNull { it.value == wantName }?.key
        val refusal = when {
            mode == null -> "--es $name $asked is not one of ${PROCESSING_SPELLINGS.keys.filter { k -> modeNames.containsValue(PROCESSING_SPELLINGS[k]) }.joinToString("|")}|default"
            available?.contains(mode) != true -> "--es $name $asked: the camera lists ${names(modeNames, available)}"
            else -> null
        }
        if (refusal != null) {
            val note = "$refusal; $name left at the default"
            Log.w(TAG, "camera settings: $note")
            return Pair(null, note)
        }
        return Pair(Setting(name, key, mode!!, actual, modeNames), "$name ${modeNames[mode]} on request (--es $name $asked)")
    }

    /** A camera's static facts as "key value..." lines; [prefix] goes before every key. */
    fun describeCamera(manager: CameraManager, id: String, prefix: String = ""): String {
        val c = try {
            manager.getCameraCharacteristics(id)
        } catch (e: Exception) {
            return "${prefix}error ${e.message}\n"
        }
        val sb = StringBuilder()
        fun line(key: String, value: Any?) {
            if (value != null) sb.append(prefix).append(key).append(' ').append(value).append('\n')
        }
        fun rect(r: Rect?) = r?.let { "${it.left} ${it.top} ${it.right} ${it.bottom}" }
        fun ints(a: IntArray?) = a?.joinToString(" ")
        fun floats(a: FloatArray?) = a?.joinToString(" ")
        line("camera_id", id)
        line("hardware_level", c.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL))
        line("capabilities", ints(c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)))
        line("timestamp_source", c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)?.let {
            if (it == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME) "REALTIME" else "UNKNOWN"
        })
        line("sensor_orientation", c.get(CameraCharacteristics.SENSOR_ORIENTATION))
        line("pixel_array_size", c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let { "${it.width} ${it.height}" })
        line("active_array", rect(c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)))
        line("pre_correction_active_array", rect(c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)))
        line("physical_size_mm", c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.let { "${it.width} ${it.height}" })
        line("focal_lengths_mm", floats(c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)))
        line("apertures", floats(c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)))
        line("minimum_focus_distance_diopters", c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE))
        line("hyperfocal_distance_diopters", c.get(CameraCharacteristics.LENS_INFO_HYPERFOCAL_DISTANCE))
        line("focus_distance_calibration", c.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)?.let {
            when (it) { 0 -> "UNCALIBRATED"; 1 -> "APPROXIMATE"; 2 -> "CALIBRATED"; else -> "$it" }
        })
        line("available_ois_modes", ints(c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)))
        line("available_video_stabilization_modes", ints(c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)))
        line("available_ois_data_modes", ints(c.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES)))
        line("available_distortion_correction_modes", ints(c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)))
        line("available_af_modes", ints(c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)))
        line("available_noise_reduction_modes", ints(c.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)) ?: "not_reported")
        line("available_edge_modes", ints(c.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)) ?: "not_reported")
        line("available_fps_ranges", c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.joinToString(" ") { "${it.lower}-${it.upper}" })
        if (Build.VERSION.SDK_INT >= 30) {
            line("zoom_ratio_range", c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.let { "${it.lower} ${it.upper}" })
        }
        // [f_x, f_y, c_x, c_y, s] in pre-correction active array pixels (Camera2 docs).
        line("lens_intrinsic_calibration", floats(c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)))
        // Brown-Conrady [k1, k2, k3, p1, p2] about (c_x, c_y), in the same coordinates.
        line("lens_distortion", floats(c.get(CameraCharacteristics.LENS_DISTORTION)))
        line("lens_pose_reference", c.get(CameraCharacteristics.LENS_POSE_REFERENCE)?.let {
            when (it) { 0 -> "PRIMARY_CAMERA"; 1 -> "GYROSCOPE"; 2 -> "UNDEFINED"; 3 -> "AUTOMOTIVE"; else -> "$it" }
        } ?: "not_reported")
        line("lens_pose_translation", floats(c.get(CameraCharacteristics.LENS_POSE_TRANSLATION)))
        line("lens_pose_rotation", floats(c.get(CameraCharacteristics.LENS_POSE_ROTATION)))  // quaternion x y z w
        line("physical_camera_ids", c.physicalCameraIds.takeIf { it.isNotEmpty() }?.joinToString(" "))
        // Exposure and gain (see Exposure.kt): what a capped exposure can be traded against.
        line("sensitivity_range", c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.let { "${it.lower} ${it.upper}" })
        line("max_analog_sensitivity", c.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY))
        line("exposure_time_range_ns", c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let { "${it.lower} ${it.upper}" })
        line("max_frame_duration_ns", c.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION))
        line("available_ae_modes", ints(c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES)))
        line("available_ae_antibanding_modes", ints(c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES)))
        line("available_scene_modes", ints(c.get(CameraCharacteristics.CONTROL_AVAILABLE_SCENE_MODES)))
        line(
            "available_ae_priority_modes",
            if (Build.VERSION.SDK_INT >= 36) ints(c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_PRIORITY_MODES)) ?: "not_reported"
            else "api_${Build.VERSION.SDK_INT}",
        )
        return sb.toString()
    }
}

/**
 * The metadata of one capture, from its capture result. Unpinned: the logical result. Pinned to
 * a physical camera: the logical result describes whichever lens the logical camera considers
 * active (on the Pixel it reports the ultrawide while the stream comes from the main lens), so
 * everything that belongs to the sensor or lens producing the frames (exposure, ISO, frame
 * duration, skew, focal length, aperture, focus, lens state, OIS samples, crop) is taken from
 * the physical result ONLY and is null when that lacks it. Request-level controls the physical
 * camera inherits from the logical request (OIS / OIS-data / AF / stabilization / distortion
 * modes, zoom, fps range, auto-framing) fall back to the logical result. Camera callback thread.
 */
class FrameMeta(
    val tNs: Long,
    val exposureNs: Long?,
    val iso: Int?,
    val frameDurationNs: Long?,
    val skewNs: Long?,
    val focalMm: Float?,
    val aperture: Float?,
    val focusDiopters: Float?,
    val lensState: Int?,
    val afMode: Int?,
    val afState: Int?,
    val oisMode: Int?,
    val oisDataMode: Int?,
    val ois: Array<OisSample>?,
    val vstabMode: Int?,
    val distortionMode: Int?,
    val zoomRatio: Float?,
    val crop: Rect?,
    val fps: Range<Int>?,
    val activePhysicalId: String?,
    val metaCameraId: String?,
    val autoframing: Int?,
    // Per-capture lens calibration, when the result carries it: [fx fy cx cy s] (pre-correction
    // active-array pixels), [k1 k2 k3 p1 p2], and the lens position (m, see LENS_POSE_REFERENCE).
    // The docs allow these to change per capture, e.g. with focus (they are result keys too).
    val intrinsics: FloatArray? = null,
    val distortion: FloatArray? = null,
    val poseTranslation: FloatArray? = null,
    // Exposure control (see Exposure.kt): the exposure time the request asked for when the app
    // held it (AE off, or AE exposure-time priority), else null; the AE mode and AE priority mode
    // the result reports; the camera's flicker reading (0 none, 1 50 Hz, 2 60 Hz).
    val exposureCapNs: Long? = null,
    val aeMode: Int? = null,
    val aePriorityMode: Int? = null,
    val sceneFlicker: Int? = null,
    // Image processing the result reports (0 off, 1 fast, 2 high quality, 3 minimal / for edge
    // zero shutter lag, 4 zero shutter lag): what the frame went through, asked for or not.
    val noiseReductionMode: Int? = null,
    val edgeMode: Int? = null,
) {
    fun csvRow(sb: StringBuilder) {
        fun f(v: Any?) {
            sb.append(',')
            if (v != null) sb.append(v)
        }
        sb.append(tNs)
        f(exposureNs); f(iso); f(frameDurationNs); f(skewNs); f(focalMm); f(aperture); f(focusDiopters)
        f(lensState); f(afMode); f(afState); f(oisMode); f(oisDataMode); f(ois?.size); f(vstabMode)
        f(distortionMode); f(zoomRatio); f(crop?.left); f(crop?.top); f(crop?.right); f(crop?.bottom)
        f(fps?.lower); f(fps?.upper); f(activePhysicalId); f(metaCameraId); f(autoframing)
        for (i in 0 until 5) f(intrinsics?.getOrNull(i))
        for (i in 0 until 5) f(distortion?.getOrNull(i))
        for (i in 0 until 3) f(poseTranslation?.getOrNull(i))
        f(exposureCapNs); f(aeMode); f(aePriorityMode); f(sceneFlicker)
        f(noiseReductionMode); f(edgeMode)
        sb.append('\n')
    }

    companion object {
        const val CSV_HEADER = "#timestamp_ns,exposure_ns,iso,frame_duration_ns,rolling_shutter_skew_ns," +
            "focal_length_mm,aperture,focus_distance_diopters,lens_state,af_mode,af_state,ois_mode," +
            "ois_data_mode,ois_samples,video_stabilization_mode,distortion_correction_mode,zoom_ratio," +
            "crop_left,crop_top,crop_right,crop_bottom,fps_min,fps_max,active_physical_id," +
            "metadata_camera_id,autoframing," +
            // Appended later (existing readers index the columns above): per-capture lens calibration.
            "lens_intrinsic_fx,lens_intrinsic_fy,lens_intrinsic_cx,lens_intrinsic_cy,lens_intrinsic_s," +
            "lens_distortion_k1,lens_distortion_k2,lens_distortion_k3,lens_distortion_p1,lens_distortion_p2," +
            "lens_pose_tx,lens_pose_ty,lens_pose_tz," +
            // Appended later: exposure control.
            "exposure_cap_ns,ae_mode,ae_priority_mode,scene_flicker," +
            // Appended later: image processing.
            "noise_reduction_mode,edge_mode"

        /** Timestamp-only row for a recorded frame whose capture result never arrived. */
        fun missingRow(tNs: Long, sb: StringBuilder) {
            sb.append(tNs)
            repeat(CSV_HEADER.count { it == ',' }) { sb.append(',') }
            sb.append('\n')
        }

        fun from(result: TotalCaptureResult, logicalId: String?, physicalId: String?): FrameMeta? {
            val t = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return null
            val phys: CaptureResult? = if (physicalId == null) null else try {
                if (Build.VERSION.SDK_INT >= 31) {
                    result.physicalCameraTotalResults[physicalId]
                } else {
                    @Suppress("DEPRECATION")
                    result.physicalCameraResults[physicalId]
                }
            } catch (e: Exception) {
                null
            }
            // Request-level controls: physical first, else the logical echo of the same request.
            fun <T> pick(k: CaptureResult.Key<T>): T? = phys?.get(k) ?: result.get(k)
            // The frame's own sensor and lens: never another lens's values.
            fun <T> lens(k: CaptureResult.Key<T>): T? = if (physicalId != null) phys?.get(k) else result.get(k)
            return FrameMeta(
                tNs = t,
                exposureNs = lens(CaptureResult.SENSOR_EXPOSURE_TIME),
                iso = lens(CaptureResult.SENSOR_SENSITIVITY),
                frameDurationNs = lens(CaptureResult.SENSOR_FRAME_DURATION),
                skewNs = lens(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW),
                focalMm = lens(CaptureResult.LENS_FOCAL_LENGTH),
                aperture = lens(CaptureResult.LENS_APERTURE),
                focusDiopters = lens(CaptureResult.LENS_FOCUS_DISTANCE),
                lensState = lens(CaptureResult.LENS_STATE),
                afMode = pick(CaptureResult.CONTROL_AF_MODE),
                afState = pick(CaptureResult.CONTROL_AF_STATE),
                oisMode = pick(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE),
                oisDataMode = pick(CaptureResult.STATISTICS_OIS_DATA_MODE),
                ois = lens(CaptureResult.STATISTICS_OIS_SAMPLES),
                vstabMode = pick(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE),
                distortionMode = pick(CaptureResult.DISTORTION_CORRECTION_MODE),
                zoomRatio = if (Build.VERSION.SDK_INT >= 30) pick(CaptureResult.CONTROL_ZOOM_RATIO) else null,
                crop = lens(CaptureResult.SCALER_CROP_REGION),
                fps = pick(CaptureResult.CONTROL_AE_TARGET_FPS_RANGE),
                activePhysicalId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID),
                metaCameraId = if (phys != null) physicalId else logicalId,
                autoframing = if (Build.VERSION.SDK_INT >= 34) pick(CaptureResult.CONTROL_AUTOFRAMING) else null,
                // The lens's own calibration: physical-only when pinned, like the focal length.
                intrinsics = lens(CaptureResult.LENS_INTRINSIC_CALIBRATION),
                distortion = lens(CaptureResult.LENS_DISTORTION),
                poseTranslation = lens(CaptureResult.LENS_POSE_TRANSLATION),
                exposureCapNs = heldExposure(result),
                aeMode = pick(CaptureResult.CONTROL_AE_MODE),
                aePriorityMode = if (Build.VERSION.SDK_INT >= 36) pick(CaptureResult.CONTROL_AE_PRIORITY_MODE) else null,
                sceneFlicker = pick(CaptureResult.STATISTICS_SCENE_FLICKER),
                noiseReductionMode = pick(CaptureResult.NOISE_REDUCTION_MODE),
                edgeMode = pick(CaptureResult.EDGE_MODE),
            )
        }

        /** The exposure time the app held in this capture's request (AE off or exposure-time priority), else null. */
        private fun heldExposure(result: TotalCaptureResult): Long? {
            val req = result.request
            val held = req.get(CaptureRequest.CONTROL_AE_MODE) == CaptureRequest.CONTROL_AE_MODE_OFF ||
                (Build.VERSION.SDK_INT >= 36 &&
                    req.get(CaptureRequest.CONTROL_AE_PRIORITY_MODE) == CaptureRequest.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY)
            return if (held) req.get(CaptureRequest.SENSOR_EXPOSURE_TIME) else null
        }
    }
}

/**
 * Reads every capture result back against the plan. Per binding: after a warm-up (the docs say
 * mode switches take a few frames), one line saying which settings the results confirm, and a
 * warning the first time any setting is reported different from what was asked. Per scan: a
 * summary of what the camera actually did while scanning, including the OIS shift range (flat
 * if OIS is really off). Results arrive on a camera thread, the scan calls on the UI thread.
 */
class CameraMonitor {
    private val lock = Any()
    private var settings: List<Setting<*>> = emptyList()
    private var results = 0
    private var checked = IntArray(0)
    private var mismatched = IntArray(0)
    private var lastSeen = arrayOfNulls<Any>(0)
    private var warned = BooleanArray(0)
    private var reported = false
    private var focusExpectMode: Int? = null
    private var focusConfirmed = false
    private var scan: ScanStats? = null
    private var lensCal = LensCalStats(null, null, null)

    /**
     * The stream camera's static calibration (CameraCharacteristics), against which the
     * per-capture values are compared; restarts that comparison. Per binding.
     */
    fun setStaticLens(intrinsics: FloatArray?, distortion: FloatArray?, pose: FloatArray?) = synchronized(lock) {
        lensCal = LensCalStats(intrinsics, distortion, pose)
    }

    /** See [LensCalStats.summary]; once per scan. */
    fun lensCalibrationSummary(): String = synchronized(lock) { lensCal.summary() }

    fun reset(newSettings: List<Setting<*>>) = synchronized(lock) {
        settings = newSettings
        results = 0
        checked = IntArray(newSettings.size)
        mismatched = IntArray(newSettings.size)
        lastSeen = arrayOfNulls(newSettings.size)
        warned = BooleanArray(newSettings.size)
        reported = false
    }

    fun add(m: FrameMeta) {
        var log: String? = null
        var focusLog: String? = null
        val warnings = ArrayList<String>()
        synchronized(lock) {
            results++
            val warm = results > WARMUP
            for ((i, s) in settings.withIndex()) {
                val ok = s.matches(m) ?: continue
                lastSeen[i] = s.actual(m)
                if (!warm) continue
                checked[i]++
                if (!ok) {
                    mismatched[i]++
                    if (!warned[i]) {
                        warned[i] = true
                        warnings += "camera ignores a setting: requested ${s.name} ${s.show(s.value)}, capture result reports ${s.show(s.actual(m))}"
                    }
                }
            }
            if (!reported && results >= WARMUP + CONFIRM_AFTER) {
                reported = true
                log = "capture results check (${results - WARMUP} results after a $WARMUP-result warm-up): " +
                    settings.withIndex().joinToString("; ") { (i, s) ->
                        when {
                            checked[i] == 0 -> "${s.name} ${s.show(s.value)} NOT REPORTED (cannot verify)"
                            mismatched[i] == 0 -> "${s.name} ${s.show(s.value)} ok"
                            else -> "${s.name} requested ${s.show(s.value)} MISMATCH in ${mismatched[i]}/${checked[i]}, last ${s.show(lastSeen[i])}"
                        }
                    }
            }
            val fm = focusExpectMode
            if (fm != null && !focusConfirmed && m.afMode == fm) {
                focusConfirmed = true
                focusLog = String.format(
                    Locale.US, "focus lock confirmed by capture results: AF mode %s, focus distance %s dpt, lens %s",
                    VioCamera.AF_NAMES[fm], m.focusDiopters, lensStateName(m.lensState),
                )
            }
            scan?.add(m, settings)
            lensCal.add(m)
        }
        for (w in warnings) Log.w(TAG, w)
        log?.let { Log.i(TAG, it) }
        focusLog?.let { Log.i(TAG, it) }
    }

    /** Starts the per-scan statistics; [focusMode] is the AF mode the focus lock asks for, if any. */
    fun beginScan(focusMode: Int?) = synchronized(lock) {
        scan = ScanStats(settings.size)
        focusExpectMode = focusMode
        focusConfirmed = false
    }

    /** Ends the scan; returns its summary. [focalPx] converts OIS shifts into degrees. */
    fun endScan(focalPx: Float?): String? = synchronized(lock) {
        val s = scan ?: return null
        scan = null
        val fm = focusExpectMode
        focusExpectMode = null
        s.summary(settings, focalPx, fm)
    }

    private class ScanStats(n: Int) {
        var count = 0
        val physical = LinkedHashMap<String, Int>()
        val ois = LinkedHashMap<Int?, Int>()
        val vstab = LinkedHashMap<Int?, Int>()
        val distortion = LinkedHashMap<Int?, Int>()
        val af = LinkedHashMap<Int?, Int>()
        val crops = LinkedHashSet<Rect?>()
        val zoom = MinMax()
        val focal = MinMax()
        val focus = MinMax()
        val exposureMs = MinMax()
        val iso = MinMax()
        val frameMs = MinMax()
        val skewMs = MinMax()
        var lensMoving = 0
        var oisResults = 0
        var oisSamples = 0
        val oisX = MinMax()
        val oisY = MinMax()
        var oisSq = 0.0
        val mismatch = IntArray(n)

        fun add(m: FrameMeta, settings: List<Setting<*>>) {
            count++
            (m.activePhysicalId ?: "-").let { physical[it] = (physical[it] ?: 0) + 1 }
            ois[m.oisMode] = (ois[m.oisMode] ?: 0) + 1
            vstab[m.vstabMode] = (vstab[m.vstabMode] ?: 0) + 1
            distortion[m.distortionMode] = (distortion[m.distortionMode] ?: 0) + 1
            af[m.afMode] = (af[m.afMode] ?: 0) + 1
            if (crops.size < 8) crops += m.crop
            m.zoomRatio?.let { zoom.add(it.toDouble()) }
            m.focalMm?.let { focal.add(it.toDouble()) }
            m.focusDiopters?.let { focus.add(it.toDouble()) }
            m.exposureNs?.let { exposureMs.add(it / 1e6) }
            m.iso?.let { iso.add(it.toDouble()) }
            m.frameDurationNs?.let { frameMs.add(it / 1e6) }
            m.skewNs?.let { skewMs.add(it / 1e6) }
            if (m.lensState == CameraMetadata.LENS_STATE_MOVING) lensMoving++
            m.ois?.let { samples ->
                oisResults++
                for (o in samples) {
                    oisSamples++
                    oisX.add(o.xshift.toDouble())
                    oisY.add(o.yshift.toDouble())
                    oisSq += o.xshift * o.xshift + o.yshift * o.yshift
                }
            }
            for ((i, s) in settings.withIndex()) if (s.matches(m) == false) mismatch[i]++
        }

        fun summary(settings: List<Setting<*>>, focalPx: Float?, focusMode: Int?): String {
            fun <K> hist(h: Map<K, Int>, names: Map<Int, String>?) = h.entries.joinToString(" ") { (k, v) ->
                val name = if (k == null) "n/a" else if (k is Int && names != null) names[k] ?: "$k" else "$k"
                "$name:$v"
            }
            val sb = StringBuilder("scan camera summary: $count capture results; ")
            sb.append("active physical id ").append(hist(physical, null))
            sb.append("; OIS mode ").append(hist(ois, VioCamera.OIS_NAMES))
            sb.append("; video stabilization ").append(hist(vstab, VioCamera.VSTAB_NAMES))
            sb.append("; distortion correction ").append(hist(distortion, VioCamera.DISTORTION_NAMES))
            sb.append("; AF mode ").append(hist(af, VioCamera.AF_NAMES))
            if (focusMode != null) sb.append(" (lock asked for ${VioCamera.AF_NAMES[focusMode]})")
            sb.append("; focus distance ").append(focus.range("%.3f", "dpt"))
            sb.append(", lens moving in ").append(lensMoving).append(" results")
            sb.append("; focal ").append(focal.range("%.3f", "mm"))
            sb.append("; zoom ").append(zoom.range("%.3f", ""))
            sb.append("; crop ").append(crops.joinToString(" ") { it?.toShortString() ?: "n/a" })
            sb.append("; exposure ").append(exposureMs.range("%.1f", "ms"))
            sb.append("; ISO ").append(iso.range("%.0f", ""))
            sb.append("; frame duration ").append(frameMs.range("%.1f", "ms"))
            sb.append("; rolling shutter skew ").append(skewMs.range("%.1f", "ms"))
            if (oisResults == 0) {
                sb.append("; no OIS samples")
            } else {
                val rms = sqrt(oisSq / max(oisSamples, 1))
                sb.append(String.format(Locale.US, "; OIS samples %d in %d results, x %s, y %s, rms %.2f px",
                    oisSamples, oisResults, oisX.range("%.2f", "px"), oisY.range("%.2f", "px"), rms))
                if (focalPx != null && focalPx > 0) {
                    // Shifts are in pre-correction active-array pixels; focalPx is in active-array
                    // pixels, the same scale to within the distortion margin.
                    val peak = max(max(abs(oisX.min), abs(oisX.max)), max(abs(oisY.min), abs(oisY.max)))
                    sb.append(String.format(Locale.US, " (peak %.2f deg, rms %.2f deg of rotation)",
                        Math.toDegrees(atan(peak / focalPx)), Math.toDegrees(atan(rms / focalPx))))
                }
            }
            val bad = settings.withIndex().filter { (i, _) -> mismatch[i] > 0 }
            sb.append(if (bad.isEmpty()) "; all requested settings matched" else
                "; MISMATCHES: " + bad.joinToString(" ") { (i, s) -> "${s.name}:${mismatch[i]}" })
            return sb.toString()
        }
    }

    /**
     * Whether the capture results' per-frame lens calibration differs from the static
     * characteristics, and whether the reported fx follows the focus distance. Over every result
     * since the camera was bound, so that the focus hunting before a scan (the focus is locked
     * during one) is included. The thin-lens prediction for focusing at D diopters is
     * f_eff = f (1 + f D), i.e. a slope of f (in metres) per diopter, relative.
     */
    private class LensCalStats(val cal: FloatArray?, val dist: FloatArray?, val pose: FloatArray?) {
        var results = 0
        var withCal = 0
        var withDist = 0
        var withPose = 0
        val calRange = Array(4) { MinMax() }
        var calDiff = 0.0
        var distDiff = 0.0
        var poseDiff = 0.0
        val focus = MinMax()
        var focalMm = 0.0
        // Least squares of fx on focus distance.
        var n = 0
        var sx = 0.0
        var sy = 0.0
        var sxx = 0.0
        var sxy = 0.0

        fun maxDiff(a: FloatArray, b: FloatArray?): Double {
            if (b == null) return Double.NaN
            var d = 0.0
            for (i in 0 until min(a.size, b.size)) d = max(d, abs((a[i] - b[i]).toDouble()))
            return d
        }

        fun add(m: FrameMeta) {
            results++
            m.focalMm?.let { focalMm = it.toDouble() }
            m.intrinsics?.let { c ->
                withCal++
                for (i in 0 until min(4, c.size)) calRange[i].add(c[i].toDouble())
                calDiff = max(calDiff, maxDiff(c, cal).let { if (it.isNaN()) 0.0 else it })
                val d = m.focusDiopters
                if (d != null && c.isNotEmpty()) {
                    focus.add(d.toDouble())
                    n++; sx += d; sy += c[0]; sxx += d.toDouble() * d; sxy += d.toDouble() * c[0]
                }
            }
            m.distortion?.let { withDist++; distDiff = max(distDiff, maxDiff(it, dist).let { v -> if (v.isNaN()) 0.0 else v }) }
            m.poseTranslation?.let { withPose++; poseDiff = max(poseDiff, maxDiff(it, pose).let { v -> if (v.isNaN()) 0.0 else v }) }
        }

        fun summary(): String = buildString {
            append("per-frame lens calibration ($results results since bind): ")
            if (withCal == 0) {
                append("no intrinsics in the capture results")
            } else {
                append(String.format(Locale.US, "intrinsics in %d, fx %s fy %s cx %s cy %s, ", withCal,
                    calRange[0].range("%.2f", ""), calRange[1].range("%.2f", ""), calRange[2].range("%.2f", ""), calRange[3].range("%.2f", "")))
                append(if (cal == null) "no static calibration to compare" else String.format(Locale.US, "max |diff| from static %.3f px", calDiff))
            }
            append("; distortion ")
            append(if (withDist == 0) "not reported" else if (dist == null) "in $withDist, no static" else String.format(Locale.US, "in %d, max |diff| from static %.2e", withDist, distDiff))
            append("; pose translation ")
            append(if (withPose == 0) "not reported" else if (pose == null) "in $withPose, no static" else String.format(Locale.US, "in %d, max |diff| from static %.2e m", withPose, poseDiff))
            if (n > 0) {
                val spread = focus.max - focus.min
                val den = n * sxx - sx * sx
                if (spread < 0.05 || den <= 0) {
                    append(String.format(Locale.US, "; fx vs focus: focus did not vary (%s), cannot tell", focus.range("%.2f", "dpt")))
                } else {
                    val slope = (n * sxy - sx * sy) / den
                    val meanFx = sy / n
                    append(String.format(Locale.US, "; fx vs focus over %d results at %s: %+.3f px/dpt (%+.3f%%/dpt)", n, focus.range("%.2f", "dpt"), slope, 100 * slope / meanFx))
                    if (focalMm > 0) append(String.format(Locale.US, "; thin lens f(1+fD) predicts %+.3f%%/dpt for %.2f mm", focalMm / 10, focalMm))
                }
            }
        }
    }

    private class MinMax {
        var min = Double.POSITIVE_INFINITY
        var max = Double.NEGATIVE_INFINITY
        fun add(v: Double) {
            min = min(min, v)
            max = max(max, v)
        }
        fun range(fmt: String, unit: String) = if (min > max) "n/a" else
            String.format(Locale.US, "$fmt..$fmt", min, max) + if (unit.isEmpty()) "" else " $unit"
    }

    private companion object {
        const val WARMUP = 10
        const val CONFIRM_AFTER = 30

        fun lensStateName(s: Int?) = when (s) {
            CameraMetadata.LENS_STATE_STATIONARY -> "STATIONARY"
            CameraMetadata.LENS_STATE_MOVING -> "MOVING"
            else -> "n/a"
        }
    }
}

/** Recent frame metadata by sensor timestamp. Written by the camera callback, read anywhere. */
class MetaRing(size: Int) {
    private val items = arrayOfNulls<FrameMeta>(size)
    private var next = 0

    @Synchronized fun add(m: FrameMeta) {
        items[next] = m
        next = (next + 1) % items.size
    }

    @Synchronized fun find(tNs: Long): FrameMeta? = items.firstOrNull { it?.tNs == tNs }
}
