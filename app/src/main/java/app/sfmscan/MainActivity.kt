package app.sfmscan

import android.Manifest
import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import java.io.File
import java.nio.ByteBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.concurrent.thread
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.sqrt

/**
 * One screen. Top: the camera with the tracked features drawn over it. Bottom: the 3D model
 * building up. Record starts a scan, stop ends it and gives the model the whole screen.
 */
@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
class MainActivity : ComponentActivity() {

    private enum class Mode { IDLE, SCANNING, DONE }

    private var mode = Mode.IDLE
    private lateinit var previewBox: FrameLayout
    private lateinit var previewView: PreviewView
    private lateinit var overlay: TrackOverlay
    private lateinit var cloud: CloudView
    private lateinit var status: TextView
    private lateinit var hint: TextView
    private lateinit var recordButton: RecordButton
    private lateinit var doneBar: LinearLayout
    private lateinit var savePill: TextView
    private lateinit var sharePill: TextView
    // The capture bundle, built when a recorded scan stops (CaptureBundle): its progress, then the zip.
    private lateinit var bundlePanel: LinearLayout
    private lateinit var bundleLabel: TextView
    private lateinit var bundleBar: ProgressBar
    private var building = false
    private var bundleZip: File? = null
    private lateinit var recIndicator: TextView
    private lateinit var scaleBar: ScaleBar
    private lateinit var imu: ImuCapture
    private var resumed = false

    // Every scan is recorded as a dataset (see DatasetRecorder), the capture that `sfm_host export`
    // turns into a bundle; `--ez capture false` turns that off.
    private val capture by lazy { intent.getBooleanExtra("capture", true) }
    // The camera streams VIDEO_SCALE times the tracker's 640x480 (`--ei video_scale N`, 1 to 3;
    // default 2, 1280x960). The tracker sees each frame shrunk back to 640x480 (block means: the
    // same view), and the recording keeps the full frames as video.mp4 for the bundle, at
    // `--ef video_mbps X` (default about 0.12 bits a pixel at 30 frames a second).
    private val videoScale by lazy { intent.getIntExtra("video_scale", 2).coerceIn(1, 3) }
    private val videoMbps by lazy { intent.getFloatExtra("video_mbps", 0f) }
    private var trackBuf: ByteBuffer? = null  // the shrunk NV21 frame, camera thread only
    private var videoStarted = false
    private val replayMode by lazy { intent.hasExtra("replay") }
    // Development switches for A/B recordings (see VioCamera): `--ez ois true` leaves optical
    // stabilization on; `--ez lockfocus false` keeps continuous AF during scans; `--es lens ID`
    // streams from that physical camera, `--es lens logical` lets the logical camera choose.
    private val keepOis by lazy { intent.getBooleanExtra("ois", false) }
    // --ez undistort false: distortion correction OFF, frames in the raw lens geometry (see
    // VioCamera.plan and chooseIntrinsics). Default true: FAST where available.
    private val undistort by lazy { intent.getBooleanExtra("undistort", true) }
    private val lockFocus by lazy { intent.getBooleanExtra("lockfocus", true) }
    private val lensChoice by lazy { intent.getStringExtra("lens") }
    // `--es noise_reduction off|minimal|fast|hq|default`, `--es edge off|fast|hq|default` (see
    // VioCamera.plan): default (or absent) sets neither key.
    private val noiseReductionChoice by lazy { intent.getStringExtra("noise_reduction") }
    private val edgeChoice by lazy { intent.getStringExtra("edge") }
    // Exposure (see Exposure.kt): `--es exposure auto|cap|manual` (default auto: the camera's own
    // AE), `--ei exposure_cap_us N` (first cap; default one flicker period), `--ei flicker_hz 50|60`
    // (mains frequency; default: what the camera reports, else 60), `--ef exposure_gain_step X`
    // (largest gain change per send of the manual loop; default 1.25, <= 1 for no limit).
    private val exposurePolicy by lazy {
        val s = intent.getStringExtra("exposure")
        ExposurePolicy.parse(s) ?: ExposurePolicy.AUTO.also {
            Log.w(TAG, "exposure: --es exposure $s is not auto, cap or manual; using auto")
        }
    }
    private val exposureCapNs by lazy {
        intent.getIntExtra("exposure_cap_us", 0).takeIf { it > 0 }?.let { it * 1000L }
    }
    private val flickerHz by lazy {
        intent.getIntExtra("flicker_hz", 0).takeIf { it == 50 || it == 60 }
    }
    private val exposureGainStep by lazy {
        intent.getFloatExtra("exposure_gain_step", ExposureLogic.DEFAULT_GAIN_STEP.toFloat()).toDouble()
    }
    private val meterHist = IntArray(256)  // analysis thread only

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val ui = Handler(Looper.getMainLooper())
    private val statusValues = IntArray(Native.STATUS_SIZE)

    // Shared with the camera thread.
    @Volatile private var scanning = false
    @Volatile private var needStart = false
    @Volatile private var sensorOrientation = 90
    @Volatile private var lensFacing = CameraCharacteristics.LENS_FACING_BACK
    @Volatile private var camFromDevice: DoubleArray? = camFromDevice(90, CameraCharacteristics.LENS_FACING_BACK)
    @Volatile private var lens: Lens? = null           // intrinsics source of the live lens
    @Volatile private var scanLens: Lens? = null       // the lens the current scan's intrinsics are for
    @Volatile private var scanIntrinsics: Intrinsics? = null  // and those intrinsics
    private val scanGeometry get() = scanIntrinsics?.geometry
    @Volatile private var physicalId: String? = null  // live lens of a logical multi-camera
    @Volatile private var frameMidOffsetNs = -1L       // sensor timestamp to mid-frame, from capture results
    @Volatile private var frameReadoutNs = 0L          // first row to last row, from capture results
    @Volatile private var frameClockIsImuClock = false  // this scan's frame timestamps compare with the IMU's
    @Volatile private var recorder: DatasetRecorder? = null
    private val resultTimestamps = LongArray(256)     // recent SENSOR_TIMESTAMPs, guarded by itself
    private var resultTimestampNext = 0
    private var checkFrameNs = -1L                    // camera thread: frame to look up in resultTimestamps

    // Capture settings and their read-back (see VioCamera).
    @Volatile private var plan: VioCameraPlan? = null
    private val monitor = CameraMonitor()
    private val metas = MetaRing(64)                  // recent capture metadata by sensor timestamp
    @Volatile private var latestMeta: FrameMeta? = null
    @Volatile private var resultsSinceBind = 0
    private var bindGeneration = 0                    // UI thread
    private var camera2Control: Camera2CameraControl? = null  // UI thread
    @Volatile private var exposure: ExposureControl? = null    // per binding
    private var focusOptions: List<Pair<CaptureRequest.Key<*>, Any>> = emptyList()  // UI thread
    @Volatile private var sceneFlicker: Int? = null            // latest STATISTICS_SCENE_FLICKER
    private var focusLockMode: Int? = null            // AF mode the current scan's focus lock asked for
    @Volatile private var focusLockText = "none"
    @Volatile private var focusLockDiopters: Float? = null  // the distance a MANUAL lock holds
    // The first LOCK_RESULTS capture results taken under the current focus lock (see
    // [underLock]), from which the scan's intrinsics come; reset by lockFocus. Guarded by itself.
    private val lockedResults = ArrayList<FrameMeta>()
    @Volatile private var lockRequestedNs = 0L  // elapsedRealtimeNanos of the lock request
    private var lockWaitLogged = false
    // Frames left out of the current scan because the logical camera switched to another lens.
    @Volatile private var lensSkipped = 0
    @Volatile private var lensMismatch: String? = null  // the foreign lens while it lasts

    /**
     * What is needed to turn a stream size into pinhole intrinsics. Lengths in sensor pixels.
     * [key]: the physical camera and focal length it was computed for (see [lensKeyFor]).
     * active / pre: the active and pre-correction active arrays' sizes (the area a full-view
     * stream covers with distortion correction on / off).
     */
    private data class Lens(
        val key: String, val cameraId: String, val focalPx: Float,
        val activeW: Int, val activeH: Int, val preW: Int, val preH: Int,
    )

    /** Which geometry the frames have: see [chooseIntrinsics]. */
    private enum class Geometry(val text: String) { CORRECTED("corrected"), RAW("raw"), UNKNOWN("unknown") }

    /**
     * The pinhole intrinsics a scan uses, where they came from, and the alternative not used;
     * the frames' geometry, the distortion correction mode it was judged from and whose result
     * reported it, and, for raw frames with the factory intrinsics, the factory distortion in
     * OpenCV order (k1 k2 p1 p2 k3).
     */
    private class Intrinsics(
        val k: FloatArray, val source: String, val nominal: FloatArray, val factory: FloatArray?,
        val geometry: Geometry, val mode: String, val modeSource: String, val distortion: FloatArray?,
        val perFrameRaw: FloatArray? = null, val perFrameHow: String? = null,
    )

    @Volatile private var cameraId: String? = null

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else hint.text = "Camera permission is needed to scan."
    }

    // ---------------------------------------------------------------- lifecycle

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        imu = ImuCapture(this)
        setContentView(buildUi())
        setMode(Mode.IDLE)
        if (capture) Log.i(TAG, "capture mode: every scan is recorded under ${File(getExternalFilesDir(null), "datasets")}")

        val replay = intent.getStringExtra("replay")
        if (replay != null) {
            startReplay(replay, intent.getFloatExtra("focal", 0f))
        } else if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            askCamera.launch(Manifest.permission.CAMERA)
        }
        ui.post(ticker)
    }

    /**
     * A launch while the app is on top (`am start` with new extras, e.g. --ez undistort false)
     * reaches this instance instead of a new one (singleTop; without it the old task was merely
     * brought to front and the new extras silently dropped). Every option is read once from the
     * intent, so the activity is recreated with the new one, unless a scan or replay is running:
     * then the extras are refused loudly rather than throwing the scan away.
     */
    override fun onNewIntent(newIntent: Intent) {
        super.onNewIntent(newIntent)
        val old = extrasText(intent)
        val new = extrasText(newIntent)
        when {
            old == new -> Log.i(TAG, "launched again with the same extras {$new}: nothing to change")
            scanning || replayMode -> Log.w(
                TAG,
                "LAUNCH EXTRAS IGNORED: {$new} arrived during a ${if (replayMode) "replay" else "scan"}; this session keeps {$old}. " +
                    "Force-stop the app and launch again to apply them.",
            )
            else -> {
                Log.w(TAG, "launched again with new extras {$new} (were {$old}): restarting the activity to apply them")
                setIntent(newIntent)
                recreate()
            }
        }
    }

    private fun extrasText(i: Intent?): String {
        val b = i?.extras ?: return ""
        @Suppress("DEPRECATION")
        return b.keySet().sorted().joinToString(", ") { "$it=${b.get(it)}" }
    }

    override fun onResume() {
        super.onResume()
        cloud.onResume()
        resumed = true
        updateImu()
    }

    override fun onPause() {
        resumed = false
        updateImu()
        cloud.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        ui.removeCallbacks(ticker)
        scanning = false
        imu.endScan()
        recorder?.close()
        recorder = null
        analysisExecutor.shutdown()
        if (isFinishing) Native.reset()
        super.onDestroy()
    }

    /**
     * The IMU runs whenever the camera is live and a scan may start or is running, so a scan
     * opens with a second of motion data from before its first frame. Off once a scan is done.
     */
    private fun updateImu() = imu.setActive(resumed && mode != Mode.DONE && !replayMode)

    // ---------------------------------------------------------------- UI

    private fun dp(v: Float) = (v * resources.displayMetrics.density).toInt()

    private fun buildUi(): View {
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }

        val column = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        previewBox = SquareFrameLayout(this)
        previewView = PreviewView(this).apply {
            // A TextureView is clipped to the square box; the default SurfaceView would spill
            // the 4:3 picture over the model view below.
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        overlay = TrackOverlay(this)
        previewBox.addView(previewView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        previewBox.addView(overlay, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        recIndicator = TextView(this).apply {
            text = "\u25CF REC"
            setTextColor(0xFFFF4D4F.toInt())
            textSize = 13f
            setShadowLayer(4f, 0f, 1f, Color.BLACK)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
        }
        previewBox.addView(recIndicator, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END))
        column.addView(previewBox, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val modelBox = FrameLayout(this)
        cloud = CloudView(this)
        modelBox.addView(cloud, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        scaleBar = ScaleBar(this)
        cloud.scaleBar = scaleBar
        // Bottom left, clear of the record button and the New scan / Save pills.
        modelBox.addView(
            scaleBar,
            FrameLayout.LayoutParams(dp(160f), dp(40f), Gravity.BOTTOM or Gravity.START).apply {
                leftMargin = dp(12f)
                bottomMargin = dp(108f)
            },
        )
        hint = TextView(this).apply {
            setTextColor(0xFFB8C0CC.toInt())
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(32f), 0, dp(32f), dp(96f))
        }
        modelBox.addView(hint, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        status = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 14f
            setShadowLayer(4f, 0f, 1f, Color.BLACK)
            setPadding(dp(16f), dp(12f), dp(16f), 0)
        }
        modelBox.addView(status, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.TOP))

        recordButton = RecordButton(this).apply {
            contentDescription = "Record"
            setOnClickListener { if (mode == Mode.IDLE) startScan() else if (mode == Mode.SCANNING) stopScan() }
        }
        modelBox.addView(
            recordButton,
            FrameLayout.LayoutParams(dp(76f), dp(76f), Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                bottomMargin = dp(20f)
            },
        )

        doneBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        doneBar.addView(pill("New scan") { newScan() })
        doneBar.addView(View(this), LinearLayout.LayoutParams(dp(12f), 1))
        savePill = pill("Save") { save() }
        doneBar.addView(savePill)
        doneBar.addView(View(this), LinearLayout.LayoutParams(dp(12f), 1))
        sharePill = pill("Share") { share() }
        doneBar.addView(sharePill)
        modelBox.addView(
            doneBar,
            FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM).apply { bottomMargin = dp(28f) },
        )
        bundlePanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20f), dp(14f), dp(20f), dp(16f))
            background = GradientDrawable().apply {
                cornerRadius = dp(16f).toFloat()
                setColor(0xE62A3140.toInt())
                setStroke(dp(1f), 0xFF5A6578.toInt())
            }
        }
        bundleLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 15f
        }
        bundlePanel.addView(bundleLabel)
        bundleBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply { max = 1000 }
        bundlePanel.addView(bundleBar, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(8f) })
        modelBox.addView(
            bundlePanel,
            FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM).apply {
                leftMargin = dp(24f)
                rightMargin = dp(24f)
                bottomMargin = dp(28f)
            },
        )
        column.addView(modelBox, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
        root.addView(column, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))

        // Edge to edge: keep the content clear of the status and navigation bars.
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        return root
    }

    private fun pill(label: String, onClick: () -> Unit) = TextView(this).apply {
        text = label
        textSize = 16f
        setTextColor(Color.WHITE)
        setPadding(dp(22f), dp(12f), dp(22f), dp(12f))
        background = GradientDrawable().apply {
            cornerRadius = dp(26f).toFloat()
            setColor(0xE62A3140.toInt())
            setStroke(dp(1f), 0xFF5A6578.toInt())
        }
        isClickable = true
        setOnClickListener { onClick() }
    }

    private fun setMode(m: Mode) {
        mode = m
        previewBox.visibility = if (m == Mode.DONE || replayMode) View.GONE else View.VISIBLE
        recIndicator.visibility = if (capture && m == Mode.SCANNING && !replayMode) View.VISIBLE else View.GONE
        recordButton.visibility = if (m == Mode.DONE) View.GONE else View.VISIBLE
        recordButton.recording = m == Mode.SCANNING
        recordButton.contentDescription = if (m == Mode.SCANNING) "Stop" else "Record"
        doneBar.visibility = if (m == Mode.DONE && !building) View.VISIBLE else View.GONE
        bundlePanel.visibility = if (m == Mode.DONE && building) View.VISIBLE else View.GONE
        // Without a bundle (no recording, or it failed) Save writes the model as a .ply.
        savePill.text = if (bundleZip != null) "Save" else "Save .ply"
        sharePill.visibility = if (bundleZip != null) View.VISIBLE else View.GONE
        hint.visibility = if (m == Mode.IDLE) View.VISIBLE else View.GONE
        if (m == Mode.IDLE) {
            hint.text = "Tap record, then move the phone slowly sideways around your subject."
            status.text = ""
            overlay.update(null, 0, 0, 0)
        }
        updateImu()
    }

    private fun startScan() {
        Native.reset()
        endRecording()
        cloud.resetView()
        // The exposure cap goes to the step the light allows now; it goes out in the same
        // options as the focus lock, so the frames the scan waits for under the lock (see
        // analyze) are already taken at it.
        if (!replayMode) exposure?.scanStart()?.log?.let { Log.i(TAG, "exposure: $it") }
        lockFocus()
        monitor.beginScan(focusLockMode)
        if (capture) recorder = newRecorder()
        scanLens = null
        scanIntrinsics = null
        lensSkipped = 0
        lensMismatch = null
        videoStarted = false
        needStart = true
        scanning = true
        setMode(Mode.SCANNING)
    }

    private fun stopScan() {
        scanning = false
        // Scanner::finish waits for the frame in progress and collects the last keyframe's
        // background bundle adjustment / inertial solve, so this blocks the UI thread for one
        // frame plus up to ~50 ms. Kept here (a moved call would race a following reset, which
        // could make it finish the next scan's scanner); the log shows whether the stall is worth
        // more than that.
        val finishStart = System.nanoTime()
        Native.finish()
        Log.i(TAG, String.format(Locale.US, "scan finish: UI thread blocked %.1f ms", (System.nanoTime() - finishStart) / 1e6))
        val rec = recorder
        endRecording()
        if (!replayMode) {
            exposure?.scanStop()
            unlockFocus()
            monitor.endScan(scanLens?.focalPx)?.let { Log.i(TAG, it) }
            Log.i(TAG, monitor.lensCalibrationSummary())
            Log.i(TAG, "scan lens: ${scanLens?.key ?: "unknown"}; frame geometry ${scanGeometry?.text ?: "unknown"}; " +
                "frames left out because another lens was active: $lensSkipped")
        }
        overlay.update(null, 0, 0, 0)
        bundleZip = null
        building = rec != null && !replayMode
        setMode(Mode.DONE)
        cloud.requestRender()
        if (building && rec != null) buildBundle(rec)
    }

    /** The capture bundle of the scan just stopped, with its progress on screen; then Save and Share. */
    private fun buildBundle(rec: DatasetRecorder) {
        showBundleProgress(-1f, "Saving the last frames")
        val t0 = SystemClock.elapsedRealtime()
        thread(name = "bundle") {
            val result = try {
                CaptureBundle.build(this, rec) { f, stage -> runOnUiThread { showBundleProgress(f, stage) } }
            } catch (e: Exception) {
                Log.w(TAG, "bundle failed", e)
                runOnUiThread { Toast.makeText(this, "Could not build the bundle: ${e.message}", Toast.LENGTH_LONG).show() }
                null
            }
            val s = (SystemClock.elapsedRealtime() - t0) / 1000.0
            result?.let { Log.i(TAG, String.format(Locale.US, "bundle: %s, %.1f MB, %.1f s after stop", it.zip.name, it.zip.length() / 1e6, s)) }
            runOnUiThread {
                building = false
                bundleZip = result?.zip
                if (mode == Mode.DONE) {
                    setMode(Mode.DONE)
                    cloud.requestRender() // the bundle worker may have corrected the map
                }
                result?.let { Toast.makeText(this, String.format(Locale.US, "Bundle ready: %.0f MB", it.zip.length() / 1e6), Toast.LENGTH_SHORT).show() }
            }
        }
    }

    private fun showBundleProgress(fraction: Float, stage: String) {
        bundleLabel.text = if (fraction < 0) stage else String.format(Locale.US, "%s  %d%%", stage, (100 * fraction).toInt())
        bundleBar.isIndeterminate = fraction < 0
        if (fraction >= 0) bundleBar.progress = (1000 * fraction).toInt()
    }

    private fun save() {
        val zip = bundleZip ?: return savePly()
        Toast.makeText(this, "Saving ${zip.name}", Toast.LENGTH_SHORT).show()
        thread(name = "save") {
            val message = try {
                "Saved to " + CaptureBundle.saveToDownloads(this, zip)
            } catch (e: Exception) {
                Log.w(TAG, "save failed", e)
                "Could not save: ${e.message}"
            }
            runOnUiThread { Toast.makeText(this, message, Toast.LENGTH_LONG).show() }
        }
    }

    private fun share() {
        val zip = bundleZip ?: return
        try {
            startActivity(CaptureBundle.shareIntent(this, zip))
        } catch (e: Exception) {
            Log.w(TAG, "share failed", e)
            Toast.makeText(this, "Could not share: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun newScan() {
        if (building) return
        bundleZip = null
        Native.reset()
        cloud.resetView()
        setMode(Mode.IDLE)
    }

    /**
     * The scanner's own inertial status, shortened to one line for the screen: the state and
     * what it waits for or why the last refinement was not used (cut short), then once Metric the
     * IMU's latest verdict on the scale ("IMU check x1.007 +- 2.3%, 0 withdrawn"), and after a
     * withdrawal what the IMU said. These are the first segments of sfm::describe, the logcat
     * line, so screen and log agree.
     */
    private fun imuCheckText(inertial: Int): String {
        if (inertial == Native.INERTIAL_OFF) return ""
        val segments = Native.inertialSummary()?.split(" | ") ?: return ""
        // "inertial Metric: <waiting>" / "inertial Aligning: waiting for <waiting>"; in Metric the
        // state is already on the line above ("Real size known"), so only the reason is kept.
        val head = segments.first().removePrefix("inertial ")
        val waiting = head.substringAfter(": ", "")
        val parts = ArrayList<String>()
        if (inertial == Native.INERTIAL_METRIC) {
            segments.drop(1).firstOrNull { it.startsWith("IMU check") }?.let { parts += it.replace(" +- ", " ±") }
            if (waiting.isNotEmpty()) parts += waiting
        } else {
            parts += head
            // After a withdrawal (back in Aligning): what the IMU said, shortened.
            segments.firstOrNull { it.startsWith("Metric withdrawn") }?.let {
                val m = Regex("""withdrawn (\d+) time.*said x([0-9.]+)""").find(it)
                parts += if (m != null) "withdrawn ${m.groupValues[1]}× (IMU said x${m.groupValues[2]})" else it
            }
        }
        var line = parts.joinToString(" · ")
        if (line.length > STATUS_IMU_CHARS) line = line.take(STATUS_IMU_CHARS - 1) + "…"
        return "\n" + line
    }

    /** Refreshes the status line, and redraws the model while it can still change. */
    private val ticker = object : Runnable {
        override fun run() {
            if (mode != Mode.IDLE && Native.status(statusValues)) {
                val (state, keyframes, sparse, dense) = statusValues
                val queue = statusValues[6]
                val inertial = statusValues[7]
                val points = String.format(Locale.US, "%,d", sparse + dense)
                // Second line: whether the model has its real size yet (visual-inertial only).
                val size = when {
                    inertial == Native.INERTIAL_METRIC -> "\nReal size known"
                    inertial == Native.INERTIAL_ALIGNING && mode == Mode.DONE -> "\nReal size could not be worked out"
                    inertial == Native.INERTIAL_ALIGNING -> "\nWorking out real size, keep moving…"
                    else -> ""
                } + imuCheckText(inertial)
                val foreignLens = lensMismatch
                status.text = when {
                    mode == Mode.SCANNING && foreignLens != null ->
                        "The camera switched lenses, so tracking is paused. Move back a little."
                    mode == Mode.DONE && queue > 0 -> "Filling in detail · $queue keyframes to go · $points points$size"
                    mode == Mode.DONE -> "Done · $keyframes keyframes · $points points$size"
                    state == Native.STATE_INITIALIZING && statusValues[4] < MIN_FEATURES ->
                        "Not much detail in view. Aim at something with texture."
                    state == Native.STATE_INITIALIZING -> "Move the phone sideways to start…"
                    state == Native.STATE_LOST -> "Lost tracking. Point back at where you just were."
                    state == Native.STATE_COASTING ->
                        "Lost sight of the scene, following the phone's motion… point back at it."
                    else -> "Tracking · $keyframes keyframes · $points points$size"
                }
                if (mode == Mode.SCANNING || queue > 0 || lastQueue > 0) cloud.requestRender()
                lastQueue = queue
            }
            ui.postDelayed(this, 100)
        }
    }
    private var lastQueue = 0

    // ---------------------------------------------------------------- camera

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val info = CameraSelector.DEFAULT_BACK_CAMERA.filter(provider.availableCameraInfos).firstOrNull()
            if (info == null) {
                hint.text = "No back camera found."
                return@addListener
            }
            val logicalId = Camera2CameraInfo.from(info).cameraId
            val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val physical = try {
                manager.getCameraCharacteristics(logicalId).physicalCameraIds
            } catch (e: Exception) {
                emptySet()
            }
            val main = if (physical.isEmpty()) null else VioCamera.mainPhysicalId(manager, logicalId)
            // Pinning the stream to one physical camera is the only way the platform offers to
            // stop a logical multi-camera from switching lenses by itself (close focus, low light).
            val pin = when {
                physical.isEmpty() -> null
                lensChoice == "logical" -> null
                lensChoice != null && lensChoice in physical -> lensChoice
                else -> main
            }
            when {
                physical.isEmpty() -> Log.i(TAG, "camera $logicalId is not a logical multi-camera; nothing to pin")
                lensChoice == "logical" -> Log.w(TAG, "lens: not pinned (--es lens logical); lens switches are detected and paused on")
                lensChoice != null && lensChoice !in physical ->
                    Log.w(TAG, "lens: --es lens $lensChoice is not one of $physical; pinning the main lens $main instead")
                else -> Log.i(TAG, "lens: pinning the stream to physical camera $pin of logical camera $logicalId (main lens $main)")
            }
            bindCamera(provider, logicalId, pin, main)
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * Binds preview and analysis with the VIO capture settings, streaming from physical camera
     * [pin] of logical camera [logicalId] (or from the logical camera when null). If binding the
     * physical stream fails, or no capture result arrives soon after, binds again unpinned: lens
     * switches are then detected per frame instead of prevented. UI thread.
     */
    private fun bindCamera(provider: ProcessCameraProvider, logicalId: String, pin: String?, main: String?) {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val p = try {
            VioCamera.plan(manager, logicalId, pin, if (lensChoice == "logical") null else main, keepOis, lockFocus, undistort,
                noiseReductionChoice, edgeChoice)
        } catch (e: Exception) {
            Log.e(TAG, "camera settings: cannot read camera $logicalId", e)
            hint.text = "Could not open the camera."
            return
        }
        plan = p
        monitor.reset(p.settings)
        logCameraSupport(manager, logicalId, pin)
        exposure = try {
            val lc = manager.getCameraCharacteristics(logicalId)
            val sc = pin?.let { runCatching { manager.getCameraCharacteristics(it) }.getOrNull() } ?: lc
            @Suppress("UNCHECKED_CAST")
            val fps = p.settings.firstOrNull { it.request == CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE }?.value as Range<Int>?
            ExposureControl(exposurePolicy, exposureCapNs, flickerHz, exposureGainStep).also { it.configure(lc, sc, fps) }
        } catch (e: Exception) {
            Log.w(TAG, "exposure: cannot read camera $logicalId; auto exposure", e)
            null
        }
        exposure?.let { Log.i(TAG, "exposure: ${it.routeNote}; ${it.describe()}") }
        Log.i(TAG, "camera settings requested for every frame: ${p.settings.joinToString()}" +
            (if (pin != null) "; stream pinned to physical camera $pin" else "; stream from the logical camera"))
        for (n in p.notes) Log.i(TAG, "camera settings: $n")

        val fourByThree = AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
        val previewBuilder = Preview.Builder()
            .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(fourByThree).build())
            .setPreviewStabilizationEnabled(false)
        // The same settings on both use cases: CameraX merges them into one repeating request.
        val previewExt = Camera2Interop.Extender(previewBuilder)
        for (st in p.settings) st.applyTo(previewExt)
        val preview = previewBuilder.build()
        preview.surfaceProvider = previewView.surfaceProvider

        val analysisBuilder = ImageAnalysis.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(fourByThree)
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(ANALYSIS_SIZE.width * videoScale, ANALYSIS_SIZE.height * videoScale),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        ),
                    )
                    .build(),
            )
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        val analysisExt = Camera2Interop.Extender(analysisBuilder)
        for (st in p.settings) st.applyTo(analysisExt)
        // Capture results: which lens is live, its focal length, timing, and everything recorded
        // in frame_meta.csv; each one is also checked against the requested settings.
        analysisExt.setSessionCaptureCallback(
            object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult,
                ) {
                    onCaptureResult(result)
                }
            },
        )
        val analysis = analysisBuilder.build()
        analysis.setAnalyzer(analysisExecutor, ::analyze)

        val selector = if (pin != null) {
            CameraSelector.Builder().requireLensFacing(CameraSelector.LENS_FACING_BACK).setPhysicalCameraId(pin).build()
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }
        provider.unbindAll()
        val camera = try {
            provider.bindToLifecycle(this, selector, preview, analysis)
        } catch (e: Exception) {
            if (pin != null) {
                Log.w(TAG, "lens: binding a stream pinned to physical camera $pin failed; binding unpinned", e)
                bindCamera(provider, logicalId, null, main)
            } else {
                Log.e(TAG, "camera binding failed", e)
                hint.text = "Could not open the camera."
            }
            return
        }
        cameraId = Camera2CameraInfo.from(camera.cameraInfo).cameraId
        camera2Control = Camera2CameraControl.from(camera.cameraControl)
        val streamId = pin ?: cameraId!!
        val c = try {
            manager.getCameraCharacteristics(streamId)
        } catch (e: Exception) {
            manager.getCameraCharacteristics(cameraId!!)
        }
        sensorOrientation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        lensFacing = c.get(CameraCharacteristics.LENS_FACING)
            ?: manager.getCameraCharacteristics(cameraId!!).get(CameraCharacteristics.LENS_FACING)
            ?: CameraCharacteristics.LENS_FACING_BACK
        camFromDevice = camFromDevice(sensorOrientation, lensFacing)
        Log.i(
            TAG,
            "camera $cameraId (frames from camera $streamId): facing ${facingName(lensFacing)}, sensor orientation $sensorOrientation, " +
                "timestamp source ${timestampSourceName(c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE))}, " +
                "physical cameras ${manager.getCameraCharacteristics(cameraId!!).physicalCameraIds}",
        )
        if (pin != null) {
            // Which per-frame fields the pinned camera's own results can carry; the rest of its
            // frame_meta columns stay empty rather than show another lens's values.
            val keys = c.availableCaptureResultKeys.map { it.name }.toSet()
            val wanted = listOf(
                CaptureResult.SENSOR_EXPOSURE_TIME, CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW, CaptureResult.SENSOR_FRAME_DURATION,
                CaptureResult.LENS_FOCAL_LENGTH, CaptureResult.LENS_FOCUS_DISTANCE, CaptureResult.LENS_STATE,
                CaptureResult.LENS_OPTICAL_STABILIZATION_MODE, CaptureResult.STATISTICS_OIS_SAMPLES,
                CaptureResult.SCALER_CROP_REGION, CaptureResult.DISTORTION_CORRECTION_MODE,
                CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE, CaptureResult.LENS_INTRINSIC_CALIBRATION,
                CaptureResult.LENS_DISTORTION, CaptureResult.LENS_POSE_TRANSLATION,
            ).map { it.name }
            Log.i(TAG, "physical camera $pin result keys: has ${wanted.filter { it in keys }}; lacks ${wanted.filterNot { it in keys }}")
        }
        monitor.setStaticLens(
            c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION), c.get(CameraCharacteristics.LENS_DISTORTION),
            c.get(CameraCharacteristics.LENS_POSE_TRANSLATION),
        )
        updateLens(pin, null)
        // A rebind drops Camera2CameraControl options: the exposure options, and during a scan
        // the focus lock, are sent again.
        if (mode == Mode.SCANNING) lockFocus() else applyCameraOptions("camera bound")

        // A physical stream that the camera accepted at bind time but never delivers (session
        // configuration failing later) shows up as no capture results at all.
        val generation = ++bindGeneration
        resultsSinceBind = 0
        if (pin != null) {
            ui.postDelayed(object : Runnable {
                override fun run() {
                    if (generation != bindGeneration || isDestroyed) return
                    if (!lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                        ui.postDelayed(this, PIN_WATCHDOG_MS)  // paused: no frames expected yet
                        return
                    }
                    if (resultsSinceBind > 0) return
                    Log.w(TAG, "lens: no capture results ${PIN_WATCHDOG_MS} ms after pinning physical camera $pin; binding unpinned")
                    bindCamera(provider, logicalId, null, main)
                }
            }, PIN_WATCHDOG_MS)
        }
    }

    /** Logs what the camera supports of the controls that matter here (the static side of the checklist). */
    private fun logCameraSupport(manager: CameraManager, logicalId: String, pin: String?) {
        for (id in listOfNotNull(logicalId, pin)) {
            val c = try {
                manager.getCameraCharacteristics(id)
            } catch (e: Exception) {
                continue
            }
            Log.i(
                TAG,
                "camera $id supports: OIS ${VioCamera.names(VioCamera.OIS_NAMES, c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION))}, " +
                    "video stabilization ${VioCamera.names(VioCamera.VSTAB_NAMES, c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES))}, " +
                    "OIS data ${VioCamera.names(VioCamera.OIS_DATA_NAMES, c.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES))}, " +
                    "distortion correction ${VioCamera.names(VioCamera.DISTORTION_NAMES, c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES))}, " +
                    "AF ${VioCamera.names(VioCamera.AF_NAMES, c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES))}, " +
                    "fps ranges ${c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.joinToString()}, " +
                    (if (Build.VERSION.SDK_INT >= 30) "zoom ${c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)}, " else "") +
                    "min focus ${c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)} dpt, " +
                    "hardware level ${c.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)}",
            )
        }
    }

    /** Every capture result, on a camera thread. */
    private fun onCaptureResult(result: TotalCaptureResult) {
        val p = plan
        val m = FrameMeta.from(result, p?.logicalId ?: cameraId, p?.pinnedPhysicalId) ?: return
        resultsSinceBind++
        metas.add(m)
        latestMeta = m
        updateLens(p?.pinnedPhysicalId ?: m.activePhysicalId, m.focalMm)
        noteTiming(m, result)
        if (underLock(m)) synchronized(lockedResults) { if (lockedResults.size < LOCK_RESULTS) lockedResults += m }
        monitor.add(m)
        recorder?.addMeta(m)
        sceneFlicker = m.sceneFlicker
        val ex = exposure
        ex?.onResult(m.tNs, m.exposureNs, m.iso, m.sceneFlicker)?.let { u ->
            if (u.resend) ui.post { if (exposure === ex) applyCameraOptions(u.log) }
        }
        if (resultsSinceBind % EXPOSURE_STATUS_RESULTS == 0) exposureStatus(m)
    }

    /**
     * The status line for exposure: route and cap, what the last capture used, and whether the
     * focus lock is still in force (the exposure options and the lock share one
     * Camera2CameraControl request, see applyCameraOptions). Every EXPOSURE_STATUS_RESULTS
     * results; camera thread.
     */
    private fun exposureStatus(m: FrameMeta) {
        val ex = exposure ?: return
        val lockMode = focusLockMode
        val lock = when {
            lockMode == null -> "no focus lock"
            m.afMode == lockMode -> "focus lock kept (${VioCamera.AF_NAMES[lockMode]}" +
                (focusLockDiopters?.let { d -> ", ${m.focusDiopters ?: "?"} dpt for $d" } ?: "") + ")"
            else -> "FOCUS LOCK LOST (AF mode ${VioCamera.AF_NAMES[m.afMode] ?: m.afMode}, asked ${VioCamera.AF_NAMES[lockMode]})"
        }
        Log.i(
            TAG,
            "exposure status: ${ex.describe()}; since the last status: ${ex.takeStatus()}; last frame exposure ${m.exposureNs?.let { ExposureControl.ms(it) } ?: "?"} ms, " +
                "ISO ${m.iso ?: "?"}, frame ${m.frameDurationNs?.let { ExposureControl.ms(it) } ?: "?"} ms, AE mode ${m.aeMode ?: "?"}, " +
                "scene flicker ${m.sceneFlicker ?: "not reported"}; noise reduction " +
                "${m.noiseReductionMode?.let { "${VioCamera.NOISE_REDUCTION_NAMES[it] ?: "?"}($it)" } ?: "not reported"}, " +
                "edge ${m.edgeMode?.let { "${VioCamera.EDGE_NAMES[it] ?: "?"}($it)" } ?: "not reported"} (asked " +
                "${noiseReductionChoice ?: "default"} / ${edgeChoice ?: "default"}); $lock",
        )
    }

    /**
     * Whether a capture was taken with the scan's focus lock in force: the AF mode asked for, the
     * lens stationary, and for a manual lock the focus distance asked for. The lens calibration
     * the camera reports changes with focus (on the Pixel +1.2% fx per diopter), so the scan's
     * intrinsics come from such results.
     */
    private fun underLock(m: FrameMeta): Boolean {
        val mode = focusLockMode ?: return false
        if (m.afMode != mode) return false
        if (m.lensState != null && m.lensState != CaptureResult.LENS_STATE_STATIONARY) return false
        val d = focusLockDiopters ?: return true
        val got = m.focusDiopters ?: return false
        return kotlin.math.abs(got - d) <= 0.01f
    }

    /**
     * The lens a capture came from: the camera whose intrinsics apply, and its focal length; null
     * when the result does not identify it consistently (see [lensKeyFor]).
     */
    private fun lensKeyOf(m: FrameMeta) = lensKeyFor(plan?.pinnedPhysicalId ?: m.activePhysicalId ?: cameraId, m.focalMm)

    private val focalLengths = java.util.concurrent.ConcurrentHashMap<String, FloatArray>()

    private fun focalLengthsOf(id: String): FloatArray? = focalLengths[id] ?: try {
        (getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(id)
            .get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.also { focalLengths[id] = it }
    } catch (e: Exception) {
        null
    }

    /**
     * The key of the lens (camera [id], focal length [focalMm]), or null when the focal length is
     * not one that camera has: the pair then mixes two lenses (a pinned camera's id with the
     * logical result's focal length of another lens), and nothing may be derived from it. A
     * missing focal length means the camera's own (first) one, so a lens has one key whether or
     * not a result reports it.
     */
    private fun lensKeyFor(id: String?, focalMm: Float?): String? {
        if (id == null) return null
        val own = focalLengthsOf(id)
        if (focalMm != null && own != null && own.none { kotlin.math.abs(it - focalMm) < 1e-3f }) return null
        return "$id/${focalMm ?: own?.firstOrNull()}"
    }
    private val rejectedLensKeys = java.util.Collections.newSetFromMap(java.util.concurrent.ConcurrentHashMap<String, Boolean>())

    /**
     * Holds focus still for the scan (see VioCamera.plan for why and how). Through
     * Camera2CameraControl, whose options beat CameraX's own AF mode; checked in the capture
     * results by the monitor. UI thread.
     */
    private fun lockFocus() {
        focusLockMode = null
        focusLockText = "none"
        focusLockDiopters = null
        synchronized(lockedResults) { lockedResults.clear() }
        lockRequestedNs = SystemClock.elapsedRealtimeNanos()
        lockWaitLogged = false
        focusOptions = emptyList()
        val p = plan ?: return
        if (camera2Control == null) return
        val distance = latestMeta?.focusDiopters
        when {
            p.focusLock == FocusLock.MANUAL && distance != null -> {
                focusOptions = listOf(
                    CaptureRequest.CONTROL_AF_MODE to CaptureRequest.CONTROL_AF_MODE_OFF,
                    CaptureRequest.LENS_FOCUS_DISTANCE to distance,
                )
                focusLockMode = CaptureRequest.CONTROL_AF_MODE_OFF
                focusLockText = "manual $distance"
                focusLockDiopters = distance
            }
            p.focusLock != FocusLock.NONE -> {
                focusOptions = listOf(CaptureRequest.CONTROL_AF_MODE to CaptureRequest.CONTROL_AF_MODE_AUTO)
                focusLockMode = CaptureRequest.CONTROL_AF_MODE_AUTO
                focusLockText = "auto"
            }
            else -> {
                Log.i(TAG, "focus lock: none (${p.focusLock}; lockfocus=$lockFocus)")
                applyCameraOptions(null)
                return
            }
        }
        Log.i(TAG, "focus lock: requesting AF mode ${VioCamera.AF_NAMES[focusLockMode]}" +
            (if (focusLockMode == CaptureRequest.CONTROL_AF_MODE_OFF) " at $distance dpt" else "") +
            " (AF state was ${latestMeta?.afState})")
        applyCameraOptions("focus lock")
    }

    /** Back to continuous AF for framing. UI thread. */
    private fun unlockFocus() {
        if (focusLockMode == null) return
        focusLockMode = null
        focusOptions = emptyList()
        applyCameraOptions(null)
        Log.i(TAG, "focus lock: released")
    }

    /**
     * Sends the session's changing request options: the focus lock (during a scan) and the
     * exposure route's (see Exposure.kt). setCaptureRequestOptions replaces every option set
     * before through Camera2CameraControl, so both always go together; dropping one would undo
     * the focus lock or the exposure cap. [why]: logged with the result when not null. UI thread.
     */
    private fun applyCameraOptions(why: String?) {
        val control = camera2Control ?: return
        val ex = exposure
        val all = focusOptions + (ex?.requestOptions() ?: emptyList())
        if (all.isEmpty()) {
            control.clearCaptureRequestOptions()
            return
        }
        val options = CaptureRequestOptions.Builder()
        @Suppress("UNCHECKED_CAST")
        for ((k, v) in all) options.setCaptureRequestOption(k as CaptureRequest.Key<Any>, v)
        if (why != null) Log.i(TAG, "camera options ($why): " + all.joinToString(", ") { (k, v) -> "${k.name}=$v" })
        val future = control.setCaptureRequestOptions(options.build())
        future.addListener({
            try {
                future.get()
            } catch (e: Exception) {
                // The future completes when a capture result shows these options. A newer set sent
                // before that (the gain loop re-sends every few frames) cancels it; the options in
                // force are then the newer set, which always carries the focus lock and the
                // exposure state as they are now (see above), so nothing is lost.
                val superseded = generateSequence<Throwable>(e) { it.cause }.any { it is CameraControl.OperationCanceledException }
                if (superseded) {
                    if (why != null) Log.i(TAG, "camera options ($why): superseded by a newer options set before taking effect (it carries these too)")
                } else {
                    Log.w(TAG, "camera options${if (why != null) " ($why)" else ""}: request failed", e)
                }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * Works out the focal length in sensor pixels from the lens focal length and the sensor's
     * physical size. Runs on a camera thread for every frame, so it only does work when the
     * active lens changes.
     */
    private fun updateLens(physicalId: String?, focalMm: Float?) {
        if (physicalId != null) this.physicalId = physicalId
        val id = physicalId ?: cameraId ?: return
        val key = lensKeyFor(id, focalMm)
        if (key == null) {
            if (rejectedLensKeys.add("$id/$focalMm")) {
                Log.w(TAG, "lens: ignoring focal length $focalMm mm reported for camera $id, which has ${focalLengthsOf(id)?.joinToString()} mm " +
                    "(it describes another lens); intrinsics stay ${lens?.key}")
            }
            return
        }
        if (key == lens?.key) return
        try {
            val c = (getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(id)
            val focal = focalMm ?: c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val physical = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            if (focal == null || physical == null || pixels == null || active == null) return
            val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: active
            val l = Lens(key, id, focal * pixels.width / physical.width, active.width(), active.height(), pre.width(), pre.height())
            lens = l
            val calibration = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            Log.i(
                TAG,
                "lens $key: ${focal}mm, sensor ${physical.width}x${physical.height}mm, " +
                    "pixels $pixels, active $active -> focal ${l.focalPx}px; " +
                    "factory calibration ${calibration?.joinToString()}, distortion ${c.get(CameraCharacteristics.LENS_DISTORTION)?.joinToString()}",
            )
        } catch (e: Exception) {
            Log.w(TAG, "lens lookup failed for $id", e)
        }
    }

    /** Pinhole intrinsics (fx, fy, cx, cy) for a stream that is a centred crop of the sensor. */
    private fun intrinsicsFor(w: Int, h: Int, l: Lens?, raw: Boolean = false): FloatArray {
        val f = if (l != null) {
            // The stream covers the active array, or the pre-correction one when uncorrected.
            if (raw) l.focalPx * max(w.toFloat() / l.preW, h.toFloat() / l.preH)
            else l.focalPx * max(w.toFloat() / l.activeW, h.toFloat() / l.activeH)
        } else {
            0.69f * w  // a typical phone main camera, 24 mm equivalent
        }
        return floatArrayOf(f, f, (w - 1) / 2f, (h - 1) / 2f)
    }

    /** Gravity-up in camera coordinates (x right, y down, z forward in the sensor image). */
    private fun upInCamera(): FloatArray {
        val g = imu.gravity
        val r = camFromDevice ?: return floatArrayOf(0f, 0f, 0f)
        return FloatArray(3) { i -> (r[3 * i] * g[0] + r[3 * i + 1] * g[1] + r[3 * i + 2] * g[2]).toFloat() }
    }

    private fun analyze(image: ImageProxy) {
        try {
            exposure?.let {
                if (it.route != ExposureRoute.NONE) {
                    val t0 = System.nanoTime()
                    frameMeter(image, meterHist)?.let { m -> it.setMeter(image.imageInfo.timestamp, m, System.nanoTime() - t0) }
                }
            }
            if (!scanning) return
            val rec = recorder
            val w = image.width
            val h = image.height
            // The tracker's frame: the camera's shrunk by a whole factor when it is a multiple
            // of 640x480 (see videoScale), else the camera's own.
            val scale = (w / ANALYSIS_SIZE.width).takeIf {
                it > 1 && w == it * ANALYSIS_SIZE.width && h == it * ANALYSIS_SIZE.height
            } ?: 1
            val tw = w / scale
            val th = h / scale
            // Start of exposure of the first row, on the camera's timestamp clock (see startScanner).
            val tNs = image.imageInfo.timestamp
            // This frame's lens, from its capture result (or the newest one, if its own has not
            // arrived yet: a lens switch lasts many frames).
            val frameLens = (metas.find(tNs) ?: latestMeta)?.let { lensKeyOf(it) }
            if (needStart) {
                val l = lens
                if (l != null && frameLens != null && l.key != frameLens) {
                    Log.i(TAG, "scan start: waiting for the intrinsics of lens $frameLens (have ${l.key})")
                    return
                }
                // Wait (up to LOCK_WAIT_NS) for results under the focus lock, whose lens
                // calibration the intrinsics are taken from. A few frames, normally.
                val confirmed = synchronized(lockedResults) { lockedResults.size }
                if (focusLockMode != null && confirmed < LOCK_RESULTS &&
                    SystemClock.elapsedRealtimeNanos() - lockRequestedNs < LOCK_WAIT_NS
                ) {
                    if (!lockWaitLogged) {
                        lockWaitLogged = true
                        Log.i(TAG, "scan start: waiting for $LOCK_RESULTS capture results under the focus lock ($focusLockText), have $confirmed")
                    }
                    return
                }
                startScanner(tw, th, tNs, rec, l)
                needStart = false
                Log.i(TAG, "frames: camera ${w}x$h, tracker ${tw}x$th" + if (scale > 1) " (shrunk by $scale)" else "")
                if (rec != null && scale > 1 && !videoStarted) {
                    videoStarted = true
                    val bps = if (videoMbps > 0) (videoMbps * 1e6).toInt() else (0.12 * w * h * 30).toInt()
                    rec.startVideo(w, h, bps)
                }
            }
            // A different lens than the scan's intrinsics are for: its frames would feed the
            // tracker a focal length off by up to 2x. They are left out of tracking and of the
            // recording until the scan's lens is back; the IMU keeps flowing, so the scanner
            // coasts or relocalises as after any gap. Logged at both ends of each episode.
            val sl = scanLens
            if (sl != null && frameLens != null && frameLens != sl.key) {
                lensSkipped++
                if (lensMismatch != frameLens) {
                    lensMismatch = frameLens
                    Log.w(TAG, "lens switch: frame at $tNs ns is from lens $frameLens, the scan's intrinsics are for ${sl.key}; " +
                        "leaving its frames out of tracking and recording")
                    overlay.update(null, 0, 0, 0)
                }
                return
            }
            lensMismatch?.let {
                lensMismatch = null
                Log.w(TAG, "lens switch: lens ${sl?.key} is back at frame $tNs ns; $lensSkipped frames left out so far")
            }
            imu.frameArrived(tNs)
            checkFrameTimestamp(tNs)
            val up = upInCamera()
            val p = image.planes
            val t = if (frameClockIsImuClock) tNs * 1e-9 else -1.0
            val tracks = if (scale > 1) {
                val buf = trackBuf?.takeIf { it.capacity() == tw * th * 3 / 2 }
                    ?: ByteBuffer.allocateDirect(tw * th * 3 / 2).also { trackBuf = it }
                if (!Native.downscaleYuv(
                        p[0].buffer, p[0].rowStride, p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                        w, h, scale, buf,
                    )
                ) {
                    return
                }
                fun slice(at: Int, n: Int) = buf.duplicate().apply { position(at); limit(at + n) }.slice()
                val ySize = tw * th
                // NV21: V then U interleaved, so U starts one byte in.
                val tr = Native.processYuv(
                    slice(0, ySize), tw, slice(ySize + 1, ySize / 2 - 1), slice(ySize, ySize / 2), tw, 2,
                    tw, th, up[0], up[1], up[2], t,
                )
                rec?.addFrame(buf, tw, th, tNs)
                rec?.addVideoFrame(image, tNs)
                tr
            } else {
                val tr = Native.processYuv(
                    p[0].buffer, p[0].rowStride, p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                    w, h, up[0], up[1], up[2], t,
                )
                rec?.addFrame(image, tNs)
                tr
            }
            if (scanning) overlay.update(tracks, tw, th, image.imageInfo.rotationDegrees, Native.controlMarks(), Native.meshInView())
        } finally {
            image.close()
        }
    }

    // ---------------------------------------------------------------- inertial setup

    /**
     * Starts the native scanner on the first frame of a scan, with the IMU configuration when
     * camera and IMU timestamps can be compared, then starts the IMU feed (and the recording)
     * from a second before this frame. Camera thread.
     */
    private fun startScanner(w: Int, h: Int, frameNs: Long, rec: DatasetRecorder?, l: Lens?) {
        scanLens = l
        val frameMeta = metas.find(frameNs) ?: latestMeta
        val intr = chooseIntrinsics(w, h, l, frameMeta, perFrameCalibration(frameMeta))
        scanIntrinsics = intr
        val k = intr.k
        val comparable = timestampsComparable(frameNs)
        frameClockIsImuClock = comparable
        val r = camFromDevice
        val p = if (r != null) lensOffset(r) else doubleArrayOf(0.0, 0.0, 0.0)
        val tdNs = frameMidOffsetNs
        val td = if (tdNs >= 0) tdNs * 1e-9 else 0.0
        val useImu = comparable && imu.available && r != null
        when {
            !imu.available -> Log.w(TAG, "visual-only scan: no gyroscope or no accelerometer")
            r == null -> Log.w(TAG, "visual-only scan: camera facing ${facingName(lensFacing)} has no fixed pose relative to the IMU")
            !comparable -> Log.w(TAG, "visual-only scan: camera and IMU timestamps are not on one clock (see above)")
        }
        Log.i(
            TAG,
            String.format(
                Locale.US, "inertial config: %s, R_cam_imu %s, p_cam_imu %s m, time offset %.2f ms (%s)",
                if (useImu) "on" else "off", r?.joinToString(" ") { fmt(it) }, p.joinToString(" ") { fmt(it) },
                td * 1e3, if (tdNs >= 0) "half exposure + half rolling-shutter skew + ${CAMERA_LAG_NS / 1e6} ms lag" else "unknown, 0",
            ),
        )
        val focus = scanFocus(l, frameMeta)
        // Raw frames (distortion correction off) with a calibration: the scanner undistorts them
        // with the distortion that goes with K (the one calib.txt's distortion_opencv records).
        // Pinhole frames: null, i.e. all zero.
        val distortion = intr.distortion?.takeIf { intr.geometry == Geometry.RAW }?.map { it.toString().toDouble() }?.toDoubleArray()
        if (distortion != null) Log.i(TAG, "scan: the scanner undistorts the raw frames with ${distortion.joinToString(" ")} (OpenCV k1 k2 p1 p2 k3)")
        Native.start(
            w, h, k[0], k[1], k[2], k[3], if (useImu) r + p + doubleArrayOf(td, frameReadoutNs * 1e-9) else null,
            focus.nativeDiopters(), focus.nativeFocalMm(), distortion,
        )
        rec?.setCalibration(
            buildString {
                append("width $w\nheight $h\n")
                append("fx ${k[0]}\nfy ${k[1]}\ncx ${k[2]}\ncy ${k[3]}\n")
                // factory: LENS_INTRINSIC_CALIBRATION mapped to the stream; nominal: lens focal
                // length and pixel pitch, centred principal point. Both are listed for comparison.
                append("intrinsics_source ${intr.source}\n")
                append("intrinsics_nominal ${intr.nominal.joinToString(" ")}\n")
                intr.factory?.let { append("intrinsics_factory ${it.joinToString(" ")}\n") }
                intr.perFrameRaw?.let { append("intrinsics_per_frame_raw ${it.joinToString(" ")}\n") }
                intr.perFrameHow?.let { append("intrinsics_per_frame_from $it\n") }
                append(geometryLines(intr))
                append(focus.lines())
                append("R_cam_imu ${(r ?: IDENTITY).joinToString(" ") { fmt(it) }}\n")
                append("p_cam_imu ${p.joinToString(" ") { fmt(it) }}\n")
                append("sensor_orientation $sensorOrientation\n")
                if (tdNs >= 0) append(String.format(Locale.US, "time_offset %.6f\ntime_offset_lag %.6f\n", td, CAMERA_LAG_NS * 1e-9))
                // realtime: frame and IMU timestamps are on one clock (see timestampsComparable).
                append("timestamp_source ${if (comparable) "realtime" else "unknown"}\n")
                append("device ${Build.MANUFACTURER} ${Build.MODEL}\n")
            },
        )
        rec?.setCameraInfo(cameraInfo())
        // With comparable clocks the pre-roll is the second before this frame; otherwise the
        // second before now on the IMU clock (recorded, but not given to the scanner).
        val fromNs = (if (comparable) frameNs else SystemClock.elapsedRealtimeNanos()) - PREROLL_NS
        imu.beginScan(fromNs, useImu, rec)
    }

    /**
     * Frame and IMU timestamps are comparable only when the camera says its sensor timestamps
     * are on SystemClock.elapsedRealtimeNanos (SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME), the clock
     * of SensorEvent.timestamp. A frame stamped with that clock is a few tens of milliseconds
     * old when it is processed; that is checked too, in case a device misreports its source.
     */
    private fun timestampsComparable(frameNs: Long): Boolean {
        val id = cameraId ?: return false
        val source = try {
            (getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(id)
                .get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
        } catch (e: Exception) {
            null
        }
        val ageMs = (SystemClock.elapsedRealtimeNanos() - frameNs) / 1e6
        val realtime = source == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        val plausible = ageMs > -50.0 && ageMs < 2000.0
        checkFrameNs = frameNs
        Log.i(
            TAG,
            String.format(
                Locale.US, "frame timestamps: source %s; first frame %.1f ms before elapsedRealtime",
                timestampSourceName(source), ageMs,
            ),
        )
        if (realtime && !plausible) {
            Log.w(TAG, "camera reports REALTIME timestamps, but the frame is ${ageMs.toLong()} ms off elapsedRealtime")
        }
        return realtime && plausible
    }

    /**
     * Confirms, once per scan, that the analysis frames carry the capture's SENSOR_TIMESTAMP
     * (the image timestamps' meaning is up to CameraX). A frame's capture result can arrive
     * after the frame itself, so the first frame is looked up half a second later.
     */
    private fun checkFrameTimestamp(frameNs: Long) {
        val first = checkFrameNs
        if (first < 0 || frameNs - first < 500_000_000L) return
        checkFrameNs = -1
        val nearest = synchronized(resultTimestamps) { resultTimestamps.minOf { kotlin.math.abs(it - first) } }
        Log.i(
            TAG,
            if (nearest == 0L) "frame timestamps equal the capture results' SENSOR_TIMESTAMP"
            else "frame timestamps differ from the nearest recent SENSOR_TIMESTAMP by ${nearest / 1e6} ms",
        )
    }

    /**
     * Records each capture's sensor timestamp (to confirm the analysis frames carry the same one)
     * and how far mid-frame is from it: SENSOR_TIMESTAMP marks the start of exposure of the
     * first row; the middle row is mid-exposure half a rolling-shutter readout later. That
     * offset, plus the measured [CAMERA_LAG_NS], is the scanner's initial time offset td
     * (t_imu = t_camera + td). Camera thread.
     */
    private fun noteTiming(m: FrameMeta, result: TotalCaptureResult) {
        synchronized(resultTimestamps) {
            resultTimestamps[resultTimestampNext] = m.tNs
            resultTimestampNext = (resultTimestampNext + 1) % resultTimestamps.size
        }
        // The frame's own sensor values; if a pinned camera's physical result lacks them, the
        // logical result's (possibly another lens's) are still a usable initial guess of td,
        // which the scanner refines. They are not recorded as this frame's metadata.
        val exposure = m.exposureNs ?: result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        val skew = m.skewNs ?: result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
        if (exposure != null && skew != null) {
            frameMidOffsetNs = exposure / 2 + skew / 2 + CAMERA_LAG_NS
            frameReadoutNs = skew
        }
    }

    /**
     * The scan's intrinsics and the frames' geometry. In order of preference, mapped onto the
     * analysis stream: the per-capture lens calibration (LENS_INTRINSIC_CALIBRATION in the
     * capture results under the focus lock, [perFrame]); the static one (the same key in
     * CameraCharacteristics); the nominal values (focal length from the lens focal length and
     * pixel pitch, principal point at the centre). A calibration needs a known geometry and an fx
     * within 25% of nominal.
     *
     * Per-capture vs static: the result key has the same definition and coordinates as the
     * characteristic (pre-correction active array); the docs say nothing about how they differ,
     * but on the Pixel the per-capture values follow the focus (fx +1.2%/dpt, cx/cy and the
     * distortion change too) while the static one is a single value, presumably for one focus
     * distance, +5% off at our lock distance. The per-capture distortion goes with the
     * per-capture K. (API 35 adds STATISTICS_LENS_INTRINSICS_SAMPLES, intra-frame samples, not
     * used.)
     *
     * What the docs do NOT say, for the corrected (FAST) stream: that the corrected image is the
     * ideal pinhole image with the reported K and zero distortion. They describe K and the
     * distortion as the lens model in pre-correction coordinates ("the lens distortion transform
     * needs to be applied, and the result adjusted to be in the activeArraySize coordinate
     * system ... for processed (non-RAW) output buffers"), say FAST/HIGH_QUALITY apply "camera
     * device determined" correction, that "FAST may be the same as OFF if any correction at all
     * would slow down capture rate", and that the active array vs the pre-correction array
     * "accounts for scaling or cropping caused by lens geometric distortion correction". No
     * other field reports a correction-induced crop or zoom: if the device undistorts onto a
     * different camera matrix (zoomed in to hide the curved border, say) while keeping the
     * active array equal to the pre-correction array, nothing in the metadata shows it. Only the
     * images can: compare FAST and OFF recordings of one scene (or the estimator's preferred
     * focal length under each). Metadata coordinates between the two arrays are mapped with a
     * linear scaling, by the DISTORTION_CORRECTION_MODE text; the code below uses the pure
     * offset of the worked example, the same thing when the arrays have equal sizes.
     *
     * From the Camera2 docs (CameraCharacteristics.LENS_INTRINSIC_CALIBRATION, LENS_DISTORTION,
     * SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE, SENSOR_INFO_ACTIVE_ARRAY_SIZE,
     * DISTORTION_CORRECTION_AVAILABLE_MODES, CaptureRequest.SCALER_CROP_REGION,
     * DISTORTION_CORRECTION_MODE):
     *  - The calibration [fx, fy, cx, cy, s] is in pixels of the pre-correction active array,
     *    origin at its top-left, pixel (x, y) centred at (x + 0.5, y + 0.5). LENS_DISTORTION
     *    [k1, k2, k3, p1, p2] maps an ideal pinhole point, normalised with that K, to where the
     *    lens really images it (k4 = p1, k5 = p2 in OpenCV's tangential convention).
     *  - Geometry CORRECTED (mode FAST / HIGH_QUALITY): the corrected image is TAKEN to be the
     *    ideal pinhole projection with that K, in pre-correction coordinates (the conventional
     *    choice, not guaranteed: see above). Processed output covers the
     *    active array; the docs' worked example under PRE_CORRECTION_ACTIVE_ARRAY_SIZE places
     *    corrected pixel x_i at x_i - activeArray.left of the output (both rectangles relative to
     *    the pixel array): a pure offset by (active - preCorrection) top-left, no scaling. (The
     *    ACTIVE_ARRAY_SIZE text says the difference "accounts for scaling or cropping"; I take
     *    the explicit example as the definition.) The crop region is in active-array coordinates.
     *  - Geometry RAW (mode OFF, or a camera with no correction modes at all): the output keeps
     *    the lens distortion and covers the pre-correction active array, and the crop region (like
     *    the AE/AF regions and OIS samples) is in pre-correction coordinates, so the calibration
     *    applies with no array offset. The frames are then NOT pinhole images: fx fy cx cy are
     *    the pinhole part of a model whose distortion is LENS_DISTORTION, written to calib.txt
     *    (distortion_opencv) for the host, since the core does not model it. Because the
     *    distortion acts in normalised coordinates, a uniform scaling of the stream leaves the
     *    coefficients unchanged. The field of view is the slightly larger pre-correction one, so
     *    the nominal focal length is scaled from the pre-correction width too.
     *  - Either way a stream takes the largest centred region of the crop region with its own
     *    aspect ratio and scales it to its resolution; at zoom 1.0 a 4:3 stream of a 4:3 array is
     *    the whole array scaled by w / arrayWidth.
     *  - Mode not reported by a camera that does list correction modes: geometry UNKNOWN,
     *    nominal values, as before.
     * So, in the tracker's pixel-index convention (pixel centres at integers):
     *   fx' = fx * scale, fy' = fy * scale,
     *   cx' = (cx - offset.x - source.left) * scale - 0.5, likewise cy',
     * with offset = (active - pre) top-left when corrected, 0 when raw; source the stream's
     * region of the crop region (in the matching coordinates); scale = w / source.width. The
     * skew s is ignored (logged); a calibration more than 25% from the nominal focal length is
     * not trusted.
     *
     * On a pinned physical camera that does not report the mode itself (the Pixel), the mode is
     * the logical result's echo of the request; that is recorded as the mode's source.
     */
    private fun chooseIntrinsics(w: Int, h: Int, l: Lens?, meta: FrameMeta?, perFrame: PerFrameCal?): Intrinsics {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        fun chars(id: String?) = id?.let { runCatching { manager.getCameraCharacteristics(it) }.getOrNull() }
        val c = chars(l?.cameraId)
        val logical = chars(plan?.logicalId ?: cameraId)
        // Geometry, from this frame's reported mode, else from what the cameras support.
        val mode = meta?.distortionMode
        fun corrects(cc: android.hardware.camera2.CameraCharacteristics?) =
            cc?.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)?.any { it != CameraCharacteristics.DISTORTION_CORRECTION_MODE_OFF } == true
        val geometry = when {
            mode == CameraCharacteristics.DISTORTION_CORRECTION_MODE_OFF -> Geometry.RAW
            mode != null -> Geometry.CORRECTED
            !corrects(c) && !corrects(logical) -> Geometry.RAW
            else -> Geometry.UNKNOWN
        }
        val modeText = when {
            mode != null -> VioCamera.DISTORTION_NAMES[mode] ?: "$mode"
            geometry == Geometry.RAW -> "unsupported"
            else -> "unreported"
        }
        val pinned = plan?.pinnedPhysicalId
        // A token for the files (stream_camera: the unpinned camera's own result; physical_camera:
        // the pinned camera's; logical_camera: the logical result's, the pinned camera not
        // reporting it; none) and the same in words for the log.
        val (modeSource, modeSourceText) = when {
            mode == null -> "none" to (if (geometry == Geometry.RAW) "the camera listing no correction modes" else "no capture result")
            pinned == null -> "stream_camera" to "camera ${plan?.logicalId ?: cameraId}'s result"
            c?.availableCaptureResultKeys?.contains(CaptureResult.DISTORTION_CORRECTION_MODE) == true ->
                "physical_camera" to "physical camera $pinned's result"
            else -> "logical_camera" to "logical camera ${plan?.logicalId}'s result; physical camera $pinned does not report it"
        }
        val raw = geometry == Geometry.RAW
        val nominal = intrinsicsFor(w, h, l, raw)
        val geometryText = "frame geometry ${geometry.text.uppercase(Locale.US)} (distortion correction $modeText, from $modeSourceText)"
        fun nominalBecause(why: String): Intrinsics {
            Log.i(TAG, String.format(Locale.US, "intrinsics: using nominal fx=fy %.1f cx %.1f cy %.1f: %s", nominal[0], nominal[2], nominal[3], why))
            logGeometry(geometryText, raw, null)
            return Intrinsics(nominal, "nominal", nominal, null, geometry, modeText, modeSource, null)
        }
        if (l == null) return nominalBecause("no lens characteristics")
        if (c == null) return nominalBecause("cannot read camera ${l.cameraId}")
        fun usable(k: FloatArray?) = k != null && k.size >= 4 && k[0] > 0f && k[1] > 0f
        val stat = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)?.takeIf { usable(it) }
        val pf = perFrame?.takeIf { usable(it.k) }
        val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        if (stat == null && pf == null) {
            return nominalBecause("camera ${l.cameraId} reports no intrinsic calibration, static or per capture")
        }
        if (pre == null || active == null) return nominalBecause("camera ${l.cameraId} reports no active arrays")
        if (geometry == Geometry.UNKNOWN) {
            return nominalBecause("distortion correction is not reported (calibration: static ${stat?.joinToString()}, per capture ${pf?.k?.joinToString()})")
        }
        // The stream's source region: the crop region (active-array coordinates when corrected,
        // pre-correction ones when raw), narrowed to the stream's aspect ratio about its centre.
        val crop = meta?.crop ?: if (raw) android.graphics.Rect(0, 0, pre.width(), pre.height())
        else android.graphics.Rect(0, 0, active.width(), active.height())
        val srcW: Float
        val srcH: Float
        if (crop.width().toFloat() * h > crop.height().toFloat() * w) {
            srcH = crop.height().toFloat()
            srcW = srcH * w / h
        } else {
            srcW = crop.width().toFloat()
            srcH = srcW * h / w
        }
        val srcLeft = crop.left + (crop.width() - srcW) / 2
        val srcTop = crop.top + (crop.height() - srcH) / 2
        val scale = w / srcW
        val offX = if (raw) 0 else active.left - pre.left
        val offY = if (raw) 0 else active.top - pre.top
        fun map(cal: FloatArray) = floatArrayOf(
            cal[0] * scale,
            cal[1] * scale,
            (cal[2] - offX - srcLeft) * scale - 0.5f,
            (cal[3] - offY - srcTop) * scale - 0.5f,
        )
        fun offNominal(k: FloatArray) = k[0] / nominal[0] - 1
        fun trusted(k: FloatArray?) = k != null && kotlin.math.abs(offNominal(k)) <= 0.25f
        val staticK = stat?.let { map(it) }
        val perFrameK = pf?.let { map(it.k) }
        val detail = String.format(
            Locale.US, "camera %s, distortion correction %s, pre-correction %s, active %s, " +
                "stream source %.1f,%.1f %.1fx%.1f in %s coordinates, scale %.6f; static calibration %s; per-capture %s",
            l.cameraId, modeText, pre.toShortString(), active.toShortString(), srcLeft, srcTop, srcW, srcH,
            if (raw) "pre-correction" else "active-array", scale, stat?.joinToString() ?: "none",
            pf?.let { "${it.k.joinToString()} (${it.how})" } ?: "none",
        )
        val usePerFrame = trusted(perFrameK)
        if (perFrameK != null && !usePerFrame) {
            Log.w(TAG, String.format(Locale.US, "intrinsics: per-capture calibration gives fx %.1f, %.1f%% from nominal: not trusted", perFrameK[0], 100 * offNominal(perFrameK)))
        }
        val k = when {
            usePerFrame -> perFrameK!!
            trusted(staticK) -> staticK!!
            else -> return nominalBecause(String.format(Locale.US, "%s: fx %.1f static / %s per capture, more than 25%% from nominal: not trusted",
                detail, staticK?.get(0) ?: Float.NaN, perFrameK?.get(0)?.toString() ?: "none"))
        }
        val source = if (usePerFrame) "per_frame_calibration" else "factory_calibration"
        // One line per scan: the focal length used against the static calibration.
        Log.i(
            TAG,
            String.format(
                Locale.US, "scan intrinsics: fx %.1f fy %.1f cx %.1f cy %.1f from the %s; %s; nominal fx %.1f (%+.2f%%) [%s]",
                k[0], k[1], k[2], k[3],
                if (usePerFrame) "per-capture lens calibration (${pf!!.how})" else "static calibration (no usable per-capture one)",
                if (staticK == null) "no static calibration to compare"
                else String.format(Locale.US, "static fx %.1f fy %.1f cx %.1f cy %.1f: fx %+.2f%%", staticK[0], staticK[1], staticK[2], staticK[3], 100 * (k[0] / staticK[0] - 1)),
                nominal[0], 100 * offNominal(k), detail,
            ),
        )
        // Raw frames: the distortion that belongs to the K used (the per-capture one with the
        // per-capture K), Camera2 [k1 k2 k3 p1 p2] -> OpenCV [k1 k2 p1 p2 k3].
        val d = (if (usePerFrame) pf!!.dist else c.get(CameraCharacteristics.LENS_DISTORTION))
            ?.takeIf { raw && it.size >= 5 }?.let { floatArrayOf(it[0], it[1], it[3], it[4], it[2]) }
        if (raw && usePerFrame && d == null) Log.w(TAG, "intrinsics: per-capture calibration without per-capture distortion; distortion_opencv omitted")
        logGeometry(geometryText, raw, d)
        return Intrinsics(
            k, source, nominal, staticK, geometry, modeText, modeSource, d,
            if (usePerFrame) pf!!.k else null, if (usePerFrame) pf!!.how else null,
        )
    }

    /**
     * A lens calibration taken from capture results: [k] = LENS_INTRINSIC_CALIBRATION
     * [fx fy cx cy s], [dist] = LENS_DISTORTION [k1 k2 k3 p1 p2] (null if not reported), and how
     * it was chosen.
     */
    private class PerFrameCal(val k: FloatArray, val dist: FloatArray?, val how: String)

    /**
     * The per-capture lens calibration for a scan starting at [frameMeta]. On the Pixel it is not
     * the static characteristic: it follows the focus (fx +1.2%/dpt, +5% at 1.75 dpt over the
     * static value) and the estimator independently prefers it. So: the element-wise median of
     * the first LOCK_RESULTS results under the focus lock (see [underLock]); if the lock was not
     * confirmed in time, the latest result's, with a warning; with no focus lock, the scan's
     * first frame's. Null when no result carries one.
     */
    private fun perFrameCalibration(frameMeta: FrameMeta?): PerFrameCal? {
        val locked = synchronized(lockedResults) { lockedResults.toList() }
        val withCal = locked.filter { it.intrinsics != null }
        fun median(arrays: List<FloatArray>): FloatArray? {
            if (arrays.isEmpty()) return null
            val n = arrays.minOf { it.size }
            return FloatArray(n) { i -> arrays.map { it[i] }.sorted()[arrays.size / 2] }
        }
        val waitedMs = (SystemClock.elapsedRealtimeNanos() - lockRequestedNs) / 1e6
        return when {
            withCal.isNotEmpty() -> PerFrameCal(
                median(withCal.map { it.intrinsics!! })!!, median(withCal.mapNotNull { it.distortion }),
                String.format(Locale.US, "median of %d results under the focus lock, %s dpt", withCal.size,
                    withCal.map { it.focusDiopters }.distinct().joinToString("/")),
            )
            focusLockMode != null && locked.isEmpty() -> {
                val m = latestMeta
                Log.w(TAG, String.format(Locale.US, "scan start: focus lock (%s) not confirmed by capture results within %.0f ms; " +
                    "intrinsics from the latest result (focus %s dpt, AF mode %s, lens %s)", focusLockText, waitedMs,
                    m?.focusDiopters, m?.afMode?.let { VioCamera.AF_NAMES[it] }, m?.lensState))
                m?.intrinsics?.let { PerFrameCal(it, m.distortion, "latest result, focus lock unconfirmed, ${m.focusDiopters} dpt") }
            }
            focusLockMode != null -> null  // lock confirmed, but its results carry no calibration
            else -> (frameMeta ?: latestMeta)?.let { m ->
                m.intrinsics?.let { PerFrameCal(it, m.distortion, "scan's first frame, focus not locked, ${m.focusDiopters} dpt") }
            }
        }
    }

    /** One clear line per scan saying which geometry it is in. */
    private fun logGeometry(text: String, raw: Boolean, distortion: FloatArray?) {
        when {
            !raw -> Log.i(TAG, "scan $text: pinhole frames")
            distortion != null -> Log.w(
                TAG,
                "scan $text: frames keep the lens distortion, which the scanner does not model; " +
                    "factory distortion (OpenCV k1 k2 p1 p2 k3) ${distortion.joinToString(" ")} written to calib.txt",
            )
            else -> Log.w(TAG, "scan $text: frames keep the lens distortion, and no factory distortion model goes with these intrinsics")
        }
    }

    /**
     * calib.txt lines about the focus (see DatasetRecorder; informational, the K comes from the
     * capture results at this focus): the focus
     * distance the scan is held at (a MANUAL lock's distance, else the focus distance the scan's
     * first capture result reports), how far that number can be trusted
     * (LENS_INFO_FOCUS_DISTANCE_CALIBRATION), and the lens focal length.
     */
    private class ScanFocus(val diopters: Float?, val calibration: String, val focalMm: Float?) {
        fun lines() = buildString {
            diopters?.let { append("focus_distance_diopters $it\n") }
            append("focus_distance_calibration $calibration\n")
            focalMm?.let { append("focal_length_mm $it\n") }
        }

        /**
         * sfm::Config's focusDiopters: 0 (unknown) unless the distance is in real diopters, i.e.
         * the focus distance calibration is approximate or calibrated.
         */
        fun nativeDiopters() =
            if (calibration == "approximate" || calibration == "calibrated") diopters?.let { decimal(it) } ?: 0.0 else 0.0

        fun nativeFocalMm() = focalMm?.let { decimal(it) } ?: 0.0

        // The float's shortest decimal (6.9, not 6.900000095...), the value calib.txt shows.
        private fun decimal(v: Float) = v.toString().toDouble()
    }

    private fun scanFocus(l: Lens?, meta: FrameMeta?): ScanFocus {
        val c = l?.let { runCatching { (getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(it.cameraId) }.getOrNull() }
        val diopters = focusLockDiopters ?: meta?.focusDiopters
        val cal = when (c?.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)) {
            CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED -> "uncalibrated"
            CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE -> "approximate"
            CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED -> "calibrated"
            else -> "unknown"
        }
        val f = ScanFocus(diopters, cal, meta?.focalMm ?: c?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull())
        Log.i(
            TAG,
            "scan focus: ${diopters ?: "unknown"} dpt (${if (focusLockDiopters != null) "manual lock" else "reported at scan start"}), " +
                "focus distance calibration $cal, lens focal length ${f.focalMm} mm; to the scanner: ${f.nativeDiopters()} dpt, ${f.nativeFocalMm()} mm",
        )
        return f
    }

    /** calib.txt / camera_info.txt lines for the frames' geometry (see DatasetRecorder). */
    private fun geometryLines(intr: Intrinsics) = buildString {
        append("frame_geometry ${intr.geometry.text}\n")
        append("distortion_correction_mode ${intr.mode}\n")
        append("distortion_correction_mode_source ${intr.modeSource}\n")
        intr.distortion?.let { append("distortion_opencv ${it.joinToString(" ")}\n") }
    }

    /** camera_info.txt for a recording: see DatasetRecorder. Camera thread, once per scan. */
    private fun cameraInfo(): String {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val p = plan
        val logical = p?.logicalId ?: cameraId ?: return ""
        val stream = p?.pinnedPhysicalId ?: physicalId ?: logical
        return buildString {
            append("logical_camera_id $logical\n")
            append("stream_camera_id $stream\n")
            append("pinned_physical_camera ${p?.pinnedPhysicalId ?: "none"}\n")
            append("scan_lens ${scanLens?.key ?: "unknown"}\n")
            p?.settings?.forEach { append("requested_${it.name} ${it.plainValue()}\n") }
            append("focus_lock $focusLockText\n")
            append("ois_left_on_requested $keepOis\n")
            append("distortion_correction_requested ${if (undistort) "default" else "off"}\n")
            exposure?.let { append(it.infoLines()) }
            append("scene_flicker_at_start ${sceneFlicker?.let { flickerName(it) } ?: "not_reported"}\n")
            scanIntrinsics?.let { append(geometryLines(it)) }
            append("device ${Build.MANUFACTURER} ${Build.MODEL} android ${Build.VERSION.SDK_INT}\n")
            append(VioCamera.describeCamera(manager, stream))
            if (stream != logical) append(VioCamera.describeCamera(manager, logical, "logical_"))
        }
    }

    /**
     * p_cam_imu, the IMU's origin in camera coordinates, from the live lens's reported pose.
     *
     * LENS_POSE_TRANSLATION is the lens's optical centre in metres, in the Android sensor (device)
     * axes, relative to whatever LENS_POSE_REFERENCE says. Only GYROSCOPE puts the origin at the
     * IMU: then t = (camera - gyro) in device axes, and the gyro seen from the camera is
     * R_cam_imu * (-t). PRIMARY_CAMERA is relative to the largest same-facing camera, which says
     * nothing about where the IMU is, and UNDEFINED / AUTOMOTIVE are not usable either; those
     * give zero.
     *
     * Zero means "not calibrated": the scanner then fits the lever arm itself, while any
     * non-zero value is trusted as is. So only the streaming lens's own gyro-referenced pose
     * (the maker's calibration) is sent; a guess never is. That lens is the pinned physical
     * camera, else the active physical camera, else the camera itself when it is not a
     * multi-camera. There is no fallback to the logical camera's pose when the physical one
     * reports none: that pose may belong to another lens, as the logical capture result's
     * focal length did.
     */
    private fun lensOffset(r: DoubleArray): DoubleArray {
        val zero = doubleArrayOf(0.0, 0.0, 0.0)
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val ids = listOfNotNull(plan?.pinnedPhysicalId ?: physicalId ?: cameraId)
        for (id in ids) {
            val c = try {
                manager.getCameraCharacteristics(id)
            } catch (e: Exception) {
                continue
            }
            val ref = c.get(CameraCharacteristics.LENS_POSE_REFERENCE)
            val t = c.get(CameraCharacteristics.LENS_POSE_TRANSLATION)
            val q = c.get(CameraCharacteristics.LENS_POSE_ROTATION)
            var note = ""
            if (q != null && q.size == 4) {
                // Shown for comparison only: the rotation from device axes to the lens's axes.
                val rq = quaternionMatrix(q)
                note = "; pose rotation as a matrix ${rq.joinToString(" ") { fmt(it) }}, " +
                    String.format(Locale.US, "%.1f deg from R_cam_imu", angleBetween(rq, r))
            }
            Log.i(TAG, "lens pose of camera $id: reference ${poseReferenceName(ref)}, translation ${t?.joinToString()}$note")
            if (t == null || t.size != 3) continue
            if (ref != CameraCharacteristics.LENS_POSE_REFERENCE_GYROSCOPE) {
                Log.i(TAG, "p_cam_imu = 0: camera $id's lens pose is not relative to the gyroscope")
                return zero
            }
            val norm = sqrt((t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).toDouble())
            if (norm > 0.25) {
                Log.w(TAG, "p_cam_imu = 0: camera $id's lens is ${norm} m from the gyroscope, not plausible")
                return zero
            }
            val p = DoubleArray(3) { i -> -(r[3 * i] * t[0] + r[3 * i + 1] * t[1] + r[3 * i + 2] * t[2]) }
            Log.i(TAG, "p_cam_imu from camera $id's lens pose (relative to the gyroscope): ${p.joinToString(" ") { fmt(it) }} m")
            return p
        }
        Log.i(TAG, "p_cam_imu = 0: no lens pose reported")
        return zero
    }

    private fun newRecorder(): DatasetRecorder {
        val root = File(getExternalFilesDir(null), "datasets")
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        var dir = File(root, stamp)
        var n = 2
        while (dir.exists()) dir = File(root, "$stamp-${n++}")
        Log.i(TAG, "dataset: recording to $dir")
        return DatasetRecorder(dir)
    }

    /** Ends the IMU feed of the current scan (logging its rates) and closes its recording. */
    private fun endRecording() {
        imu.endScan()
        recorder?.close()
        recorder = null
    }

    // ---------------------------------------------------------------- replay

    /**
     * Development aid: runs a folder of numbered JPEG frames through the scanner at 30 frames a
     * second instead of the camera.
     *   adb shell am start -n app.sfmscan/.MainActivity --es replay DIR --ef focal PIXELS
     * DIR is relative to the app's external files folder (/sdcard/Android/data/app.sfmscan/files),
     * which this creates, so the first run of a new install finds no frames: push them, run again.
     * A folder with a frames.csv is a recorded dataset (see DatasetRecorder) and is replayed with
     * its calibration and IMU data instead; `focal` is then ignored.
     */
    private fun startReplay(dir: String, focalPx: Float) {
        Native.reset()
        scanning = true
        setMode(Mode.SCANNING)
        val folder = File(dir).let { if (it.isAbsolute) it else File(getExternalFilesDir(null), dir) }
        if (File(folder, "frames.csv").exists()) {
            thread(name = "replay") { replayDataset(folder) }
            return
        }
        thread(name = "replay") {
            val files = folder.listFiles { f -> f.name.endsWith(".jpg") }?.sortedBy { it.name }.orEmpty()
            Log.i(TAG, "replay: ${files.size} frames from $folder")
            var started = false
            val cost = FrameCost()
            for (f in files) {
                if (!scanning) break  // stopped from the screen
                val t0 = SystemClock.elapsedRealtime()
                val bmp = BitmapFactory.decodeFile(f.path) ?: continue
                if (!started) {
                    val focal = if (focalPx > 0f) focalPx else 0.69f * bmp.width
                    Native.start(bmp.width, bmp.height, focal, focal, (bmp.width - 1) / 2f, (bmp.height - 1) / 2f, null, 0.0, 0.0, null)
                    started = true
                }
                cost.time { Native.processBitmap(bmp, 0f, 0f, 0f, -1.0) }
                bmp.recycle()
                val left = 33 - (SystemClock.elapsedRealtime() - t0)
                if (left > 0) Thread.sleep(left)
            }
            Log.i(TAG, "replay done: ${cost.summary()}")
            val st = IntArray(Native.STATUS_SIZE)
            if (Native.status(st)) Log.i(TAG, "replay result: ${st[1]} keyframes, ${st[2]} sparse, ${st[3]} dense points")
            runOnUiThread { if (scanning) stopScan() }
        }
    }

    /**
     * Per-frame processing cost of a replay: the time inside the scanner's frame call only (not
     * JPEG decoding, which live frames do not need), split by whether the frame added a
     * keyframe (keyframes triangulate and start bundle adjustment, the expensive frames).
     */
    private class FrameCost {
        private val all = ArrayList<Double>()
        private val key = ArrayList<Double>()
        private val rest = ArrayList<Double>()
        private val status = IntArray(Native.STATUS_SIZE)
        private var keyframes = 0

        val count get() = all.size

        /** Runs one frame through [process] and records its cost. */
        fun time(process: () -> Unit) {
            val t0 = System.nanoTime()
            process()
            val ms = (System.nanoTime() - t0) / 1e6
            val k = if (Native.status(status)) status[1] else keyframes
            all += ms
            (if (k > keyframes) key else rest) += ms
            keyframes = k
        }

        fun summary(): String {
            fun part(name: String, v: List<Double>): String {
                if (v.isEmpty()) return "$name: none"
                val sorted = v.sorted()
                return String.format(
                    Locale.US, "%s: %d frames, mean %.1f ms, median %.1f ms, p95 %.1f ms, worst %.1f ms",
                    name, v.size, v.average(), sorted[sorted.size / 2], sorted[((sorted.size - 1) * 0.95).toInt()], sorted.last(),
                )
            }
            return part("all frames", all) + "; " + part("frames that added a keyframe", key) + "; " +
                part("other frames", rest)
        }
    }

    /** Columns of a dataset's IMU file: times in ns and xyz triples. */
    private class Samples(val t: LongArray, val v: FloatArray) {
        val size get() = t.size
    }

    private fun readSamples(f: File): Samples {
        if (!f.exists()) return Samples(LongArray(0), FloatArray(0))
        val rows = f.readLines().filter { it.isNotBlank() && !it.startsWith("#") }.map { it.split(',') }
        return Samples(
            LongArray(rows.size) { rows[it][0].trim().toLong() },
            FloatArray(rows.size * 3) { rows[it / 3][1 + it % 3].trim().toFloat() },
        )
    }

    /**
     * Replays a recorded dataset as the live app would have run it: before each frame, the IMU
     * samples up to that frame's timestamp, then the frame, paced by the recorded timestamps
     * (or slower, if processing is slower), so the scanner's background work competes for the
     * CPU as it does live. Logs the per-frame cost (see FrameCost) and how far behind the
     * recorded timing the replay fell: live, a frame not finished in time makes the camera
     * drop the next ones, so a replay that runs late measures a load the phone would shed.
     */
    /**
     * A recording's focus distance and focal length for sfm::Config, read as the host replay
     * reads them: calib.txt's focus_distance_diopters and focal_length_mm when present, else the
     * median of frame_meta.csv's focus_distance_diopters and camera_info.txt's first focal length.
     * Diopters count as unknown (0) when calib.txt says the focus distance is uncalibrated.
     */
    private fun replayFocus(folder: File, calib: Map<String, String>): Pair<Double, Double> {
        fun num(s: String?) = s?.trim()?.split(Regex("\\s+"))?.firstOrNull()?.toDoubleOrNull()
        var d = num(calib["focus_distance_diopters"])
        if (d == null) {
            d = runCatching {
                val col = File(folder, "frame_meta.csv").readLines().firstOrNull()?.removePrefix("#")?.split(',')
                    ?.indexOf("focus_distance_diopters") ?: -1
                val v = File(folder, "frame_meta.csv").readLines().drop(1)
                    .mapNotNull { it.split(',').getOrNull(col)?.toDoubleOrNull() }.sorted()
                if (col < 0 || v.isEmpty()) null else v[v.size / 2]
            }.getOrNull()
        }
        if (calib["focus_distance_calibration"]?.trim() == "uncalibrated") d = 0.0
        val f = num(calib["focal_length_mm"]) ?: runCatching {
            File(folder, "camera_info.txt").readLines().firstOrNull { it.startsWith("focal_lengths_mm ") }
                ?.let { num(it.substringAfter(' ')) }
        }.getOrNull()
        Log.i(TAG, "replay focus: ${d ?: 0.0} dpt, lens ${f ?: 0.0} mm (to the scanner; 0 = unknown)")
        return (d ?: 0.0) to (f ?: 0.0)
    }

    private fun replayDataset(folder: File) {
        try {
            val calib = File(folder, "calib.txt").readLines().filter { it.isNotBlank() }
                .associate { it.trim().substringBefore(' ') to it.trim().substringAfter(' ', "") }
            fun nums(key: String) = calib[key]?.trim()?.split(Regex("\\s+"))?.map { it.toDouble() }
            val w = nums("width")!![0].toInt()
            val h = nums("height")!![0].toInt()
            val k = listOf("fx", "fy", "cx", "cy").map { nums(it)!![0].toFloat() }
            val r = nums("R_cam_imu")?.takeIf { it.size == 9 }?.toDoubleArray()
            val p = nums("p_cam_imu")?.takeIf { it.size == 3 }?.toDoubleArray() ?: doubleArrayOf(0.0, 0.0, 0.0)
            // Recordings without time_offset_lag were made before it was known.
            val td = (nums("time_offset")?.firstOrNull() ?: 0.0) +
                (if (calib["time_offset"] != null && calib["time_offset_lag"] == null) CAMERA_LAG_NS * 1e-9 else 0.0)
            val readout = runCatching {
                val rows = File(folder, "frame_meta.csv").readLines()
                val col = rows[0].removePrefix("#").split(',').indexOf("rolling_shutter_skew_ns")
                rows.drop(1).mapNotNull { it.split(',').getOrNull(col)?.toDoubleOrNull() }.sorted().let { it[it.size / 2] } * 1e-9
            }.getOrDefault(0.0)
            val clocksMatch = calib["timestamp_source"]?.trim() != "unknown"
            val gyro = readSamples(File(folder, "gyro.csv"))
            val accel = readSamples(File(folder, "accel.csv"))
            val grav = readSamples(File(folder, "gravity.csv"))
            val frames = File(folder, "frames.csv").readLines()
                .filter { it.isNotBlank() && !it.startsWith("#") }
                .map { it.split(',').let { c -> c[1].trim().toLong() to c[2].trim() } }
            val useImu = r != null && gyro.size > 0 && accel.size > 0 && clocksMatch
            if (!clocksMatch) Log.w(TAG, "replay: the recording's frame and IMU clocks differ; visual-only")
            Log.i(
                TAG,
                "replay dataset $folder: ${frames.size} frames, ${gyro.size} gyro, ${accel.size} accel, " +
                    "${grav.size} gravity samples; imu ${if (useImu) "on" else "off"}",
            )
            val (focusD, focalMm) = replayFocus(folder, calib)
            // Raw recordings: the frames' distortion about K, as the live scan would have passed it.
            val distortion = nums("distortion_opencv")?.takeIf { it.size == 5 }?.toDoubleArray()
            if (distortion != null) Log.i(TAG, "replay: raw frames, the scanner undistorts with ${distortion.joinToString(" ")}")
            Native.start(w, h, k[0], k[1], k[2], k[3], if (useImu) r + p + doubleArrayOf(td, readout) else null, focusD, focalMm, distortion)
            var gi = 0
            var ai = 0
            var ri = -1
            val cost = FrameCost()
            var late = 0
            var worstLateMs = 0.0
            var lastLateMs = 0.0
            val wall0 = SystemClock.elapsedRealtimeNanos()
            val t0 = frames.firstOrNull()?.first ?: 0L
            for ((tNs, name) in frames) {
                if (!scanning) break  // stopped from the screen
                val ahead = (tNs - t0) - (SystemClock.elapsedRealtimeNanos() - wall0)
                if (ahead > 0) {
                    Thread.sleep(ahead / 1_000_000, (ahead % 1_000_000).toInt())
                } else {
                    // Started after its recorded time (the JPEG decode of this frame comes on top).
                    lastLateMs = -ahead / 1e6
                    if (lastLateMs > FRAME_LATE_MS) late++
                    worstLateMs = max(worstLateMs, lastLateMs)
                }
                if (useImu) {
                    while (gi < gyro.size && gyro.t[gi] <= tNs) {
                        Native.addGyro(gyro.t[gi] * 1e-9, gyro.v[3 * gi], gyro.v[3 * gi + 1], gyro.v[3 * gi + 2])
                        gi++
                    }
                    while (ai < accel.size && accel.t[ai] <= tNs) {
                        Native.addAccel(accel.t[ai] * 1e-9, accel.v[3 * ai], accel.v[3 * ai + 1], accel.v[3 * ai + 2])
                        ai++
                    }
                }
                while (ri + 1 < grav.size && grav.t[ri + 1] <= tNs) ri++
                val up = FloatArray(3)
                if (r != null && ri >= 0) {
                    for (i in 0..2) up[i] = (0..2).sumOf { j -> r[3 * i + j] * grav.v[3 * ri + j] }.toFloat()
                }
                val bmp = BitmapFactory.decodeFile(File(folder, name).path) ?: continue
                if (bmp.width != w || bmp.height != h) Log.w(TAG, "replay: $name is ${bmp.width}x${bmp.height}, calib says ${w}x$h")
                cost.time { Native.processBitmap(bmp, up[0], up[1], up[2], if (clocksMatch) tNs * 1e-9 else -1.0) }
                bmp.recycle()
            }
            val wallS = (SystemClock.elapsedRealtimeNanos() - wall0) / 1e9
            val recordedS = ((frames.lastOrNull()?.first ?: t0) - t0) / 1e9
            Log.i(TAG, "replay done: ${cost.summary()}")
            Log.i(
                TAG,
                String.format(
                    Locale.US, "replay timing: %.1f s of recording replayed in %.1f s; %d of %d frames started more than " +
                        "%.0f ms after their recorded time, worst %.0f ms, last %.0f ms",
                    recordedS, wallS, late, cost.count, FRAME_LATE_MS, worstLateMs, lastLateMs,
                ),
            )
            val st = IntArray(Native.STATUS_SIZE)
            if (Native.status(st)) {
                Log.i(TAG, "replay result: ${cost.count} frames, ${st[1]} keyframes, ${st[2]} sparse, ${st[3]} dense points, inertial state ${st[7]}")
            }
        } catch (e: Exception) {
            Log.e(TAG, "replay of dataset $folder failed", e)
        }
        runOnUiThread { if (scanning) stopScan() }
    }

    // ---------------------------------------------------------------- export

    private fun savePly() {
        thread(name = "save") {
            val name = "sfm-scan-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()) + ".ply"
            val message = try {
                val tmp = File(cacheDir, "scan.ply")
                check(Native.savePly(tmp.path)) { "nothing to save" }
                val values = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, name)
                    put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                    put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                }
                val uri = checkNotNull(contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values))
                checkNotNull(contentResolver.openOutputStream(uri)).use { out ->
                    tmp.inputStream().use { it.copyTo(out) }
                }
                tmp.delete()
                "Saved to Downloads/$name"
            } catch (e: Exception) {
                Log.w(TAG, "save failed", e)
                "Could not save: ${e.message}"
            }
            runOnUiThread { Toast.makeText(this, message, Toast.LENGTH_LONG).show() }
        }
    }

    private companion object {
        const val TAG = "sfmscan"
        val ANALYSIS_SIZE = Size(640, 480)
        const val MIN_FEATURES = 150  // the scanner needs this many corners to start a map
        const val PREROLL_NS = 1_000_000_000L  // IMU data given to a scan from before its first frame
        // How much later than timestamp + exposure / 2 + skew / 2 the middle row is exposed on the
        // IMU clock. Measured on the Pixel 11 Pro's main camera (image motion against the gyro):
        // 3 to 6 ms, at 8 and at 33 ms exposure.
        const val CAMERA_LAG_NS = 4_400_000L
        const val FRAME_LATE_MS = 33.0  // a replayed frame later than this would have cost live frames
        const val PIN_WATCHDOG_MS = 5000L  // a pinned physical stream must deliver results by then
        const val STATUS_IMU_CHARS = 64  // the inertial status line: one line, cut with an ellipsis
        const val LOCK_RESULTS = 5  // capture results under the focus lock that the intrinsics are taken from
        const val LOCK_WAIT_NS = 1_000_000_000L  // how long a scan start waits for them
        const val EXPOSURE_STATUS_RESULTS = 300  // capture results between exposure status lines (10 s)

        fun flickerName(f: Int) = when (f) {
            CameraMetadata.STATISTICS_SCENE_FLICKER_NONE -> "none"
            CameraMetadata.STATISTICS_SCENE_FLICKER_50HZ -> "50hz"
            CameraMetadata.STATISTICS_SCENE_FLICKER_60HZ -> "60hz"
            else -> "$f"
        }

        /**
         * Brightness of the whole luma plane, every 8th pixel of every 8th row (4800 samples at
         * 640x480), through a 256-bin histogram [hist] (overwritten): what the exposure loop meters
         * (see ExposureLogic).
         */
        fun frameMeter(image: ImageProxy, hist: IntArray): Meter? {
            val plane = image.planes[0]
            val buf = plane.buffer
            val rs = plane.rowStride
            val ps = plane.pixelStride
            hist.fill(0)
            var n = 0
            val step = 8 * maxOf(1, image.width / 640)  // the same samples at any stream size
            var y = step / 2
            while (y < image.height) {
                var x = step / 2
                val row = y * rs
                while (x < image.width) {
                    hist[buf.get(row + x * ps).toInt() and 0xff]++
                    n++
                    x += step
                }
                y += step
            }
            return ExposureLogic.meterOf(hist, n)
        }
        val IDENTITY = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        /**
         * R_cam_imu, row-major: takes a vector in device (IMU) axes into camera axes, or null for
         * a camera with no fixed mounting (external).
         *
         * Device axes (Android sensor coordinate system): x right, y up, z out of the screen, for
         * the phone in its natural orientation. Camera axes: x right, y down, z forward in the
         * sensor image, i.e. the buffer as it comes from the camera.
         *
         * 1. Device -> U, the camera axes of the image as it looks when upright on the screen in
         *    the natural orientation. The upright image's y (down) is the device's -y. Then
         *      back camera:  looks out of the back, z_U = -z_dev, so x_U = y_U x z_U = +x_dev:
         *                    U = diag(1, -1, -1)
         *      front camera: looks at the user, z_U = +z_dev, so x_U = y_U x z_U = -x_dev (the
         *                    unmirrored image of someone facing the camera has their right on
         *                    its left): U = diag(-1, -1, 1)
         * 2. U -> sensor image S. SENSOR_ORIENTATION θ is the clockwise angle through which the
         *    sensor image must be turned to be upright, the same definition for both facings. In
         *    image coordinates (y down) a clockwise turn by θ is Rz(θ) = [[cos, -sin], [sin, cos]]
         *    (θ = 90 takes right (1, 0) to down (0, 1)), so v_U = Rz(θ) v_S and v_S = Rz(-θ) v_U.
         *
         * R_cam_imu = Rz(-θ) U. The usual back camera at θ = 90 gives [[0,-1,0],[-1,0,0],[0,0,-1]]:
         * the top of the phone (+y_dev) is the sensor image's left (-x), its right edge (+x_dev)
         * the sensor image's top (-y). For the back camera this is, for every θ, exactly the
         * gravity mapping the app used before (device -> upright image -> turned back by θ).
         */
        fun camFromDevice(sensorOrientation: Int, facing: Int): DoubleArray? {
            val u = when (facing) {
                CameraCharacteristics.LENS_FACING_BACK -> doubleArrayOf(1.0, -1.0, -1.0)
                CameraCharacteristics.LENS_FACING_FRONT -> doubleArrayOf(-1.0, -1.0, 1.0)
                else -> return null
            }
            // cos and sin of -θ, exact for multiples of 90 degrees.
            val (c, s) = when (((sensorOrientation % 360) + 360) % 360) {
                0 -> 1.0 to 0.0
                90 -> 0.0 to -1.0
                180 -> -1.0 to 0.0
                270 -> 0.0 to 1.0
                else -> return null
            }
            // Rz(-θ) * diag(u): column j of Rz scaled by u[j].
            return doubleArrayOf(
                c * u[0], -s * u[1], 0.0,
                s * u[0], c * u[1], 0.0,
                0.0, 0.0, u[2],
            )
        }

        /** Rotation matrix (row-major) of a unit quaternion given as (x, y, z, w). */
        fun quaternionMatrix(q: FloatArray): DoubleArray {
            val (x, y, z, w) = q.map { it.toDouble() }
            return doubleArrayOf(
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            )
        }

        /** Angle of the rotation taking b to a, degrees. */
        fun angleBetween(a: DoubleArray, b: DoubleArray): Double {
            var trace = 0.0
            for (i in 0 until 9) trace += a[i] * b[i]  // trace(a^T b)
            return Math.toDegrees(acos(((trace - 1) / 2).coerceIn(-1.0, 1.0)))
        }

        fun fmt(v: Double) = if (v == Math.rint(v) && kotlin.math.abs(v) < 1e6) v.toLong().toString()
            else String.format(Locale.US, "%.6g", v)

        fun facingName(f: Int) = when (f) {
            CameraCharacteristics.LENS_FACING_BACK -> "back"
            CameraCharacteristics.LENS_FACING_FRONT -> "front"
            CameraCharacteristics.LENS_FACING_EXTERNAL -> "external"
            else -> "unknown ($f)"
        }

        fun timestampSourceName(s: Int?) = when (s) {
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> "REALTIME"
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN -> "UNKNOWN"
            null -> "not reported"
            else -> "($s)"
        }

        fun poseReferenceName(r: Int?) = when (r) {
            CameraCharacteristics.LENS_POSE_REFERENCE_PRIMARY_CAMERA -> "PRIMARY_CAMERA"
            CameraCharacteristics.LENS_POSE_REFERENCE_GYROSCOPE -> "GYROSCOPE"
            2 -> "UNDEFINED"
            3 -> "AUTOMOTIVE"
            null -> "not reported (PRIMARY_CAMERA)"
            else -> "($r)"
        }
    }
}

/** A FrameLayout as tall as it is wide. */
private class SquareFrameLayout(context: Context) : FrameLayout(context) {
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, widthMeasureSpec)
    }
}

/** The shutter: a red disc that becomes a rounded square while recording. */
@SuppressLint("ViewConstructor")
private class RecordButton(context: Context) : View(context) {
    var recording = false
        set(value) {
            field = value
            invalidate()
        }
    private val ring = Paint().apply {
        isAntiAlias = true
        style = Paint.Style.STROKE
        color = Color.WHITE
    }
    private val fill = Paint().apply {
        isAntiAlias = true
        color = 0xFFE5484D.toInt()
    }

    init {
        isClickable = true
    }

    override fun onDraw(canvas: Canvas) {
        val cx = width / 2f
        val cy = height / 2f
        val r = minOf(cx, cy)
        ring.strokeWidth = r * 0.1f
        canvas.drawCircle(cx, cy, r * 0.92f, ring)
        if (recording) {
            val h = r * 0.38f
            canvas.drawRoundRect(cx - h, cy - h, cx + h, cy + h, r * 0.1f, r * 0.1f, fill)
        } else {
            canvas.drawCircle(cx, cy, r * 0.72f, fill)
        }
    }
}
