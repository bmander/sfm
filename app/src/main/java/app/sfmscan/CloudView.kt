package app.sfmscan

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import android.view.MotionEvent
import android.view.View
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Shows the model as it is built: coloured points, the camera path and the camera's current
 * frustum. The view keeps the model framed as it grows; drag to orbit around the gravity axis,
 * pinch to zoom, drag with two fingers to pan. A tap switches from the opaque surface (the
 * triangles between confident control points) with the video's images on it to the plain surface,
 * and then to the dense points if there are any (Config::dense; off in the app).
 *
 * Draws on demand: call requestRender() when the model may have changed.
 *
 * Once the scanner reports the model in metres, [scaleBar] is kept sized for the current view.
 */
class CloudView(context: Context) : GLSurfaceView(context), GLSurfaceView.Renderer {

    // View state, written by touch on the UI thread and read on the GL thread.
    @Volatile private var yaw = 0f
    @Volatile private var pitch = DEFAULT_PITCH
    @Volatile private var zoom = 1f
    @Volatile private var panX = 0f  // in model radii, along the view's right and up
    @Volatile private var panY = 0f

    /** Shown while the model is metric. */
    var scaleBar: ScaleBar? = null

    // GL thread state.
    private var program = 0
    private var uMvp = 0
    private var uPointScale = 0
    private var vboLines = 0
    private var lineCount = 0
    private var meshProgram = 0
    private var uMeshMvp = 0
    private var vboMesh = 0
    private var meshCount = 0
    private var meshVersion = -1L

    private var uTextured = 0
    private var photoArray = 0
    private val photoHeld = IntArray(PHOTOS) { -1 }  // keyframe of the image at each place on the GPU
    private val photoBuffer = ByteBuffer.allocateDirect(PHOTO_W * PHOTO_H * 2)

    /** What is shown, a tap moves on: the textured surface, the plain surface (both with the sparse
     * points), all the dense points. */
    @Volatile private var shown = TEXTURED
    @Volatile private var hasDense = false
    private var lastId = Long.MIN_VALUE

    /**
     * One point set of the model on the GPU: the sparse points (key -1) or one keyframe's dense
     * points. Its vertices are uploaded only when [version] changes; [model] (world from the
     * set's coordinates) is refreshed with every snapshot, so a rescale of the map costs 64
     * bytes per set, not a re-upload.
     */
    private class Chunk(val vbo: Int) {
        var version = Long.MIN_VALUE
        var count = 0
        var seen = 0
        val model = FloatArray(16)
    }
    private val chunks = HashMap<Int, Chunk>()
    private val drawList = ArrayList<Chunk>()  // in chunk-table order
    private var tableGeneration = 0
    private val chunkMvp = FloatArray(16)

    // Frame-time log (see logFrameTime).
    private val frameMs = FloatArray(FRAME_LOG_EVERY)
    private var frameN = 0
    private var uploadedBytes = 0L
    @Volatile private var viewW = 1
    @Volatile private var viewH = 1
    private val meta = FloatArray(Native.META_SIZE)
    private val center = FloatArray(3)
    private var radius = 0f
    private var metric = false
    private val view = FloatArray(16)
    private val proj = FloatArray(16)
    private val mvp = FloatArray(16)

    init {
        setEGLContextClientVersion(3)
        setRenderer(this)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun resetView() {
        yaw = 0f
        pitch = DEFAULT_PITCH
        zoom = 1f
        panX = 0f
        panY = 0f
        requestRender()
    }

    // ---------------------------------------------------------------- rendering

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        program = link(VERTEX_SHADER, FRAGMENT_SHADER)
        uMvp = GLES30.glGetUniformLocation(program, "uMvp")
        uPointScale = GLES30.glGetUniformLocation(program, "uPointScale")
        meshProgram = link(MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER)
        uMeshMvp = GLES30.glGetUniformLocation(meshProgram, "uMvp")
        uTextured = GLES30.glGetUniformLocation(meshProgram, "uTextured")
        val tex = IntArray(1)
        GLES30.glGenTextures(1, tex, 0)
        photoArray = tex[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, photoArray)
        GLES30.glTexStorage3D(GLES30.GL_TEXTURE_2D_ARRAY, 1, GLES30.GL_RGB565, PHOTO_W, PHOTO_H, PHOTOS)
        for (p in listOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER))
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, p, GLES30.GL_LINEAR)
        for (p in listOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T))
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D_ARRAY, p, GLES30.GL_CLAMP_TO_EDGE)
        photoHeld.fill(-1)
        val ids = IntArray(2)
        GLES30.glGenBuffers(2, ids, 0)
        vboLines = ids[0]
        vboMesh = ids[1]
        meshCount = 0
        meshVersion = -1L
        lineCount = 0
        lastId = Long.MIN_VALUE
        // A new GL context: the old buffer names are gone with the old one.
        chunks.clear()
        drawList.clear()
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glClearColor(0.055f, 0.06f, 0.075f, 1f)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width.coerceAtLeast(1)
        viewH = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewW, viewH)
    }

    override fun onDrawFrame(gl: GL10?) {
        val t0 = System.nanoTime()
        val id = Native.acquireSnapshot(meta)
        val nLines = meta[1].toInt()
        val newScan = (id ushr 32) != (lastId ushr 32)
        if (newScan) dropChunks()
        if (id != lastId) {
            lastId = id
            syncChunks()
        }
        val mv = Native.meshVersion()
        if (newScan || mv != meshVersion) {
            meshVersion = mv
            val m = Native.meshBuffer()
            meshCount = if (m == null) 0 else m.capacity() / MESH_VERTEX_BYTES
            if (m != null) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboMesh)
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, m.capacity(), m, GLES30.GL_DYNAMIC_DRAW)
            }
            syncPhotos(newScan)
        }
        val lines = Native.linesBuffer()
        lineCount = if (lines == null) 0 else nLines
        if (lines != null) {
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboLines)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, nLines * VERTEX_BYTES, lines, GLES30.GL_STREAM_DRAW)
        }

        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        val pointCount = drawList.sumOf { it.count }
        if (pointCount == 0 && lineCount == 0) {
            radius = 0f
            scaleBar?.update(0f)
            return
        }

        // Ease towards the model's centre and size so the framing follows the model as it grows.
        // At the switch to metric the scanner moves the whole model into a new frame (metres,
        // z up), and if it later withdraws metric (the IMU contradicting the scale) the model
        // goes back to its old units until re-alignment; either switch jumps to the new framing
        // instead of gliding across, and the scale bar follows meta[10] every frame. Nothing here
        // latches metric. Later refinements of the
        // scale are small similarities: easing through them is fine, and nothing else here is
        // kept in model units (zoom is relative, pan is in model radii).
        val targetRadius = meta[5]
        val nowMetric = meta[10] > 0.5f
        val reframe = nowMetric != metric
        metric = nowMetric
        if (newScan || reframe || radius <= 0f) {
            for (i in 0..2) center[i] = meta[2 + i]
            radius = targetRadius
        } else {
            for (i in 0..2) center[i] += (meta[2 + i] - center[i]) * EASE
            radius += (targetRadius - radius) * EASE
            val off = hypot(hypot(meta[2] - center[0], meta[3] - center[1]), meta[4] - center[2])
            if (off > 0.002f * radius || kotlin.math.abs(targetRadius - radius) > 0.002f * radius) requestRender()
        }

        // Orbit basis: `up` is gravity-up; `fwd` is the first camera's viewing direction, levelled.
        // That holds before metric, when the model is in the first keyframe's camera frame. Once
        // metric (z up) +z is vertical, so `fwd` falls back to the model's y axis, levelled: a
        // fixed but arbitrary heading, so the view may turn once at the switch.
        val up = normalized(floatArrayOf(meta[6], meta[7], meta[8]))
        var fwd = levelled(floatArrayOf(0f, 0f, 1f), up)
        if (length(fwd) < 0.2f) fwd = levelled(floatArrayOf(0f, 1f, 0f), up)
        fwd = normalized(fwd)
        val right = cross(fwd, up)
        val cp = cos(pitch)
        val sp = sin(pitch)
        val cy = cos(yaw)
        val sy = sin(yaw)
        // Unit vector from the target to the eye.
        val dir = FloatArray(3) { cp * (-fwd[it] * cy + right[it] * sy) + sp * up[it] }
        val viewRight = normalized(cross(up, dir))
        val viewUp = cross(dir, viewRight)
        val dist = radius * framing() / zoom
        val target = FloatArray(3) { center[it] + (viewRight[it] * panX + viewUp[it] * panY) * radius }
        Matrix.setLookAtM(
            view, 0,
            target[0] + dir[0] * dist, target[1] + dir[1] * dist, target[2] + dir[2] * dist,
            target[0], target[1], target[2],
            up[0], up[1], up[2],
        )
        Matrix.perspectiveM(proj, 0, FOV_DEG, viewW.toFloat() / viewH, dist * 0.02f, dist * 40f + radius * 20f)
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        // Point size in pixels = world size * focal length in pixels / depth. Sized a little over
        // the spacing of the dense points so surfaces close up.
        val spacing = if (meta[9] > 0f) meta[9] else radius * 0.01f
        val focalPx = viewH / (2f * tan(Math.toRadians(FOV_DEG / 2.0)).toFloat())
        GLES30.glUniform1f(uPointScale, spacing * 1.5f * focalPx)
        // A metre at the orbit target's depth spans focalPx / dist pixels.
        scaleBar?.update(if (meta[10] > 0.5f) focalPx / dist else 0f)
        // Each point set with its own model matrix; the point size needs nothing per set, since
        // gl_Position.w is the eye depth whatever the model matrix scales.
        val surface = shown != DENSE && meshCount > 0
        if (surface) {
            GLES30.glUseProgram(meshProgram)
            GLES30.glUniformMatrix4fv(uMeshMvp, 1, false, mvp, 0)
            GLES30.glUniform1f(uTextured, if (shown == TEXTURED) 1f else 0f)
            drawMesh()
            GLES30.glUseProgram(program)
            GLES30.glUniform1f(uPointScale, spacing * focalPx)
        }
        for ((key, c) in chunks) {
            if (c.count == 0 || (surface && key >= 0)) continue
            Matrix.multiplyMM(chunkMvp, 0, mvp, 0, c.model, 0)
            GLES30.glUniformMatrix4fv(uMvp, 1, false, chunkMvp, 0)
            draw(c.vbo, GLES30.GL_POINTS, c.count)
        }
        if (lineCount > 0) {
            GLES30.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
            GLES30.glLineWidth(3f)
            draw(vboLines, GLES30.GL_LINES, lineCount)
        }
        logFrameTime(t0, pointCount)
    }

    /**
     * Brings the GPU copies in line with the pinned snapshot's chunk table: uploads sets that are
     * new or have a new version, takes every set's model matrix, deletes sets that are gone.
     */
    private fun syncChunks() {
        drawList.clear()
        val table = Native.chunkTable()?.order(ByteOrder.nativeOrder())
        val n = if (table == null) 0 else table.capacity() / Native.CHUNK_RECORD_BYTES
        val gen = ++tableGeneration
        for (i in 0 until n) {
            val base = i * Native.CHUNK_RECORD_BYTES
            val key = table!!.getInt(base)
            val count = table.getInt(base + 4)
            val version = table.getLong(base + 8)
            val c = chunks.getOrPut(key) {
                val ids = IntArray(1)
                GLES30.glGenBuffers(1, ids, 0)
                Chunk(ids[0])
            }
            if (c.version != version || c.count != count) {
                val buf = if (count > 0) Native.chunkBuffer(i) else null
                c.count = if (buf == null) 0 else count
                if (buf != null) {
                    GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, c.vbo)
                    GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, count * VERTEX_BYTES, buf, GLES30.GL_STATIC_DRAW)
                    uploadedBytes += count.toLong() * VERTEX_BYTES
                }
                c.version = version
            }
            for (j in 0 until 16) c.model[j] = table.getFloat(base + 16 + 4 * j)
            c.seen = gen
            drawList.add(c)
        }
        hasDense = chunks.any { it.key >= 0 && it.value.seen == gen }
        val gone = chunks.entries.filter { it.value.seen != gen }
        for (e in gone) {
            GLES30.glDeleteBuffers(1, intArrayOf(e.value.vbo), 0)
            chunks.remove(e.key)
        }
    }

    private fun dropChunks() {
        if (chunks.isNotEmpty()) GLES30.glDeleteBuffers(chunks.size, chunks.values.map { it.vbo }.toIntArray(), 0)
        chunks.clear()
        drawList.clear()
    }

    /**
     * Every [FRAME_LOG_EVERY] drawn frames, logs the CPU time of onDrawFrame (p50/p90; GL calls
     * are queued, so GPU time is not in it), the number of point sets and points, and the bytes
     * uploaded since the last line.
     */
    private fun logFrameTime(t0: Long, points: Int) {
        frameMs[frameN++] = (System.nanoTime() - t0) / 1e6f
        if (frameN < FRAME_LOG_EVERY) return
        frameN = 0
        val sorted = frameMs.sortedArray()
        Log.i(
            TAG,
            "cloud view: onDrawFrame p50 %.2f ms p90 %.2f ms over %d frames; %d point sets, %d points; uploaded %.1f MB".format(
                sorted[FRAME_LOG_EVERY / 2], sorted[FRAME_LOG_EVERY * 9 / 10], FRAME_LOG_EVERY, drawList.size, points,
                uploadedBytes / 1048576.0,
            ),
        )
        uploadedBytes = 0
    }

    /** Eye distance, in model radii, at which the model fits the narrower side of the view. */
    private fun framing(): Float {
        val aspect = viewW.toFloat() / viewH
        return FIT_MARGIN / (tan(Math.toRadians(FOV_DEG / 2.0)).toFloat() * minOf(1f, aspect))
    }

    private fun draw(vbo: Int, mode: Int, count: Int) {
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, VERTEX_BYTES, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 4, GLES30.GL_UNSIGNED_BYTE, true, VERTEX_BYTES, 12)
        GLES30.glDrawArrays(mode, 0, count)
    }

    private fun drawMesh() {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, photoArray)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboMesh)
        for (i in 0..3) GLES30.glEnableVertexAttribArray(i)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, MESH_VERTEX_BYTES, 0)
        GLES30.glVertexAttribPointer(1, 4, GLES30.GL_UNSIGNED_BYTE, true, MESH_VERTEX_BYTES, 12)
        GLES30.glVertexAttribPointer(2, 3, GLES30.GL_FLOAT, false, MESH_VERTEX_BYTES, 16)
        GLES30.glVertexAttribPointer(3, 1, GLES30.GL_FLOAT, false, MESH_VERTEX_BYTES, 28)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, meshCount)
        GLES30.glDisableVertexAttribArray(2)
        GLES30.glDisableVertexAttribArray(3)
    }

    /** Uploads the images the new surface uses that are not on the GPU yet. */
    private fun syncPhotos(newScan: Boolean) {
        if (newScan) photoHeld.fill(-1)
        val want = Native.meshPhotos() ?: return
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D_ARRAY, photoArray)
        for (i in 0 until minOf(want.size, PHOTOS)) {
            if (want[i] < 0 || want[i] == photoHeld[i]) continue
            photoBuffer.position(0)
            if (!Native.meshPhoto(i, PHOTO_W, PHOTO_H, photoBuffer)) continue
            GLES30.glTexSubImage3D(
                GLES30.GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, PHOTO_W, PHOTO_H, 1,
                GLES30.GL_RGB, GLES30.GL_UNSIGNED_SHORT_5_6_5, photoBuffer,
            )
            photoHeld[i] = want[i]
            uploadedBytes += PHOTO_W * PHOTO_H * 2L
        }
    }

    private fun link(vertex: String, fragment: String): Int {
        val p = GLES30.glCreateProgram()
        for ((type, src) in listOf(GLES30.GL_VERTEX_SHADER to vertex, GLES30.GL_FRAGMENT_SHADER to fragment)) {
            val s = GLES30.glCreateShader(type)
            GLES30.glShaderSource(s, src)
            GLES30.glCompileShader(s)
            val ok = IntArray(1)
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0)
            if (ok[0] == 0) Log.e(TAG, "shader: " + GLES30.glGetShaderInfoLog(s))
            GLES30.glAttachShader(p, s)
        }
        GLES30.glLinkProgram(p)
        val ok = IntArray(1)
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) Log.e(TAG, "program: " + GLES30.glGetProgramInfoLog(p))
        return p
    }

    // ---------------------------------------------------------------- touch

    private var lastX = 0f
    private var lastY = 0f
    private var lastSpan = 0f
    private var pointers = 0
    private var downX = 0f
    private var downY = 0f
    private var tap = false

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val count = e.pointerCount
        // Centroid and spread of the fingers still down.
        var cx = 0f
        var cy = 0f
        var n = 0
        val lifting = if (e.actionMasked == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
        for (i in 0 until count) {
            if (i == lifting) continue
            cx += e.getX(i)
            cy += e.getY(i)
            n++
        }
        if (e.actionMasked == MotionEvent.ACTION_DOWN) {
            downX = e.x
            downY = e.y
            tap = true
        } else if (e.actionMasked == MotionEvent.ACTION_POINTER_DOWN || hypot(e.x - downX, e.y - downY) > 12f * resources.displayMetrics.density) {
            tap = false
        }
        if (e.actionMasked == MotionEvent.ACTION_UP && tap && e.eventTime - e.downTime < 250) {
            shown = (shown + 1) % (if (hasDense) 3 else 2)
            requestRender()
        }
        if (n == 0) return true
        cx /= n
        cy /= n
        var span = 0f
        for (i in 0 until count) {
            if (i == lifting) continue
            span += hypot(e.getX(i) - cx, e.getY(i) - cy)
        }
        span /= n

        if (e.actionMasked != MotionEvent.ACTION_MOVE || n != pointers) {
            // A finger went down or up: restart from here so the view does not jump.
            pointers = n
        } else if (n == 1) {
            yaw -= (cx - lastX) * ORBIT_RATE
            pitch = (pitch + (cy - lastY) * ORBIT_RATE).coerceIn(-1.45f, 1.45f)
        } else {
            if (lastSpan > 1f && span > 1f) zoom = (zoom * span / lastSpan).coerceIn(0.2f, 40f)
            // Move the model with the fingers: pixels -> model radii at the target's depth.
            val k = 2f * tan(Math.toRadians(FOV_DEG / 2.0)).toFloat() * framing() / zoom / height
            panX -= (cx - lastX) * k
            panY += (cy - lastY) * k
        }
        lastX = cx
        lastY = cy
        lastSpan = span
        requestRender()
        return true
    }

    private companion object {
        const val TAG = "sfmscan"
        const val VERTEX_BYTES = 16
        const val MESH_VERTEX_BYTES = 32
        const val PHOTOS = 64  // sfm::Mesh::kPhotos
        const val PHOTO_W = 640
        const val PHOTO_H = 480
        const val TEXTURED = 0
        const val DENSE = 2
        const val FOV_DEG = 50f
        const val FIT_MARGIN = 1.15f
        const val EASE = 0.15f
        const val DEFAULT_PITCH = 0.5f
        const val ORBIT_RATE = 0.007f
        const val FRAME_LOG_EVERY = 300

        const val VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
uniform mat4 uMvp;
uniform float uPointScale;
out vec4 vCol;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
  gl_PointSize = clamp(uPointScale / gl_Position.w, 2.0, 28.0);
  vCol = aCol;
}
"""
        // Triangles lit from the viewer by the angle they face it at, so their shape shows.
        const val MESH_VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
layout(location = 2) in vec3 aPhotoPos;  // homogeneous, so that it is right in perspective
layout(location = 3) in float aPhoto;
uniform mat4 uMvp;
out vec4 vCol;
out vec3 vPos;
out vec3 vPhotoPos;
flat out float vPhoto;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
  vPos = gl_Position.xyw;
  vPhotoPos = aPhotoPos;
  vPhoto = aPhoto;
  vCol = aCol;
}
"""
        const val MESH_FRAGMENT_SHADER = """#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec4 vCol;
in vec3 vPos;
in vec3 vPhotoPos;
flat in float vPhoto;
uniform sampler2DArray uPhotos;
uniform float uTextured;
out vec4 color;
void main() {
  vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
  vec3 photo = texture(uPhotos, vec3(vPhotoPos.xy / vPhotoPos.z, max(vPhoto, 0.0))).rgb;
  vec3 plain = vCol.rgb * (0.4 + 0.75 * abs(n.z));
  color = vec4(uTextured > 0.5 && vPhoto >= 0.0 ? photo : plain, 1.0);
}
"""
        const val FRAGMENT_SHADER = """#version 300 es
precision mediump float;
in vec4 vCol;
out vec4 color;
void main() { color = vec4(vCol.rgb, 1.0); }  // dense points carry their support count in alpha
"""

        fun length(v: FloatArray) = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

        fun normalized(v: FloatArray): FloatArray {
            val l = length(v)
            return if (l < 1e-9f) floatArrayOf(-1f, 0f, 0f) else floatArrayOf(v[0] / l, v[1] / l, v[2] / l)
        }

        fun cross(a: FloatArray, b: FloatArray) = floatArrayOf(
            a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
        )

        /** v with its component along the unit vector `up` removed. */
        fun levelled(v: FloatArray, up: FloatArray): FloatArray {
            val d = v[0] * up[0] + v[1] * up[1] + v[2] * up[2]
            return floatArrayOf(v[0] - d * up[0], v[1] - d * up[1], v[2] - d * up[2])
        }
    }
}

/**
 * A scale bar for the model view: a round length (1, 2 or 5 times a power of ten) drawn about as
 * long as it appears at the centre of the model, which is where the view orbits and zooms.
 * Hidden while [update] is given 0 (the model's scale is not known).
 */
class ScaleBar(context: Context) : View(context) {
    @Volatile private var pxPerMetre = 0f
    private val density = resources.displayMetrics.density
    private val line = Paint().apply {
        isAntiAlias = true
        color = Color.WHITE
        strokeWidth = 2f * density
        strokeCap = Paint.Cap.ROUND
        setShadowLayer(3f, 0f, 1f, Color.BLACK)
    }
    private val label = Paint().apply {
        isAntiAlias = true
        color = Color.WHITE
        textSize = 13f * density
        setShadowLayer(4f, 0f, 1f, Color.BLACK)
    }

    /** Pixels per metre at the model's centre, 0 to hide. Any thread. */
    fun update(pixelsPerMetre: Float) {
        val old = pxPerMetre
        if (pixelsPerMetre == old || (old > 0f && kotlin.math.abs(pixelsPerMetre - old) < 0.003f * old)) return
        pxPerMetre = pixelsPerMetre
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val ppm = pxPerMetre
        if (ppm <= 0f || width == 0) return
        // The longest round length that fits in maxPx.
        val maxPx = minOf(width - 8f * density, 140f * density)
        val maxMetres = maxPx / ppm
        val decade = 10.0.pow(floor(log10(maxMetres.toDouble())))
        val metres = listOf(5.0, 2.0, 1.0).map { it * decade }.first { it <= maxMetres }
        val px = (metres * ppm).toFloat()
        val x0 = 4f * density
        val y = height - 6f * density
        val tick = 5f * density
        canvas.drawLine(x0, y, x0 + px, y, line)
        canvas.drawLine(x0, y - tick, x0, y, line)
        canvas.drawLine(x0 + px, y - tick, x0 + px, y, line)
        canvas.drawText(lengthLabel(metres), x0, y - tick - 4f * density, label)
    }

    private companion object {
        fun lengthLabel(m: Double): String = when {
            m >= 1.0 -> "${round(m)} m"
            m >= 0.01 -> "${round(m * 100)} cm"
            else -> "${round(m * 1000)} mm"
        }

        /** 1, 2 or 5 times a power of ten, without float noise ("0.2", "50"). */
        fun round(v: Double): String =
            if (v >= 1) Math.round(v).toString() else java.math.BigDecimal(v).round(java.math.MathContext(1)).toPlainString()
    }
}
