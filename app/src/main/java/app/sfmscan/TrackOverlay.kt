package app.sfmscan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import java.util.Locale
import kotlin.math.hypot

/**
 * Draws what the scanner knows on top of the camera preview.
 *
 * Every control point that should be in view is a circle ([Native.controlMarks]): large and thin while
 * its position is uncertain, small and thick once it is well known. Green: recognised in this
 * frame where the map puts it, turning red over [BAD_PX] pixels off, with a line from where it was
 * expected. Grey: not recognised in this frame. Small amber dots are candidates: corners
 * the surface does not explain yet. Blue triangles are the opaque surface; points behind it are not drawn.
 *
 * The preview underneath shows the upright camera image scaled to fill this view's width and
 * centred vertically; the features arrive in sensor-image pixels and are mapped the same way.
 */
class TrackOverlay(context: Context) : View(context) {
    private var pts: FloatArray? = null
    private var control: FloatArray? = null
    private var surface: FloatArray? = null
    private var imageW = 0
    private var imageH = 0
    private var rotation = 0
    private val fill = Paint().apply { color = 0x4D3C96E6 }
    private val edge = Paint().apply { color = 0x9978C8FF.toInt(); strokeWidth = 0.7f * resources.displayMetrics.density; isAntiAlias = true }
    private val pending = Paint().apply { color = 0xFFFFC043.toInt(); isAntiAlias = true }

    private val ring = Paint().apply { style = Paint.Style.STROKE; isAntiAlias = true }
    private val label = Paint().apply {
        color = 0xFFFFFFFF.toInt()
        isAntiAlias = true
        textSize = 12f * resources.displayMetrics.density
        setShadowLayer(4f, 0f, 1f, 0xFF000000.toInt())
    }

    /** Any thread. */
    fun update(points: FloatArray?, width: Int, height: Int, rotationDegrees: Int, controlMarks: FloatArray? = null,
               triangles: FloatArray? = null) {
        synchronized(this) {
            pts = points
            control = controlMarks
            surface = triangles
            imageW = width
            imageH = height
            rotation = rotationDegrees
        }
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val p: FloatArray
        val c: FloatArray?
        val tri: FloatArray?
        val w: Int
        val h: Int
        val rot: Int
        synchronized(this) {
            p = pts ?: return
            c = control
            tri = surface
            w = imageW
            h = imageH
            rot = rotation
        }
        if (w == 0 || h == 0) return
        val uprightW = if (rot % 180 == 0) w else h
        val uprightH = if (rot % 180 == 0) h else w
        val scale = width.toFloat() / uprightW
        val offY = (height - uprightH * scale) / 2f
        val r = 2.2f * resources.displayMetrics.density
        // Sensor image -> upright image -> this view.
        fun vx(x: Float, y: Float) = scale * when (rot) {
            90 -> h - 1 - y
            180 -> w - 1 - x
            270 -> y
            else -> x
        }
        fun vy(x: Float, y: Float) = offY + scale * when (rot) {
            90 -> x
            180 -> h - 1 - y
            270 -> w - 1 - x
            else -> y
        }
        if (tri != null && tri.size >= 6) {
            val n = tri.size / 6
            val v = FloatArray(12 * n)
            for (k in 0 until 3 * n) {
                v[2 * k] = vx(tri[2 * k], tri[2 * k + 1])
                v[2 * k + 1] = vy(tri[2 * k], tri[2 * k + 1])
            }
            canvas.drawVertices(Canvas.VertexMode.TRIANGLES, 6 * n, v, 0, null, 0, null, 0, null, 0, 0, fill)
            val e = FloatArray(12 * n)
            for (t in 0 until n) for (k in 0..2) {
                val a = 6 * t + 2 * k
                val b = 6 * t + 2 * ((k + 1) % 3)
                val o = 12 * t + 4 * k
                e[o] = v[a]; e[o + 1] = v[a + 1]; e[o + 2] = v[b]; e[o + 3] = v[b + 1]
            }
            canvas.drawLines(e, edge)
        }
        var i = 0
        while (i + 2 < p.size) {
            if (p[i + 2] <= 0.5f && (c == null || c.size <= Native.CONTROL_HEADER)) canvas.drawCircle(vx(p[i], p[i + 1]), vy(p[i], p[i + 1]), r * 0.7f, pending)
            i += 3
        }
        if (c == null || c.size < Native.CONTROL_HEADER) return
        val dp = resources.displayMetrics.density
        var j = Native.CONTROL_HEADER
        while (j + Native.CONTROL_STRIDE <= c.size) {
            val kind = c[j].toInt()
            val fx = vx(c[j + 3], c[j + 4])
            val fy = vy(c[j + 3], c[j + 4])
            if (kind == CANDIDATE) {
                canvas.drawCircle(fx, fy, 1.5f * dp, pending)
                j += Native.CONTROL_STRIDE
                continue
            }
            val confidence = c[j + 5]
            val radius = (7f - 5f * confidence) * dp
            ring.strokeWidth = (0.6f + 1.6f * confidence) * dp
            if (kind == FOLLOWED || kind == FOUND) {
                val off = hypot(c[j + 3] - c[j + 1], c[j + 4] - c[j + 2])
                val bad = ((off - GOOD_PX) / (BAD_PX - GOOD_PX)).coerceIn(0f, 1f)
                ring.color = if (bad == 0f) GOOD else Color.HSVToColor(floatArrayOf(140f * (1f - bad), 0.8f, 1f))
                if (bad > 0f) canvas.drawLine(vx(c[j + 1], c[j + 2]), vy(c[j + 1], c[j + 2]), fx, fy, ring)
            } else {
                ring.color = 0x99B0B0B0.toInt()
            }
            canvas.drawCircle(fx, fy, radius, ring)
            j += Native.CONTROL_STRIDE
        }
        if (c[1] > 0f) {
            val px = if (c[3] >= 0f) String.format(Locale.US, ", %.1f px off", c[3]) else ""
            val d = resources.displayMetrics.density
            canvas.drawText("Known points found: ${(100 * c[2] / c[1]).toInt()}%$px", 12 * d, height - 12 * d, label)
        }
    }

    private companion object {
        const val CANDIDATE = 4
        const val FOUND = 1
        const val FOLLOWED = 0
        const val GOOD = 0xFF41E08A.toInt()
        const val GOOD_PX = 2.5f
        const val BAD_PX = 10f
    }
}
