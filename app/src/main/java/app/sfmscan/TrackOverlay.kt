package app.sfmscan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import java.util.Locale
import kotlin.math.hypot

/**
 * Draws the features the scanner is following on top of the camera preview: green once a
 * feature has a 3D point, amber while it is still waiting for parallax.
 *
 * On top of them the control points ([Native.controlMarks]): map points from earlier in the scan,
 * drawn where they were found. A ring is green when that is where the map says, turning red over
 * [BAD_PX] pixels, with a line from where it was expected; a faint hollow ring is a point that
 * should be in view but was not found there. Lines all over the picture mean the scan has drifted
 * off its own map.
 *
 * The preview underneath shows the upright camera image scaled to fill this view's width and
 * centred vertically; the features arrive in sensor-image pixels and are mapped the same way.
 */
class TrackOverlay(context: Context) : View(context) {
    private var pts: FloatArray? = null
    private var control: FloatArray? = null
    private var imageW = 0
    private var imageH = 0
    private var rotation = 0
    private val mapped = Paint().apply { color = 0xFF41E08A.toInt(); isAntiAlias = true }
    private val pending = Paint().apply { color = 0xFFFFC043.toInt(); isAntiAlias = true }

    private val ring = Paint().apply { style = Paint.Style.STROKE; isAntiAlias = true }
    private val label = Paint().apply {
        color = 0xFFFFFFFF.toInt()
        isAntiAlias = true
        textSize = 12f * resources.displayMetrics.density
        setShadowLayer(4f, 0f, 1f, 0xFF000000.toInt())
    }

    /** Any thread. */
    fun update(points: FloatArray?, width: Int, height: Int, rotationDegrees: Int, controlMarks: FloatArray? = null) {
        synchronized(this) {
            pts = points
            control = controlMarks
            imageW = width
            imageH = height
            rotation = rotationDegrees
        }
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val p: FloatArray
        val c: FloatArray?
        val w: Int
        val h: Int
        val rot: Int
        synchronized(this) {
            p = pts ?: return
            c = control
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
        var i = 0
        while (i + 2 < p.size) {
            canvas.drawCircle(vx(p[i], p[i + 1]), vy(p[i], p[i + 1]), r, if (p[i + 2] > 0.5f) mapped else pending)
            i += 3
        }
        if (c == null || c.size < Native.CONTROL_HEADER) return
        ring.strokeWidth = 1.2f * resources.displayMetrics.density
        var j = Native.CONTROL_HEADER
        while (j + Native.CONTROL_STRIDE <= c.size) {
            val kind = c[j].toInt()
            val ax = vx(c[j + 1], c[j + 2])
            val ay = vy(c[j + 1], c[j + 2])
            val off = hypot(c[j + 3] - c[j + 1], c[j + 4] - c[j + 2])
            if (kind == MISSED) {
                ring.color = 0x66FFFFFF
                canvas.drawCircle(ax, ay, 1.6f * r, ring)
            } else if (kind == FOUND || off > GOOD_PX) {
                // Points followed all along and where they should be are the green dots already.
                val bad = ((off - GOOD_PX) / (BAD_PX - GOOD_PX)).coerceIn(0f, 1f)
                ring.color = Color.HSVToColor(floatArrayOf(140f * (1f - bad), 0.8f, 1f))
                val fx = vx(c[j + 3], c[j + 4])
                val fy = vy(c[j + 3], c[j + 4])
                canvas.drawLine(ax, ay, fx, fy, ring)
                canvas.drawCircle(fx, fy, 1.6f * r, ring)
            }
            j += Native.CONTROL_STRIDE
        }
        if (c[1] > 0f) {
            val px = if (c[3] >= 0f) String.format(Locale.US, ", %.1f px off", c[3]) else ""
            val d = resources.displayMetrics.density
            canvas.drawText("Known points found: ${(100 * c[2] / c[1]).toInt()}%$px", 12 * d, height - 12 * d, label)
        }
    }

    private companion object {
        const val FOUND = 1
        const val MISSED = 2
        const val GOOD_PX = 2.5f
        const val BAD_PX = 10f
    }
}
