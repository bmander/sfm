package app.sfmscan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View

/**
 * Draws the features the scanner is following on top of the camera preview: green once a
 * feature has a 3D point, amber while it is still waiting for parallax.
 *
 * The preview underneath shows the upright camera image scaled to fill this view's width and
 * centred vertically; the features arrive in sensor-image pixels and are mapped the same way.
 */
class TrackOverlay(context: Context) : View(context) {
    private var pts: FloatArray? = null
    private var imageW = 0
    private var imageH = 0
    private var rotation = 0
    private val mapped = Paint().apply { color = 0xFF41E08A.toInt(); isAntiAlias = true }
    private val pending = Paint().apply { color = 0xFFFFC043.toInt(); isAntiAlias = true }

    /** Any thread. */
    fun update(points: FloatArray?, width: Int, height: Int, rotationDegrees: Int) {
        synchronized(this) {
            pts = points
            imageW = width
            imageH = height
            rotation = rotationDegrees
        }
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val p: FloatArray
        val w: Int
        val h: Int
        val rot: Int
        synchronized(this) {
            p = pts ?: return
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
        var i = 0
        while (i + 2 < p.size) {
            val x = p[i]
            val y = p[i + 1]
            // Sensor image -> upright image.
            val ux: Float
            val uy: Float
            when (rot) {
                90 -> { ux = h - 1 - y; uy = x }
                180 -> { ux = w - 1 - x; uy = h - 1 - y }
                270 -> { ux = y; uy = w - 1 - x }
                else -> { ux = x; uy = y }
            }
            canvas.drawCircle(ux * scale, uy * scale + offY, r, if (p[i + 2] > 0.5f) mapped else pending)
            i += 3
        }
    }
}
