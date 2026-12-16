package app.sfmscan

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Process
import android.util.Log
import androidx.camera.core.ImageProxy
import java.io.File
import kotlin.concurrent.thread

/**
 * The scan's frames, at the camera's full analysis resolution, as an H.264 MP4 ([file]), with
 * [csv] listing each video frame's sensor timestamp: a line "#video WIDTH HEIGHT", then
 * "#index,timestamp_ns" rows, index in presentation order. Frames are encoded exactly as the camera gave them to the tracker (the tracker sees them
 * shrunk by a whole factor; see Native.downscaleYuv), so each video frame is one recorded frame at
 * a larger size.
 *
 * The camera thread copies a frame into a free encoder input (none free: the frame is left out of
 * the video, counted, and absent from the csv); this encoder's own thread writes the output.
 * No B-frames, a sync frame every second.
 */
class VideoEncoder(private val file: File, private val csv: File, val width: Int, val height: Int, bitRate: Int) {
    private val codec: MediaCodec
    private val lock = Any()
    private var closed = false
    private var lastPtsUs = Long.MIN_VALUE
    private var dropped = 0
    private val ptsToNs = HashMap<Long, Long>()  // guarded by lock
    private val writer: Thread

    init {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
            setInteger(MediaFormat.KEY_FRAME_RATE, 30)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
        }
        val name = MediaCodecList(MediaCodecList.REGULAR_CODECS).findEncoderForFormat(format)
            ?: throw IllegalStateException("no H.264 encoder for ${width}x$height")
        codec = MediaCodec.createByCodecName(name)
        // High profile when the encoder has it: smaller than baseline for the same quality.
        val caps = codec.codecInfo.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
        if (caps.profileLevels.any { it.profile == MediaCodecInfo.CodecProfileLevel.AVCProfileHigh }) {
            format.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileHigh)
        }
        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        } catch (e: Exception) {
            format.removeKey(MediaFormat.KEY_PROFILE)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        }
        codec.start()
        Log.i(TAG, "video: $name, ${width}x$height, ${bitRate / 1000} kbit/s -> $file")
        writer = thread(name = "video") { drain() }
    }

    /** Encodes one camera frame (YUV_420_888 at width x height). Camera thread; never blocks. */
    fun encode(image: ImageProxy, tNs: Long) {
        synchronized(lock) {
            if (closed) return
            val ptsUs = tNs / 1000
            if (ptsUs <= lastPtsUs) return
            val idx = try {
                codec.dequeueInputBuffer(0)
            } catch (e: Exception) {
                -1
            }
            if (idx < 0) {
                dropped++
                return
            }
            val dst = codec.getInputImage(idx)
            val s = image.planes
            val ok = dst != null && Native.copyYuv(
                s[0].buffer, s[0].rowStride, s[1].buffer, s[2].buffer, s[1].rowStride, s[1].pixelStride,
                dst.planes[0].buffer, dst.planes[0].rowStride, dst.planes[1].buffer, dst.planes[2].buffer,
                dst.planes[1].rowStride, dst.planes[1].pixelStride, width, height,
            )
            if (!ok) {
                codec.queueInputBuffer(idx, 0, 0, ptsUs, 0)  // hand the buffer back empty
                dropped++
                return
            }
            codec.queueInputBuffer(idx, 0, width * height * 3 / 2, ptsUs, 0)
            ptsToNs[ptsUs] = tNs
            lastPtsUs = ptsUs
        }
    }

    /** No more frames: the writer finishes the file in the background. */
    fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            for (attempt in 0 until 50) {
                val idx = codec.dequeueInputBuffer(20_000)
                if (idx >= 0) {
                    codec.queueInputBuffer(idx, 0, 0, maxOf(lastPtsUs, 0) + 1, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    return
                }
            }
            Log.w(TAG, "video: no input buffer for the end of stream")
        }
    }

    /** Blocks until the file is complete (after [close]). */
    fun awaitWritten() = writer.join()

    private fun drain() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        val info = MediaCodec.BufferInfo()
        var muxer: MediaMuxer? = null
        var track = -1
        var frames = 0
        val rows = StringBuilder("#video $width $height\n#index,timestamp_ns\n")
        var idle = 0
        try {
            while (true) {
                val idx = codec.dequeueOutputBuffer(info, 100_000)
                when {
                    idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                        track = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                    }
                    idx >= 0 -> {
                        idle = 0
                        val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                        val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                        if (!config && info.size > 0 && muxer != null) {
                            val buf = codec.getOutputBuffer(idx)!!
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            muxer.writeSampleData(track, buf, info)
                            val ns = synchronized(lock) { ptsToNs.remove(info.presentationTimeUs) }
                            rows.append(frames).append(',').append(ns ?: info.presentationTimeUs * 1000).append('\n')
                            frames++
                        }
                        codec.releaseOutputBuffer(idx, false)
                        if (eos) break
                    }
                    idx == MediaCodec.INFO_TRY_AGAIN_LATER && synchronized(lock) { closed } -> {
                        // Waiting for the end of stream; give up after 5 s without output.
                        if (++idle > 50) {
                            Log.w(TAG, "video: no end of stream from the encoder; closing $file")
                            break
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "video: encoding $file failed", e)
        } finally {
            try {
                muxer?.stop()
                muxer?.release()
            } catch (e: Exception) {
                Log.e(TAG, "video: finishing $file failed", e)
            }
            codec.release()
        }
        csv.writeText(rows.toString())
        val lost = synchronized(lock) { dropped }
        Log.i(TAG, "video: $frames frames written to $file (${file.length() / 1000} kB), $lost left out")
    }

    private companion object {
        const val TAG = "sfmscan"
    }
}
