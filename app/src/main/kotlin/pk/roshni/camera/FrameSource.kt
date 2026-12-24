package pk.roshni.camera

import pk.roshni.core.image.RgbaFrame

/**
 * Where frames come from.
 *
 * A frame is handed over in memory and never written anywhere. Implementations
 * must not touch storage. The camera implementation uses CameraX's in memory
 * capture callback, which by construction produces no file. Threat model B1.
 */
interface FrameSource {
    /** One frame, or null if the camera could not deliver one. */
    suspend fun capture(): RgbaFrame?

    /**
     * Called with a frame at most every [FrameSource.STREAM_INTERVAL_MS] while set.
     * Null stops the stream. Frames are still never stored.
     */
    var frameListener: ((RgbaFrame) -> Unit)?

    /**
     * Turns the torch on or off. True when the torch was asked to change, false
     * when the camera has none or is not running.
     */
    fun torch(on: Boolean): Boolean = false

    companion object {
        const val STREAM_INTERVAL_MS = 200L
    }
}
