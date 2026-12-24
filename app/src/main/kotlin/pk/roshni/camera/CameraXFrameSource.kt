package pk.roshni.camera

import android.content.Context
import android.util.Log
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull
import pk.roshni.core.image.RgbaFrame
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import android.util.Size as AndroidSize

/**
 * One frame per request from the back camera through CameraX.
 *
 * Uses the ImageAnalysis use case, which converts to RGBA in memory and is public
 * API. ImageCapture delivers JPEG by default and its YUV switch is restricted, found
 * on a Galaxy A21s on 2026-09-20. Colour matters, PKR notes are colour coded and
 * the models train on RGB. Frames stream while the camera is bound and are closed
 * at once unless a capture is waiting, in which case the plane is packed into a
 * RgbaFrame and handed over. A listener, when set, also gets a frame about five
 * times a second for aiming and Find mode. Nothing is written to disk. Latency is
 * logged as a number only.
 *
 * Frames are packed on a camera thread of their own. Packing on the main thread
 * skipped over a hundred screen frames at a time in the bugreport of 2026-10-24.
 * The listener still runs on the main thread, so speech and captions stay where
 * they were, and a frame is dropped if the last one has not been handled yet.
 *
 * The preview use case is always bound and each camera screen attaches a fresh view's
 * surface to it. One PreviewView kept for the whole app went black or froze after a
 * screen change or when the Expert panel resized it, found by a tester on 2026-10-25.
 */
class CameraXFrameSource(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
) : FrameSource {
    private val waiting = AtomicReference<CancellableContinuation<RgbaFrame>?>(null)
    private val analysisThread = Executors.newSingleThreadExecutor()
    private val listenerPending = AtomicBoolean(false)
    private var bound = false

    @Volatile
    private var camera: Camera? = null
    private val starting = Mutex()
    private val preview = Preview.Builder().build()
    private var previewProvider: Preview.SurfaceProvider? = null
    private var lastStreamedMs = 0L

    @Volatile
    override var frameListener: ((RgbaFrame) -> Unit)? = null

    /**
     * Binds the camera to the lifecycle. Call once the CAMERA permission is granted.
     * Safe to call again, a second call rebinds. Returns false when the camera could
     * not be opened, so the caller can show the camera error screen.
     */
    suspend fun start(): Boolean =
        starting.withLock {
            try {
                val provider =
                    suspendCancellableCoroutine { cont ->
                        val future = ProcessCameraProvider.getInstance(context)
                        future.addListener(
                            { runCatching { future.get() }.fold(cont::resume, cont::resumeWithException) },
                            ContextCompat.getMainExecutor(context),
                        )
                    }
                val analysis =
                    ImageAnalysis
                        .Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .setResolutionSelector(
                            ResolutionSelector
                                .Builder()
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        TARGET_SIZE,
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                                    ),
                                ).build(),
                        ).build()
                analysis.setAnalyzer(analysisThread) { image -> deliver(image) }
                provider.unbindAll()
                camera =
                    provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                bound = true
            } catch (error: ExecutionException) {
                failed(error)
            } catch (error: IllegalStateException) {
                failed(error)
            } catch (error: IllegalArgumentException) {
                failed(error)
            }
            bound
        }

    private fun failed(error: Exception) {
        Log.w(TAG, "camera start failed, ${error.javaClass.simpleName}")
        bound = false
    }

    /**
     * Shows the picture on a preview view, for sighted helpers only. Blind users never
     * need it, and nothing in the flow depends on it. Call on the main thread.
     */
    fun attachPreview(provider: Preview.SurfaceProvider) {
        previewProvider = provider
        preview.surfaceProvider = provider
    }

    /** Lets a preview view go. Ignored when a newer view has already attached. */
    fun detachPreview(provider: Preview.SurfaceProvider) {
        if (previewProvider !== provider) return
        previewProvider = null
        preview.surfaceProvider = null
    }

    private fun deliver(image: ImageProxy) {
        image.use { proxy ->
            val cont = waiting.getAndSet(null)
            val listener = frameListener
            val now = System.currentTimeMillis()
            val stream =
                listener != null &&
                    now - lastStreamedMs >= FrameSource.STREAM_INTERVAL_MS &&
                    !listenerPending.get()
            if (cont == null && !stream) return
            val frame = toRgba(proxy)
            cont?.resume(frame)
            if (stream) {
                lastStreamedMs = now
                listenerPending.set(true)
                ContextCompat.getMainExecutor(context).execute {
                    listenerPending.set(false)
                    frameListener?.invoke(frame)
                }
            }
        }
    }

    override fun torch(on: Boolean): Boolean {
        val active = camera?.takeIf { bound && it.cameraInfo.hasFlashUnit() } ?: return false
        active.cameraControl.enableTorch(on)
        Log.i(TAG, "torch ${if (on) "on" else "off"}")
        return true
    }

    /** Stops the camera thread. Call when the activity is destroyed. */
    fun close() {
        analysisThread.shutdown()
    }

    override suspend fun capture(): RgbaFrame? {
        if (!bound) return null
        val started = System.nanoTime()
        val frame =
            withTimeoutOrNull(FRAME_TIMEOUT_MS) {
                suspendCancellableCoroutine { cont ->
                    waiting.set(cont)
                    cont.invokeOnCancellation { waiting.compareAndSet(cont, null) }
                }
            }
        if (frame == null) {
            Log.w(TAG, "no frame within $FRAME_TIMEOUT_MS ms")
        } else {
            Log.i(TAG, "frame ${frame.width}x${frame.height} in ${(System.nanoTime() - started) / NANOS_PER_MS} ms")
        }
        return frame
    }

    private fun toRgba(image: ImageProxy): RgbaFrame {
        val plane = image.planes[0]
        return LumaPlane.packRgba(
            plane.buffer,
            image.width,
            image.height,
            plane.rowStride,
            image.imageInfo.rotationDegrees,
        )
    }

    private companion object {
        const val TAG = "CameraXFrameSource"
        const val NANOS_PER_MS = 1_000_000L
        const val FRAME_TIMEOUT_MS = 2_000L
        val TARGET_SIZE = AndroidSize(1280, 960)
    }
}
