package pk.roshni.ui

import android.content.Context
import android.os.Build
import android.view.accessibility.AccessibilityManager

/**
 * The second tap window. Longer when the user set a longer "time to take action"
 * in the phone's accessibility settings, never shorter than the default.
 */
fun tapWindowMs(context: Context): Long {
    val default = TapPolicy.DEFAULT_WINDOW_MS
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return default
    val manager = context.getSystemService(AccessibilityManager::class.java) ?: return default
    val flags = AccessibilityManager.FLAG_CONTENT_CONTROLS
    return manager.getRecommendedTimeoutMillis(default.toInt(), flags).toLong().coerceAtLeast(default)
}
