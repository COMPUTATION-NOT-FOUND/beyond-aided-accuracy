package pk.roshni.log

import android.content.Context
import android.media.AudioManager
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Vibrator
import android.provider.Settings
import pk.roshni.haptic.Haptics

/**
 * Final plan metric 16. Battery, the app's memory and whether the phone is offline, read
 * with no permission. Offline means airplane mode, which the protocol asks for, because
 * reading the network state itself would need a new permission, threat model B2.
 */
class DeviceProbe(
    private val context: Context,
) : () -> Map<String, Long> {
    override fun invoke(): Map<String, Long> {
        val battery = context.getSystemService(BatteryManager::class.java)
        val airplane = Settings.Global.getInt(context.contentResolver, Settings.Global.AIRPLANE_MODE_ON, 0)
        return mapOf(
            "BATTERY_PCT" to (battery?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: -1).toLong(),
            "MEMORY_MB" to Debug.getPss() / KB_PER_MB,
            "AIRPLANE_MODE" to airplane.toLong(),
        )
    }

    /**
     * The phone model and what decides whether it vibrates, one fact per line, for
     * testing mode's device.txt. No permission needed and nothing about the person.
     */
    fun phone(haptics: Haptics): String {
        val vibrator = context.getSystemService(Vibrator::class.java)
        val power = context.getSystemService(PowerManager::class.java)
        val audio = context.getSystemService(AudioManager::class.java)
        val ringer =
            when (audio?.ringerMode) {
                AudioManager.RINGER_MODE_SILENT -> "silent"
                AudioManager.RINGER_MODE_VIBRATE -> "vibrate"
                AudioManager.RINGER_MODE_NORMAL -> "normal"
                else -> "unknown"
            }
        return listOf(
            "maker=${Build.MANUFACTURER}",
            "model=${Build.MODEL}",
            "android_sdk=${Build.VERSION.SDK_INT}",
            "has_vibrator=${vibrator?.hasVibrator()}",
            "amplitude_control=${vibrator?.hasAmplitudeControl()}",
            "battery_saver=${power?.isPowerSaveMode}",
            "ringer=$ringer",
            "vibration_route=${haptics.route}",
            "route_chosen_in_test=${haptics.chosenRoute != null}",
        ).joinToString("\n", postfix = "\n")
    }

    private companion object {
        const val KB_PER_MB = 1024L
    }
}
