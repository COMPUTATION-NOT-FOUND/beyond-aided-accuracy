package pk.roshni.flow

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import pk.roshni.core.aim.SwayDetector

/**
 * Feeds the motion sensor to a [SwayDetector] and calls [onSway] when the phone
 * is swept from side to side. Uses the gyroscope, the turn about the long side of the
 * phone. A phone with no gyroscope falls back to the sideways push from the
 * accelerometer. With neither it does nothing.
 *
 * [onSway] runs on the sensor thread.
 */
class SwaySensor(
    context: Context,
    private val onSway: () -> Unit,
) : SensorEventListener {
    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val gyro = manager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val sensor = gyro ?: manager?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val detector = SwayDetector(if (gyro != null) SwayDetector.GYRO_RATE else SwayDetector.PUSH)

    val available: Boolean get() = sensor != null

    fun start() {
        detector.reset()
        sensor?.let { manager?.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    fun stop() {
        manager?.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent) {
        // Gyroscope index 1 is the turn about the long side. Push index 0 is the short side.
        val value = if (gyro != null) event.values[1] else event.values[0]
        if (detector.observe(value.toDouble(), SystemClock.elapsedRealtime())) onSway()
    }

    override fun onAccuracyChanged(
        sensor: Sensor?,
        accuracy: Int,
    ) = Unit
}
