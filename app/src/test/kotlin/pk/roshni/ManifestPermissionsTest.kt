package pk.roshni

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertFalse
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/**
 * Backlog P1-08. Threat model boundary B5.
 *
 * Reads the merged manifest, not the source file, so a permission pulled in by
 * a library manifest is caught too. If this test goes red, a dependency or a
 * change has opened the network boundary and the privacy claim is false. The
 * foreground service pair is included because it is how libraries download in
 * the background, and Roshni downloads nothing.
 */
@RunWith(RobolectricTestRunner::class)
class ManifestPermissionsTest {
    private val networkPermissions =
        listOf(
            Manifest.permission.INTERNET,
            Manifest.permission.ACCESS_NETWORK_STATE,
            Manifest.permission.ACCESS_WIFI_STATE,
            Manifest.permission.CHANGE_NETWORK_STATE,
            Manifest.permission.CHANGE_WIFI_STATE,
            // Background download machinery. LiteRT asks for these for its model packs.
            Manifest.permission.FOREGROUND_SERVICE,
            Manifest.permission.FOREGROUND_SERVICE_DATA_SYNC,
        )

    @Test
    fun mergedManifestRequestsNoNetworkPermission() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val info =
            context.packageManager.getPackageInfo(
                context.packageName,
                PackageManager.GET_PERMISSIONS,
            )
        val requested = info.requestedPermissions.orEmpty().toList()

        for (permission in networkPermissions) {
            assertFalse(
                "Merged manifest requests $permission. Roshni must never touch the network.",
                requested.contains(permission),
            )
        }
    }
}
