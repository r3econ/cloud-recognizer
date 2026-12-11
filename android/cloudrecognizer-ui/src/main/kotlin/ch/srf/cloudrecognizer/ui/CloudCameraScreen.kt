package ch.srf.cloudrecognizer.ui

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import ch.srf.cloudrecognizer.RecognitionResult

/**
 * Drop-in screen: point the phone at the sky and see the cloud type with the model's confidence. Asks for the camera
 * permission itself; the library declares it in its manifest.
 *
 * `CloudCameraScreen()` shows the built-in [CloudCameraCard]. To style it yourself, pass your own card:
 *
 * ```
 * CloudCameraScreen { overlay ->
 *     Text(overlay.title(LocalContext.current), fontFamily = myFont)
 * }
 * ```
 *
 * The card sits over the camera preview, aligned to the bottom, clear of the system bars.
 *
 * @param showsDebugInfo Shows the model version and per-frame inference time at the top.
 * @param card The content drawn over the camera for the current answer. On [CloudCameraOverlay.PermissionNeeded],
 *   offer a way to [openAppSettings], or the user has no way to allow the camera.
 */
@Composable
fun CloudCameraScreen(
    modifier: Modifier = Modifier,
    showsDebugInfo: Boolean = false,
    card: @Composable (CloudCameraOverlay) -> Unit = { CloudCameraCard(it) },
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var permission by rememberSaveable { mutableStateOf(cameraPermission(context)) }
    val requestPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        permission = if (granted) CameraPermission.GRANTED else CameraPermission.DENIED
    }
    LaunchedEffect(Unit) {
        if (permission == CameraPermission.NOT_DETERMINED) requestPermission.launch(Manifest.permission.CAMERA)
    }
    LifecycleResumeEffect(Unit) {
        // Back from the system settings, where the user may have allowed the camera.
        if (cameraPermission(context) == CameraPermission.GRANTED) permission = CameraPermission.GRANTED
        onPauseOrDispose {}
    }

    var result by remember { mutableStateOf<RecognitionResult?>(null) }
    var debugInfo by remember { mutableStateOf<String?>(null) }
    val previewView = remember { PreviewView(context).apply { scaleType = PreviewView.ScaleType.FILL_CENTER } }
    if (permission == CameraPermission.GRANTED) {
        DisposableEffect(lifecycleOwner, previewView) {
            val session = CameraSession(context, lifecycleOwner, previewView) { newResult, caption ->
                result = newResult
                debugInfo = caption
            }
            onDispose { session.close() }
        }
    }

    Box(modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
        Box(
            Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .windowInsetsPadding(WindowInsets.safeDrawing),
        ) {
            card(ResultPresenter.overlay(result, permission))
        }
        val caption = debugInfo
        if (showsDebugInfo && caption != null) {
            DebugCaption(
                caption,
                Modifier
                    .align(Alignment.TopCenter)
                    .windowInsetsPadding(WindowInsets.safeDrawing),
            )
        }
    }
}

/**
 * The built-in card: the answer on a translucent surface, with an Open Settings button when camera access was denied.
 * Use it inside your own card to keep its look and add to it.
 */
@Composable
fun CloudCameraCard(overlay: CloudCameraOverlay, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .padding(16.dp),
        shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            if (overlay == CloudCameraOverlay.PermissionNeeded) {
                Text(overlay.title(context), style = MaterialTheme.typography.titleMedium)
                Button(onClick = { openAppSettings(context) }) {
                    Text(stringResource(R.string.cloudrecognizer_open_settings))
                }
            } else {
                Text(overlay.title(context), style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                for (line in overlay.secondary) {
                    Text(
                        line.text(context),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun DebugCaption(text: String, modifier: Modifier) {
    Text(
        text,
        modifier = modifier
            .padding(top = 8.dp)
            .background(Color.Black.copy(alpha = 0.5f), CircleShape)
            .padding(horizontal = 10.dp, vertical = 4.dp),
        color = Color.White,
        style = MaterialTheme.typography.labelMedium,
    )
}

private fun cameraPermission(context: Context) =
    if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
        CameraPermission.GRANTED
    } else {
        CameraPermission.NOT_DETERMINED
    }
