package com.upsist.mobile

import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper

class MainActivity : FlutterActivity() {
    private var pickerResult: MethodChannel.Result? = null
    private var audioTrack: AudioTrack? = null
    private var audioChannel: MethodChannel? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        audioChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "com.upsist.mobile/pcm")
        audioChannel!!.setMethodCallHandler { call, result ->
            when (call.method) {
                "pickAudio" -> {
                    if (pickerResult != null) result.error("busy", "File picker already open", null)
                    else {
                        pickerResult = result
                        try {
                            startActivityForResult(android.content.Intent(android.content.Intent.ACTION_OPEN_DOCUMENT)
                                .addCategory(android.content.Intent.CATEGORY_OPENABLE).setType("audio/*"), 901)
                        } catch (_: Exception) { pickerResult = null; result.error("picker", "Could not open file picker", null) }
                    }
                }
                "stop" -> { stopAudio(); result.success(null) }
                "play" -> {
                    val pcm = call.argument<ByteArray>("pcm")
                    if (pcm == null || pcm.size < 32000 || pcm.size > 640000 || pcm.size % 2 != 0) {
                        result.error("invalid_audio", "16kHz mono PCM16, 1–20 seconds required", null)
                    } else {
                        playPcmTrack(pcm, result)
                    }
                }
                "playSegment" -> {
                    val pcm = call.argument<ByteArray>("pcm")
                    if (pcm == null || pcm.size < 1600 || pcm.size > 640000 || pcm.size % 2 != 0) {
                        result.error("invalid_audio", "16kHz mono PCM16, 0.05–20 seconds required", null)
                    } else {
                        playPcmTrack(pcm, result)
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun playPcmTrack(pcm: ByteArray, result: MethodChannel.Result) {
        try {
            stopAudio()
            val track = AudioTrack.Builder()
                .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(AudioFormat.Builder().setSampleRate(16000)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(pcm.size).build()
            audioTrack = track
            // Static tracks become initialized only after PCM data is written.
            check(track.state != AudioTrack.STATE_UNINITIALIZED)
            check(track.write(pcm, 0, pcm.size) == pcm.size)
            check(track.state == AudioTrack.STATE_INITIALIZED)
            track.setVolume(0.7f)
            track.setNotificationMarkerPosition(pcm.size / 2)
            track.setPlaybackPositionUpdateListener(object : AudioTrack.OnPlaybackPositionUpdateListener {
                override fun onPeriodicNotification(t: AudioTrack) {}
                override fun onMarkerReached(t: AudioTrack) {
                    if (audioTrack === t) {
                        stopAudio()
                        audioChannel?.invokeMethod("complete", null)
                    }
                }
            }, Handler(Looper.getMainLooper()))
            track.play()
            result.success(null)
        } catch (_: Exception) {
            stopAudio()
            result.error("playback_failed", "Could not play recording", null)
        }
    }

    private fun stopAudio() {
        val track = audioTrack
        audioTrack = null
        if (track != null) {
            try { track.pause(); track.flush() } catch (_: Exception) {}
            track.release()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: android.content.Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 901) return
        val result = pickerResult ?: return
        pickerResult = null
        val uri = data?.data
        if (resultCode != RESULT_OK || uri == null) { result.success(null); return }
        Thread {
            try {
                val output = java.io.ByteArrayOutputStream()
                contentResolver.openInputStream(uri).use { input ->
                    requireNotNull(input)
                    val buffer = ByteArray(8192)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        require(output.size() + count <= 5000000) { "File exceeds 5MB" }
                        output.write(buffer, 0, count)
                    }
                }
                runOnUiThread { result.success(output.toByteArray()) }
            } catch (_: Exception) {
                runOnUiThread { result.error("audio_file", "Could not read audio file (maximum 5MB)", null) }
            }
        }.start()
    }

    override fun onPause() { stopAudio(); super.onPause() }
    override fun onDestroy() {
        stopAudio()
        audioChannel?.setMethodCallHandler(null)
        audioChannel = null
        super.onDestroy()
    }
}
