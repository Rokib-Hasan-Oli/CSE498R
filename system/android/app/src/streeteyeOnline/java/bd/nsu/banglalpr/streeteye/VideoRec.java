package bd.nsu.banglalpr.streeteye;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.ContentValues;
import android.content.Context;
import android.content.pm.PackageManager;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;

import androidx.camera.core.UseCase;
import androidx.camera.video.AudioStats;
import androidx.camera.video.FallbackStrategy;
import androidx.camera.video.FileOutputOptions;
import androidx.camera.video.MediaStoreOutputOptions;
import androidx.camera.video.PendingRecording;
import androidx.camera.video.Quality;
import androidx.camera.video.QualitySelector;
import androidx.camera.video.Recorder;
import androidx.camera.video.Recording;
import androidx.camera.video.VideoCapture;
import androidx.camera.video.VideoRecordEvent;
import androidx.core.content.ContextCompat;

import java.io.File;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Street Eye 1.4 (16 Dec 2026, Street Eye only; Street Eye Auto compiles a do-nothing copy from src/streeteyeOffline
 * and carries no video library): the recorder of the camera page's Video tab. The video (FHD, else HD, else SD, with
 * the phone's microphone when it is allowed) goes to the phone gallery, Movies/Street Eye/StreetEye_yyyyMMdd_HHmmss.mp4:
 * through MediaStore on Android 10 and newer (no storage permission), as a file that the media scanner then adds to
 * the gallery on Android 9 and older (storage permission). The camera page binds {@link #newUse} next to the Live
 * preview and frame reader, so plates are read and saved while it records; nothing of the video leaves the phone.
 */
final class VideoRec {
    /** the folder in Movies */
    static final String FOLDER = "Street Eye";

    /** the recording's news, on the UI thread */
    interface Events {
        void started();
        /** the recorded time so far */
        void tick(long ns);
        /** saved in the gallery; sound = the video has the microphone's sound */
        void saved(long ns, boolean sound);
        /** stopped before any frame was recorded: nothing saved */
        void tooShort();
        void failed(String why);
    }

    private VideoCapture<Recorder> use;
    private Recording rec;
    private boolean stopping;

    /** a new video stream for the next camera bind: the best of FHD, HD, SD that fits next to the other streams */
    UseCase newUse(int rotation) {
        Recorder r = new Recorder.Builder()
                .setQualitySelector(QualitySelector.fromOrderedList(Arrays.asList(Quality.FHD, Quality.HD, Quality.SD),
                        FallbackStrategy.lowerQualityOrHigherThan(Quality.SD)))
                .build();
        use = VideoCapture.withOutput(r);
        use.setTargetRotation(rotation);
        return use;
    }

    /** the way the phone is held, for the next recording (a video keeps the turn it started with) */
    void rotate(int rotation) { if (use != null) use.setTargetRotation(rotation); }

    /** the camera was unbound: stop any recording (it is still saved) and forget the stream */
    void drop() { stop(); use = null; }

    boolean bound() { return use != null; }

    boolean recording() { return rec != null; }

    static boolean granted(Context c, String p) { return ContextCompat.checkSelfPermission(c, p) == PackageManager.PERMISSION_GRANTED; }

    /** the permissions to ask for before recording: the microphone (the video's sound) and, on Android 9 and older,
     *  the storage (to write in Movies) */
    static String[] missing(Context c) {
        List<String> m = new ArrayList<>();
        if (!granted(c, Manifest.permission.RECORD_AUDIO)) m.add(Manifest.permission.RECORD_AUDIO);
        if (Build.VERSION.SDK_INT < 29 && !granted(c, Manifest.permission.WRITE_EXTERNAL_STORAGE)) m.add(Manifest.permission.WRITE_EXTERNAL_STORAGE);
        return m.toArray(new String[0]);
    }

    /** a video can be written to the gallery (Android 10 and newer always; older ones need the storage permission) */
    static boolean canSave(Context c) { return Build.VERSION.SDK_INT >= 29 || granted(c, Manifest.permission.WRITE_EXTERNAL_STORAGE); }

    static String fileName(long now) { return "StreetEye_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date(now)); }

    /** "m:ss" of a recorded time, in the app's digits */
    static String clock(long ns) {
        long s = Math.max(0, ns / 1_000_000_000L);
        return String.format(Ui.loc, "%d:%02d", s / 60, s % 60);
    }

    /** start recording (with sound if the microphone is allowed); false = not started (the reason went to ev.failed) */
    @SuppressLint("MissingPermission")                                   // the microphone is checked just before
    boolean start(Context c, Events ev) {
        if (use == null || rec != null) return false;
        Context app = c.getApplicationContext();
        String name = fileName(System.currentTimeMillis());
        PendingRecording pr;
        final String path;
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
                cv.put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4");
                cv.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/" + FOLDER);
                pr = use.getOutput().prepareRecording(app, new MediaStoreOutputOptions.Builder(app.getContentResolver(),
                        MediaStore.Video.Media.EXTERNAL_CONTENT_URI).setContentValues(cv).build());
                path = null;
            } else {                                                     // Android 9 and older: a file, then the scanner
                File dir = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES), FOLDER);
                if (!dir.isDirectory() && !dir.mkdirs()) { ev.failed(dir.getPath()); return false; }
                File f = new File(dir, name + ".mp4");
                path = f.getPath();
                pr = use.getOutput().prepareRecording(app, new FileOutputOptions.Builder(f).build());
            }
            final boolean sound = granted(app, Manifest.permission.RECORD_AUDIO);
            if (sound) pr = pr.withAudioEnabled();
            stopping = false;
            rec = pr.start(ContextCompat.getMainExecutor(app), e -> {
                if (e instanceof VideoRecordEvent.Start) ev.started();
                else if (e instanceof VideoRecordEvent.Status) ev.tick(e.getRecordingStats().getRecordedDurationNanos());
                else if (e instanceof VideoRecordEvent.Finalize) {
                    VideoRecordEvent.Finalize f = (VideoRecordEvent.Finalize) e;
                    rec = null;
                    stopping = false;
                    long ns = f.getRecordingStats().getRecordedDurationNanos();
                    int err = f.getError();
                    Uri out = f.getOutputResults().getOutputUri();
                    boolean file = out != null && !Uri.EMPTY.equals(out);
                    if (err == VideoRecordEvent.Finalize.ERROR_NO_VALID_DATA) { ev.tooShort(); return; }
                    if (err == VideoRecordEvent.Finalize.ERROR_NONE || (file && kept(err))) {
                        if (path != null) MediaScannerConnection.scanFile(app, new String[]{path}, new String[]{"video/mp4"}, null);
                        AudioStats au = f.getRecordingStats().getAudioStats();
                        ev.saved(ns, sound && au.getAudioState() == AudioStats.AUDIO_STATE_ACTIVE);
                    } else {
                        Log.e("StreetEye", "video " + err, f.getCause());
                        ev.failed(f.getCause() != null ? Ui.err(f.getCause()) : "error " + err);
                    }
                }
            });
            return true;
        } catch (Throwable t) {                                          // e.g. no free storage, or the stream went away
            Log.e("StreetEye", "video start", t);
            rec = null;
            ev.failed(Ui.err(t));
            return false;
        }
    }

    /** the errors after which the video so far is still in the file (CameraX: the file is kept) */
    private static boolean kept(int err) {
        return err == VideoRecordEvent.Finalize.ERROR_SOURCE_INACTIVE || err == VideoRecordEvent.Finalize.ERROR_INSUFFICIENT_STORAGE
                || err == VideoRecordEvent.Finalize.ERROR_FILE_SIZE_LIMIT_REACHED || err == VideoRecordEvent.Finalize.ERROR_DURATION_LIMIT_REACHED;
    }

    /** stop and save (the Finalize event reports it); nothing when not recording */
    void stop() {
        Recording r = rec;
        if (r == null || stopping) return;
        stopping = true;
        try { r.stop(); } catch (Throwable t) { Log.w("StreetEye", "video stop", t); }
    }
}
