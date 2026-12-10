package bd.nsu.banglalpr.streeteye;

import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Build;
import android.util.Log;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import bd.nsu.banglalpr.R;
import bd.nsu.banglalpr.core.FrameVote;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

/**
 * A gallery video, read like Live scan: 4 frames per second of video (at most 1280 px), the same frame vote (3 frames
 * of the same box with the same text; video time is the clock), blurry frames do not vote, each plate saved once per
 * 10 s of video with its frame as the original picture. Runs on the engine thread one frame per task, so Stop and
 * leaving the page take effect at once.
 */
final class VideoScreen extends Screen implements Engine.Listener {
    static final long STEP_MS = 250;
    static final int MAX_SIDE = 1280;

    private final Uri uri;
    private final String name;
    private ImageView frameView;
    private TextView state, sub;
    private ProgressBar progress;
    private Button stop;
    private LinearLayout platesView;
    private View foundTitle;

    private MediaMetadataRetriever mmr;
    private long durationMs, t;
    private volatile boolean running, finished;
    private boolean started;
    private int saved, frames;
    private final FrameVote<Pipeline.Plate> vote = new FrameVote<>(3, 8, 2000, 0.3f);
    private final Map<String, Long> recent = new HashMap<>();
    private long startedAt;

    VideoScreen(StreetEyeActivity a, Uri uri, String name) { super(a); this.uri = uri; this.name = name == null ? "video" : name; }

    @Override String guideKey() { return "video"; }

    @Override boolean rotates() { return true; }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_video, parent, false);
        frameView = find(R.id.vid_frame); state = find(R.id.vid_state); sub = find(R.id.vid_sub); progress = find(R.id.vid_progress);
        stop = find(R.id.vid_stop); platesView = find(R.id.vid_plates); foundTitle = find(R.id.vid_found_title);
        find(R.id.vid_back).setOnClickListener(v -> a.back());
        find(R.id.vid_info).setOnClickListener(v -> a.showGuide(this));
        stop.setOnClickListener(v -> { if (finished) a.tab(2); else finish("Stopped"); });
        return root;
    }

    @Override void onShow() { if (!started) Engine.get().listen(this); }

    @Override void onHide() { Engine.get().unlisten(this); }

    @Override public void onEngine(Engine e) {
        if (started) return;
        if (e.state == Engine.FAILED) { state.setText(str(R.string.se_engine_failed, e.error)); return; }
        if (e.state != Engine.READY) { state.setText(R.string.se_engine_preparing); return; }
        started = true;
        Engine.get().unlisten(this);
        open();
    }

    private void open() {
        Engine.get().worker.execute(() -> {
            try {
                mmr = new MediaMetadataRetriever();
                mmr.setDataSource(a, uri);
                String d = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
                durationMs = d == null ? 0 : Long.parseLong(d);
                if (durationMs <= 0) throw new IllegalArgumentException("this video has no length");
                running = true; t = 0; startedAt = System.currentTimeMillis();
                root.post(() -> state.setText(str(R.string.se_vid_reading, name)));
                Engine.get().worker.execute(this::step);
            } catch (Throwable e) {
                Log.e("StreetEye", "video open", e);
                root.post(() -> fail(str(R.string.se_vid_open_failed, Ui.err(e))));
            }
        });
    }

    private boolean saveWarned;     // the "could not save" message once per video

    /** engine thread: one video frame */
    private void step() {
        if (!running) return;
        if (t > durationMs) { root.post(() -> finish("Done")); return; }
        try {
            Bitmap f = frameAt(t);
            if (f != null) {
                frames++;
                int w = f.getWidth(), h = f.getHeight();
                int[] px = new int[w * h];
                f.getPixels(px, 0, w, 0, 0, w, h);
                Pipeline.Result r = Engine.get().lpr.process(Img.fromArgb(px, w, h), Engine.nightNow());
                List<FrameVote.Obs<Pipeline.Plate>> obs = new ArrayList<>();
                for (Pipeline.Plate p : r.plates)
                    obs.add(new FrameVote.Obs<>(p.x1, p.y1, p.x2, p.y2, p.valid && !Engine.blurry(p), Vocab.normText(p.text), p.text, p));
                List<FrameVote.Done<Pipeline.Plate>> done = vote.update(obs, t);
                List<Pipeline.Plate> toSave = new ArrayList<>();
                for (FrameVote.Done<Pipeline.Plate> dn : done) {
                    Long last = recent.get(dn.key);
                    if (last != null && t - last < 10_000) continue;
                    recent.put(dn.key, t);
                    Pipeline.Plate p = dn.best;
                    for (FrameVote.Obs<Pipeline.Plate> o : obs) if (o.confirmed && o.key.equals(dn.key)) p = o.payload;
                    toSave.add(p);
                }
                if (!toSave.isEmpty()) {
                    PlateStore st = PlateStore.get(a);
                    long ts = System.currentTimeMillis();
                    String orig = st.saveOriginal(f, ts);
                    String at = String.format(Locale.US, "%s @ %d:%02d", name, t / 60000, (t / 1000) % 60);
                    for (Pipeline.Plate p : toSave) {
                        Bitmap crop = Engine.toBitmap(p.crop);
                        PlateStore.Row row = st.add(p, crop, orig, "video", at, r.night, ts);
                        saved++;
                        root.post(() -> addPlate(row, crop));
                    }
                }
                Bitmap shown = ResultScreen.annotate(a, f, r.plates, w);
                final long now = t;
                root.post(() -> showProgress(shown, now));
            }
        } catch (Throwable e) {
            Log.e("StreetEye", "video frame", e);
            if (e instanceof PlateStore.SaveFailed && !saveWarned) { saveWarned = true; root.post(() -> Ui.toast(a, Ui.err(e))); }
        }
        t += STEP_MS;
        if (running) Engine.get().worker.execute(this::step);
    }

    private Bitmap frameAt(long ms) {
        Bitmap f;
        if (Build.VERSION.SDK_INT >= 27) {
            String sw = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH), sh = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT),
                    sr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION);
            int vw = sw == null ? 0 : Integer.parseInt(sw), vh = sh == null ? 0 : Integer.parseInt(sh), rot = sr == null ? 0 : Integer.parseInt(sr);
            if (rot % 180 != 0) { int x = vw; vw = vh; vh = x; }
            int big = Math.max(vw, vh);
            if (big > MAX_SIDE) {
                float s = (float) MAX_SIDE / big;
                f = mmr.getScaledFrameAtTime(ms * 1000, MediaMetadataRetriever.OPTION_CLOSEST, Math.round(vw * s), Math.round(vh * s));
            } else f = mmr.getFrameAtTime(ms * 1000, MediaMetadataRetriever.OPTION_CLOSEST);
        } else {
            f = mmr.getFrameAtTime(ms * 1000, MediaMetadataRetriever.OPTION_CLOSEST);
            if (f != null) f = Ui.fit(f, MAX_SIDE);
        }
        if (f == null) return null;
        return f.getConfig() == Bitmap.Config.ARGB_8888 && f.isMutable() ? f : f.copy(Bitmap.Config.ARGB_8888, true);
    }

    private void showProgress(Bitmap shown, long now) {
        if (finished) return;
        frameView.setImageBitmap(shown);
        progress.setProgress((int) Math.min(1000, now * 1000 / Math.max(1, durationMs)));
        state.setText(str(R.string.se_vid_progress, now / 60000, (now / 1000) % 60, durationMs / 60000, (durationMs / 1000) % 60));
        long el = System.currentTimeMillis() - startedAt;
        long left = frames > 0 ? (long) ((durationMs - now) / (double) STEP_MS * el / frames) : 0;
        sub.setText(savedText() + "  ·  " + str(R.string.se_vid_left, Math.max(1, left / 1000)));
    }

    private void addPlate(PlateStore.Row r, Bitmap crop) {
        foundTitle.setVisibility(View.VISIBLE);
        platesView.addView(ResultScreen.plateView(a, LayoutInflater.from(a), platesView, r, crop), 0);
    }

    private void finish(String why) {
        running = false;
        finished = true;
        progress.setProgress(why.equals("Done") ? 1000 : progress.getProgress());
        state.setText(str(why.equals("Done") ? R.string.se_vid_done : R.string.se_vid_stopped) + ": " + savedText());
        sub.setText(saved == 0 ? str(R.string.se_vid_none)
                : str(R.string.se_vid_kept));
        stop.setText(R.string.se_open_records);
        release();
    }

    private void fail(String msg) {
        running = false;
        finished = true;
        state.setText(msg);
        sub.setText(R.string.se_vid_try_other);
        stop.setText(R.string.se_open_records);
        release();
    }

    private String savedText() { return a.getResources().getQuantityString(R.plurals.se_vid_saved, saved, saved); }

    private void release() {
        Engine.get().worker.execute(() -> { try { if (mmr != null) mmr.release(); } catch (Throwable ignored) { } mmr = null; });
    }

    @Override void onDestroy() {
        if (running) { running = false; release(); }
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(find(R.id.vid_frame_box), R.drawable.ic_video, str(R.string.se_g_vid_frame_t),
                str(R.string.se_g_vid_frame)));
        s.add(step(find(R.id.vid_progress_box), R.drawable.ic_clock, str(R.string.se_g_vid_progress_t),
                str(R.string.se_g_vid_progress)));
        return s;
    }
}
