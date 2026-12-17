package bd.nsu.banglalpr.streeteye;

import android.content.Intent;
import android.net.Uri;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/** About and user manual: what the app does, how to use each part, tips, where the files are, who made it. */
final class AboutScreen extends Screen {
    static final String[][] TEAM = {
            {"MD. Rokib Hasan Oli", "rokib.oli@northsouth.edu"},
            {"Md. Yousuf", "md.yousuf01@northsouth.edu"},
            {"Md Rakibul Hasan", "rakibul.hasan30@northsouth.edu"},
            {"Tashfia Adiba Zaman Nizhum", "tashfia.nizum@northsouth.edu"}};
    /** the research supervisor's e-mail: the mail icon on his card shows only when this is filled in */
    static final String SUPERVISOR_EMAIL = "";

    /** the user manual: icon, title, text (res/values and res/values-bn strings.xml) */
    static final int[][] MANUAL = {
            {R.drawable.ic_live, R.string.se_man_t1, R.string.se_man_x1},
            {R.drawable.ic_camera, R.string.se_man_t2, R.string.se_man_x2},
            {R.drawable.ic_gallery, R.string.se_man_t3, R.string.se_man_x3},
            {R.drawable.ic_records, R.string.se_man_t4, R.string.se_man_x4},
            {R.drawable.ic_share, R.string.se_man_t5, R.string.se_man_x5},
            {R.drawable.ic_info, R.string.se_man_t6, R.string.se_man_x6},
            {R.drawable.ic_language, R.string.se_man_t7, R.string.se_man_x7}};
    /** Street Eye 1.2 (16 Dec 2026): the location and the note, after the others */
    static final int[] MANUAL_PLACE_NOTE = {R.drawable.ic_place, R.string.se_man_t8, R.string.se_man_x8};
    /** Street Eye 1.4 (16 Dec 2026): the camera's Video tab, last */
    static final int[] MANUAL_VIDEO = {R.drawable.ic_video, R.string.se_man_t9, R.string.se_man_x9};

    AboutScreen(StreetEyeActivity a) { super(a); }

    @Override int tab() { return 3; }
    @Override String guideKey() { return "about"; }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_about, parent, false);
        ((TextView) find(R.id.ab_version)).setText(str(R.string.se_version, BuildConfig.VERSION_NAME));
        // language: English (default) or Bangla, kept in the "lang" setting; the page opens again in the new language
        boolean bn = a.bangla();
        langChip(find(R.id.ab_lang_en), !bn);
        langChip(find(R.id.ab_lang_bn), bn);
        find(R.id.ab_lang_en).setOnClickListener(v -> a.setLanguage("en", "about"));
        find(R.id.ab_lang_bn).setOnClickListener(v -> a.setLanguage("bn", "about"));
        if (BuildConfig.LOCATION_NOTES) ((TextView) find(R.id.ab_what)).setText(R.string.se_about_what_text_v2);
        LinearLayout man = find(R.id.ab_manual);
        java.util.List<int[]> manual = new java.util.ArrayList<>(java.util.Arrays.asList(MANUAL));
        if (BuildConfig.LOCATION_NOTES) manual.add(MANUAL_PLACE_NOTE);
        if (BuildConfig.VIDEO_MODE) manual.add(MANUAL_VIDEO);
        for (int[] m : manual) {
            View v = inf.inflate(R.layout.item_manual, man, false);
            ((ImageView) v.findViewById(R.id.mn_icon)).setImageResource(m[0]);
            ((TextView) v.findViewById(R.id.mn_title)).setText(m[1]);
            int text = m[2] == R.string.se_man_x1 && BuildConfig.LIVE_V2 ? R.string.se_man_x1_v2 : m[2];   // Street Eye: 11 Dec Live
            String body = m[2] == R.string.se_man_x1 && BuildConfig.AUTO_PHOTO
                    ? str(text) + "\n\n" + str(R.string.se_man_auto) : str(text);              // Street Eye Auto: the auto photo
            if (m[2] == R.string.se_man_x2 && BuildConfig.PHONE_CAMERA_UI)
                body += "\n\n" + str(R.string.se_man_x2_gallery);                             // Street Eye 1.5: no plate -> gallery
            ((TextView) v.findViewById(R.id.mn_text)).setText(body);
            man.addView(v);
        }
        LinearLayout devs = find(R.id.ab_devs);
        for (String[] d : TEAM) {
            View v = inf.inflate(R.layout.item_dev, devs, false);
            ((TextView) v.findViewById(R.id.dv_initials)).setText(initials(d[0]));
            ((TextView) v.findViewById(R.id.dv_name)).setText(d[0]);
            ((TextView) v.findViewById(R.id.dv_mail)).setText(d[1]);
            v.setOnClickListener(x -> mail(d[1]));
            v.setOnLongClickListener(x -> { Ui.copy(a, d[1]); return true; });
            devs.addView(v);
        }
        View supMail = find(R.id.ab_sup_mail);
        if (!SUPERVISOR_EMAIL.isEmpty()) {
            supMail.setVisibility(View.VISIBLE);
            find(R.id.ab_sup).setOnClickListener(x -> mail(SUPERVISOR_EMAIL));
            find(R.id.ab_sup).setOnLongClickListener(x -> { Ui.copy(a, SUPERVISOR_EMAIL); return true; });
        }
        PlateStore st = PlateStore.get(a);
        ((TextView) find(R.id.ab_files)).setText(str(R.string.se_files_saved, st.folder.getAbsolutePath())
                + "\n\n" + str(android.os.Build.VERSION.SDK_INT >= 29 ? R.string.se_files_new : R.string.se_files_old)
                + "\n\n" + str(R.string.se_files_note));
        find(R.id.ab_info).setOnClickListener(v -> a.showGuide(this));
        find(R.id.ab_replay).setOnClickListener(v -> a.replayGuides());
        return root;
    }

    /** the chosen language is gold, the other one plain */
    private void langChip(TextView t, boolean on) {
        t.setBackground(on ? Ui.round(a, a.getColor(R.color.se_gold), 12) : null);
        t.setTextColor(a.getColor(on ? R.color.se_navy_950 : R.color.se_muted));
    }

    static String initials(String name) {
        StringBuilder b = new StringBuilder();
        for (String p : name.replace(".", " ").trim().split("\\s+")) {
            if (p.equalsIgnoreCase("md") || p.isEmpty()) continue;
            b.append(Character.toUpperCase(p.charAt(0)));
            if (b.length() == 2) break;
        }
        return b.toString();
    }

    private void mail(String to) {
        try {
            Intent i = new Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:" + to)).putExtra(Intent.EXTRA_SUBJECT, str(R.string.app_name));
            a.startActivity(Intent.createChooser(i, str(R.string.se_email_to, to)));
        } catch (Exception e) { Ui.copy(a, to); }
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(find(R.id.ab_hero), R.drawable.ic_shield, str(R.string.se_g_about_t), str(R.string.se_g_about)));
        s.add(step(find(R.id.ab_lang), R.drawable.ic_language, str(R.string.se_lang_title), str(R.string.se_g_lang)));
        s.add(step(find(R.id.ab_manual_title), R.drawable.ic_book, str(R.string.se_g_manual_t), str(R.string.se_g_manual)));
        s.add(step(find(R.id.ab_replay), R.drawable.ic_info, str(R.string.se_g_replay_t), str(R.string.se_g_replay)));
        return s;
    }
}
