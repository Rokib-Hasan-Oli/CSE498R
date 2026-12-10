package bd.nsu.banglalpr.streeteye;

import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import java.util.ArrayList;
import java.util.List;

/** One page of the app. The activity keeps a back stack of screens and shows one at a time. */
abstract class Screen {
    final StreetEyeActivity a;
    View root;
    boolean visible;            // set by the activity: onShow / onHide run once per visit

    Screen(StreetEyeActivity a) { this.a = a; }

    abstract View create(LayoutInflater inf, ViewGroup parent);

    /** key for "this page's guide was shown once" (null = no guide) */
    String guideKey() { return null; }

    /** the page guide (the "i" button); targets must be on screen */
    List<CoachMarks.Step> guide() { return new ArrayList<>(); }

    /** false = the page starts its first-visit guide itself, once its content is on screen (Result page) */
    boolean guideOnOpen() { return true; }
    boolean guideAsked;     // the first-visit guide was asked for on this visit

    /** 0 = no bottom bar, else which tab is lit: 1 Home, 2 Records, 3 About */
    int tab() { return 0; }

    /** true = this page may turn with the phone (Live camera, Take photo, results, video); the others stay portrait */
    boolean rotates() { return false; }
    /** the phone was turned while this page was shown (the activity is not restarted: configChanges) */
    void onRotate() { }

    void onShow() { }
    void onHide() { }
    void onDestroy() { }
    /** true = handled (stay on this screen) */
    boolean onBack() { return false; }

    <T extends View> T find(int id) { return root.findViewById(id); }

    /** a text in the app's language (English or Bangla) */
    String str(int id, Object... args) { return args.length == 0 ? a.getString(id) : a.getString(id, args); }

    static CoachMarks.Step step(View target, int icon, String title, String text) { return new CoachMarks.Step(target, icon, title, text); }
}
