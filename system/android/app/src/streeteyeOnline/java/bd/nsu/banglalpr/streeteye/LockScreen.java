package bd.nsu.banglalpr.streeteye;

import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.TextView;

import bd.nsu.banglalpr.R;

/**
 * Street Eye 1.3 (16 Dec 2026): the page shown while the trial is locked ({@link Online}): "Trial period has ended.
 * Please contact the development team to renew.", why (from the server), when it was last checked, Open records (the
 * records and their export still work) and Check again. The bottom bar stays.
 */
final class LockScreen extends Screen {
    private TextView reason, checked;
    private Button again;

    LockScreen(StreetEyeActivity a) { super(a); }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        View v = inf.inflate(R.layout.screen_lock, parent, false);
        reason = v.findViewById(R.id.lock_reason);
        checked = v.findViewById(R.id.lock_checked);
        again = v.findViewById(R.id.lock_again);
        v.findViewById(R.id.lock_records).setOnClickListener(x -> a.tab(2));
        again.setOnClickListener(x -> Online.checkNow());
        return v;
    }

    @Override int tab() { return 1; }

    @Override void onShow() { refresh(); }

    void refresh() {
        if (root == null) return;
        TrialState s = Online.state();
        String why = reasonText(s);
        reason.setText(why);
        reason.setVisibility(why.isEmpty() ? View.GONE : View.VISIBLE);
        checked.setText(s.answeredAt > 0 ? str(R.string.se_trial_checked, Ui.dateTime(s.answeredAt)) : "");
        boolean busy = Online.checking();
        again.setEnabled(!busy);
        again.setText(busy ? R.string.se_trial_checking : R.string.se_trial_again);
    }

    private String reasonText(TrialState s) {
        switch (s.reason) {
            case TrialRules.BLOCKED: return str(R.string.se_trial_why_blocked);
            case TrialRules.INACTIVE: return str(R.string.se_trial_why_off);
            case TrialRules.EXPIRED:
                return s.expiresAt > 0 ? str(R.string.se_trial_why_expired, Ui.dateTime(s.expiresAt)) : str(R.string.se_trial_why_ended);
            case TrialRules.LIMIT_FULL:
                return s.max >= 0 && s.count >= 0 ? str(R.string.se_trial_why_full, Ui.num(s.count), Ui.num(s.max)) : str(R.string.se_trial_why_full_short);
            default: return "";
        }
    }
}
