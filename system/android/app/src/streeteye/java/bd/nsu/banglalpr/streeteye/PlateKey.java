package bd.nsu.banglalpr.streeteye;

import java.text.Normalizer;

/**
 * Street Eye 1.3 (16 Dec 2026): the key of the Live camera's 45 s rule ({@link LiveBest}) for a plate text: Bangla
 * digits as English digits, without spaces, dashes or the other separators the engine's own key drops (. : , _).
 * Only the key: the record keeps the Bangla text. "ঢাকা মেট্রো-গ ১২-৩৪৫৬" and "ঢাকা মেট্রো গ 12 3456" both give
 * "ঢাকামেট্রোগ123456". Plain Java (unit-tested on the PC).
 */
final class PlateKey {
    private PlateKey() { }

    /** dashes (- ‐ ‑ ‒ – — ― −) and . : , _ */
    static final String SEPARATORS = "-‐‑‒–—―−.:,_";

    static String of(String text) {
        if (text == null) return "";
        String s = Normalizer.normalize(text, Normalizer.Form.NFC);
        StringBuilder b = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '০' && c <= '৯') c = (char) ('0' + (c - '০'));        // ০-৯ -> 0-9
            if (Character.isWhitespace(c) || Character.isSpaceChar(c) || SEPARATORS.indexOf(c) >= 0) continue;
            b.append(c);
        }
        return b.toString();
    }
}
