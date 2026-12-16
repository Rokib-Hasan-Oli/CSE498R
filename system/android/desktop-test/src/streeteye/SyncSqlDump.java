package bd.nsu.banglalpr.streeteye;

/** Street Eye 1.3 (16 Dec 2026): prints SyncColumns' database version 5 steps as JSON, so sync_columns_test.py runs the
 *  app's exact SQL on SQLite (old records kept, new columns filled). */
public class SyncSqlDump {
    public static void main(String[] a) {
        StringBuilder b = new StringBuilder("{\"version\": " + SyncColumns.VERSION + ", \"on\": " + SyncColumns.ON + ", \"steps\": [");
        for (int i = 0; i < SyncColumns.STEPS.length; i++) b.append(i == 0 ? "" : ", ").append(json(SyncColumns.STEPS[i]));
        System.out.println(b.append("]}"));
    }

    static String json(String s) { return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""; }
}
