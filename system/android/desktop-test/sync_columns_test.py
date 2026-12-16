"""Street Eye 1.3 (16 Dec 2026): database version 5 test on SQLite, with the app's own SQL.

The version 4 table comes from PlateStore.java (its CREATE TABLE and the version 2-4 ALTER TABLE steps, read from the
source), the version 5 steps from SyncColumns.STEPS (printed by SyncSqlDump). Checks: every old record and value kept,
the new columns filled (uuid unique v4, captured_at = ts, device_id, sync_status PENDING), new and upgraded databases
the same, and the whole chain from version 1.
  python sync_columns_test.py out/sync_steps.json ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/PlateStore.java
"""
import json, random, re, sqlite3, sys

steps_file, store_java = sys.argv[1], sys.argv[2]
cfg = json.load(open(steps_file, encoding='utf-8'))
STEPS = cfg['steps']
src = open(store_java, encoding='utf-8').read()

def java_strings(block):
    return ''.join(re.findall(r'"((?:[^"\\]|\\.)*)"', block))

m = re.search(r'db\.execSQL\(("CREATE TABLE plates \(.*?)\);\s*\n\s*db\.execSQL\("CREATE INDEX plates_norm', src, re.S)
CREATE_V4 = java_strings(m.group(1))
INDEX = "CREATE INDEX plates_norm ON plates(norm)"
up = re.search(r'public void onUpgrade\(SQLiteDatabase db, int o, int n\) \{(.*?)\n    \}', src, re.S).group(1)
V2 = java_strings(re.search(r'if \(o < 2\) db\.execSQL\((.*?)\);', up).group(1))
V3 = java_strings(re.search(r'if \(o < 3\) db\.execSQL\((.*?)\);', up).group(1))
V4_COLS = re.findall(r'"([a-z_]+ (?:REAL|INTEGER|TEXT))"', re.search(r'if \(o < 4\) \{(.*?)\}', up, re.S).group(1))
V4 = ["ALTER TABLE plates ADD COLUMN " + c for c in V4_COLS]
DEVICE = "a1b2c3d4e5f60718"
UUID4 = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')

passed = failed = 0
def check(name, ok):
    global passed, failed
    print(('PASS  ' if ok else 'FAIL  ') + name)
    if ok: passed += 1
    else: failed += 1

def run_steps(db):
    """SyncColumns.run: ? = this phone's ANDROID_ID; SQLiteOpenHelper runs onUpgrade in one transaction"""
    with db:
        for s in STEPS:
            db.execute(s, (DEVICE,) if '?' in s else ())

def cols(db):
    return [r[1] for r in db.execute("PRAGMA table_info(plates)")]

TEXTS = ["ঢাকা মেট্রো-গ ১২-৩৪৫৬", "চট্ট মেট্রো-হ ১১-০৯৮৭", "খুলনা-ক ১১-০০০১", "সিলেট-থ ১৩-৫৫৫৫", "", "ঢাকা মেট্রো-ব ১২-৪৮৩৫"]
def fill(db, n, v4=True):
    rnd = random.Random(498)
    for i in range(n):
        t = rnd.choice(TEXTS)
        row = dict(ts=1765843200000 + i * 61_000, text=t, norm=t.replace(' ', '').replace('-', ''), english='x', status=rnd.choice(['verified', 'likely', 'review']),
                   valid=rnd.randint(0, 1), conf=rnd.random(), det_conf=rnd.random(), source=rnd.choice(['live', 'photo', 'gallery']),
                   file_name='f%d.jpg' % i, crop='plate_images/2026-12-16/%06d_X.jpg' % i, original='original_images/2026-12-16/%d.jpg' % i,
                   x1=1.5, y1=2.5, x2=100.25, y2=50.75, night=rnd.randint(0, 1), edited=rnd.randint(0, 1), model_text=None)
        if v4:
            row.update(blurry=rnd.randint(0, 1), checks=rnd.randint(0, 3))
            if i % 3 == 0:
                row.update(lat=23.8 + i / 1e4, lon=90.4 + i / 1e4, loc_acc=1.0 + i % 9, loc_ts=row['ts'] - 900, address='RC38, Dhaka' if i % 2 else None)
            if i % 4 == 0:
                row.update(note='footpath %d' % i, note_ts=row['ts'] + 5000)
        db.execute("INSERT INTO plates (%s) VALUES (%s)" % (','.join(row), ','.join('?' * len(row))), list(row.values()))
    db.commit()

# ------------------------------------------------------------------------------------------ 1. version 4 -> 5
check("the app's version is 5 and the steps are on (Street Eye)", cfg['version'] == 5 and cfg['on'] is True)
check("the steps are ALTER TABLE / UPDATE / CREATE INDEX only (no table rebuilt or dropped)",
      all(re.match(r'^(ALTER TABLE plates ADD COLUMN|UPDATE plates SET|CREATE UNIQUE INDEX IF NOT EXISTS)', s) for s in STEPS)
      and not any(re.search(r'\b(DROP|RENAME|CREATE TABLE|DELETE)\b', s, re.I) for s in STEPS))
db = sqlite3.connect(':memory:')
db.execute(CREATE_V4); db.execute(INDEX)
fill(db, 250)
v4cols = cols(db)
before = db.execute("SELECT * FROM plates ORDER BY id").fetchall()
run_steps(db)
after_cols = cols(db)
check("version 4 columns stay in their places; 4 columns added at the end",
      after_cols[:len(v4cols)] == v4cols and after_cols[len(v4cols):] == ['uuid', 'captured_at', 'device_id', 'sync_status'])
after = db.execute("SELECT %s FROM plates ORDER BY id" % ','.join(v4cols)).fetchall()
check("all 250 old records kept", len(after) == 250)
check("every old value unchanged (text, status, place, note, pictures, flags ...)", after == before)
u = [r[0] for r in db.execute("SELECT uuid FROM plates")]
check("every old record got a uuid", all(u))
check("the uuids are all different", len(set(u)) == len(u))
check("the uuids are version 4 uuids (8-4-4-4-12, 4, variant 8/9/a/b)", all(UUID4.match(x) for x in u))
check("the variant digit varies (random() & 3)", {x[19] for x in u} == set('89ab'))
check("captured_at = ts for old records", db.execute("SELECT COUNT(*) FROM plates WHERE captured_at = ts").fetchone()[0] == 250)
check("device_id = this phone's ANDROID_ID", db.execute("SELECT COUNT(*) FROM plates WHERE device_id = ?", (DEVICE,)).fetchone()[0] == 250)
check("sync_status = PENDING", db.execute("SELECT COUNT(*) FROM plates WHERE sync_status = 'PENDING'").fetchone()[0] == 250)
idx = {r[1]: r[2] for r in db.execute("PRAGMA index_list(plates)")}
check("unique index on uuid, the norm index kept", idx.get('plates_uuid') == 1 and 'plates_norm' in idx)
try:
    db.execute("INSERT INTO plates (ts, text, uuid) VALUES (1, 'x', ?)", (u[0],)); dup = False
except sqlite3.IntegrityError:
    dup = True
check("a second record with the same uuid is refused", dup)
db.execute("INSERT INTO plates (ts, text, uuid, captured_at, device_id) VALUES (5, 'ঢাকা মেট্রো-গ ১২-৩৪৫৬', 'u-new', 5, ?)", (DEVICE,))
check("a new record without sync_status gets PENDING", db.execute("SELECT sync_status FROM plates WHERE uuid = 'u-new'").fetchone()[0] == 'PENDING')
db.execute("INSERT INTO plates (ts, text) VALUES (6, 'a')"); db.execute("INSERT INTO plates (ts, text) VALUES (7, 'b')")
check("records without a uuid do not clash (only Street Eye Auto-style rows)", True)
sel = "SELECT id, ts, text, english, status, valid, conf, det_conf, source, file_name, crop, original, x1, y1, x2, y2, night, edited, model_text, blurry, checks, lat, lon, loc_acc, loc_ts, address, note, note_ts FROM plates WHERE norm LIKE ? ORDER BY ts DESC"
check("the app's record query (old columns) still works", len(db.execute(sel, ('%',)).fetchall()) == 250)
u1 = db.execute("SELECT uuid FROM plates WHERE id = 1").fetchone()[0]
db.execute("UPDATE plates SET ts = 99, captured_at = 99, sync_status = 'PENDING' WHERE id = 1")      # SyncColumns.onReplace
check("a better Live reading keeps the record's uuid", db.execute("SELECT uuid FROM plates WHERE id = 1").fetchone()[0] == u1)

# ------------------------------------------------------------------------------------------ 2. a new install
new = sqlite3.connect(':memory:')
new.execute(CREATE_V4); new.execute(INDEX)
run_steps(new)
check("a new install has the same columns as an upgraded one", cols(new) == after_cols)
check("a new install starts empty", new.execute("SELECT COUNT(*) FROM plates").fetchone()[0] == 0)
check("a new install has the uuid index", {r[1] for r in new.execute("PRAGMA index_list(plates)")} >= {'plates_uuid', 'plates_norm'})

# ------------------------------------------------------------------------------------------ 3. from version 1 (9 Dec) to 5
v1_create = CREATE_V4.replace("blurry INTEGER DEFAULT 0, checks INTEGER DEFAULT 0, ", "")
v1_create = re.sub(r", lat REAL, lon REAL, loc_acc REAL, loc_ts INTEGER, address TEXT, note TEXT, note_ts INTEGER\)$", ")", v1_create)
check("the version 1 table could be rebuilt from the source", "blurry" not in v1_create and "lat REAL" not in v1_create and v1_create.endswith(")"))
old = sqlite3.connect(':memory:')
old.execute(v1_create); old.execute(INDEX)
fill(old, 40, v4=False)
b1 = old.execute("SELECT * FROM plates ORDER BY id").fetchall()
with old:                                   # PlateStore.onUpgrade(1 -> 5)
    old.execute(V2); old.execute(V3)
    for s in V4: old.execute(s)
run_steps(old)
check("1 -> 5: the same columns as a new install", cols(old) == after_cols)
check("1 -> 5: the 40 records and their values kept", old.execute("SELECT %s FROM plates ORDER BY id" % ','.join(c for c in cols(old)[:len(b1[0])])).fetchall() == b1)
check("1 -> 5: blurry 0, checks 0, no place or note on old records", old.execute(
    "SELECT COUNT(*) FROM plates WHERE blurry = 0 AND checks = 0 AND lat IS NULL AND note IS NULL").fetchone()[0] == 40)
check("1 -> 5: uuids and PENDING filled", old.execute(
    "SELECT COUNT(DISTINCT uuid) FROM plates WHERE sync_status = 'PENDING' AND captured_at = ts AND device_id = ?", (DEVICE,)).fetchone()[0] == 40)

print("Street Eye 1.3 database version 5 tests: %d of %d passed (SQLite %s)" % (passed, passed + failed, sqlite3.sqlite_version))
sys.exit(1 if failed else 0)
