package com.neuphonic.neutts;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TimeZone;
import java.util.UUID;

/**
 * The counts that wait in the app's cache folder, and sending them.
 *
 * <p>{@code counts-<day>.json} adds up a UTC day's counts. To send them, one atomic rename makes the file
 * {@code outbox-<day>-<random>.json}: nothing is added to it again, and its name gives the report's id, so every
 * retry carries the same id and the server stores the report once. Later counts of that day start a new file and go
 * as another part of the day. neutts 2.0.0 kept {@code <day>.json}, which the server may have already: it goes
 * without an id, and the server compares it with what 2.0.0 sent. Used from one thread.
 */
final class TelemetryStore {
    static final long KEEP_DAYS = 30;
    static final long SEND_EVERY_MS = 10L * 60 * 1000;
    static final int TIMEOUT_MS = 5000;
    static final int MAX_BODY = 4000;  // bytes; the server refuses more than 4096

    private static final long DAY_MS = 24L * 60 * 60 * 1000;
    private static final String COUNTS = "counts-";
    private static final String OUTBOX = "outbox-";
    private static final String OLD = "-2.0.0";
    private static final String JSON = ".json";
    private static final String LAST_SEND = "last-send";

    /** True while speech is being generated: sending stops until it is over. */
    interface Busy {
        boolean busy();
    }

    private final File dir;
    private final Map<String, JSONObject> unsaved = new HashMap<>();  // by day: counts a failed write left
    private final Set<String> sent = new HashSet<>();  // outbox files the server has that couldn't be deleted
    private long lastSend;

    TelemetryStore(File dir) {
        this.dir = dir;
    }

    static String utcDay(long ms) {
        SimpleDateFormat f = new SimpleDateFormat("yyyy-MM-dd", Locale.US);
        f.setTimeZone(TimeZone.getTimeZone("UTC"));
        return f.format(new Date(ms));
    }

    /**
     * Adds a report to the day's: counts add up (numbers, bucket arrays, per-key maps), and everything else (versions,
     * the device, the model) takes the newer value.
     */
    static JSONObject merged(JSONObject day, JSONObject add) throws JSONException {
        for (Iterator<String> it = add.keys(); it.hasNext(); ) {
            String k = it.next();
            Object a = add.get(k), o = day.opt(k);
            if (k.equals("schema") || k.equals("ram_gb") || k.equals("threads")) {
                day.put(k, a);
            } else if (a instanceof Number && o instanceof Number) {
                day.put(k, ((Number) o).longValue() + ((Number) a).longValue());
            } else if (a instanceof JSONArray && o instanceof JSONArray
                    && ((JSONArray) a).length() == ((JSONArray) o).length()) {
                JSONArray sum = new JSONArray();
                for (int i = 0; i < ((JSONArray) a).length(); i++) {
                    sum.put(((JSONArray) o).optLong(i) + ((JSONArray) a).optLong(i));
                }
                day.put(k, sum);
            } else if (a instanceof JSONObject && o instanceof JSONObject) {
                JSONObject sum = (JSONObject) o;
                for (Iterator<String> kk = ((JSONObject) a).keys(); kk.hasNext(); ) {
                    String key = kk.next();
                    sum.put(key, sum.optLong(key) + ((JSONObject) a).optLong(key));
                }
            } else {
                day.put(k, a);
            }
        }
        return day;
    }

    // --- Keeping ------------------------------------------------------------------------------------------------

    /** Adds the counts (null: none new) to their day's file; what can't be written is tried again next time. */
    void keep(JSONObject add) throws JSONException {
        if (add != null) {
            String day = add.getString("day");
            JSONObject waiting = unsaved.get(day);
            unsaved.put(day, waiting == null ? add : merged(waiting, add));
        }
        if (unsaved.isEmpty() || (!dir.isDirectory() && !dir.mkdirs())) return;
        for (Iterator<Map.Entry<String, JSONObject>> it = unsaved.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<String, JSONObject> e = it.next();
            File f = new File(dir, COUNTS + e.getKey() + JSON);
            JSONObject day = new JSONObject();
            try {
                if (f.exists()) day = new JSONObject(read(f));
            } catch (IOException x) {
                continue;
            } catch (JSONException x) {
                // a damaged file: start the day again
            }
            try {
                write(f, merged(day, e.getValue()).toString());
                it.remove();
            } catch (IOException x) {
                // the disk is full or read-only
            }
        }
    }

    /** Drops what has waited longer than KEEP_DAYS. */
    void purge(long now) {
        String oldest = utcDay(now - KEEP_DAYS * DAY_MS);
        for (String name : names()) {
            String day = dayOf(name);
            if (day != null && day.compareTo(oldest) < 0) new File(dir, name).delete();
        }
    }

    // --- Sending ------------------------------------------------------------------------------------------------

    /**
     * Sends what waits, oldest first, until one report isn't taken: at most once every SEND_EVERY_MS. False: it
     * stopped because speech is being generated.
     */
    boolean send(String url, long now, Busy busy) {
        if (!due(now)) return true;
        while (true) {
            if (busy.busy()) return false;
            String name = next();
            if (name == null) return true;
            File f = new File(dir, name);
            byte[] body;
            try {
                body = body(new JSONObject(read(f)), name.endsWith(OLD + JSON) ? null : id(name));
            } catch (JSONException e) {
                f.delete();  // damaged
                if (f.exists()) sent.add(name);
                continue;
            } catch (Exception e) {
                return true;
            }
            if (!post(url, body, now)) return true;
            if (!f.delete()) sent.add(name);
        }
    }

    private boolean due(long now) {
        long last = lastSend;
        try {
            last = Math.max(last, Long.parseLong(read(new File(dir, LAST_SEND)).trim()));
        } catch (Exception e) {
            // never sent
        }
        return now < last || now - last >= SEND_EVERY_MS;
    }

    /** The outbox file to send: one that waits, else the oldest day's file, renamed. Null: nothing waits. */
    private String next() {
        String[] names = names();
        for (String name : names) {
            if (name.startsWith(OUTBOX) && dayOf(name) != null && !sent.contains(name)) return name;
        }
        for (String name : names) {
            String day = dayOf(name);
            if (day == null || name.startsWith(OUTBOX)) continue;
            String to = OUTBOX + day + (name.startsWith(COUNTS) ? "-" + UUID.randomUUID() : OLD) + JSON;
            return new File(dir, name).renameTo(new File(dir, to)) ? to : null;
        }
        return null;
    }

    /** The report as sent. Past MAX_BODY its per-key maps become one key each, "other": the counts stay. */
    private static byte[] body(JSONObject report, String id) throws Exception {
        if (id != null) report.put("report_id", id);
        byte[] body = report.toString().getBytes("UTF-8");
        for (String k : new String[] {"voices", "unsupported_languages", "errors", "languages"}) {
            if (body.length <= MAX_BODY) break;
            JSONObject counts = report.optJSONObject(k);
            if (counts == null) continue;
            long sum = 0;
            for (Iterator<String> it = counts.keys(); it.hasNext(); ) sum += counts.optLong(it.next());
            report.put(k, new JSONObject().put("other", sum));
            body = report.toString().getBytes("UTF-8");
        }
        return body;
    }

    static String id(String name) throws Exception {
        byte[] d = MessageDigest.getInstance("SHA-256").digest((dayOf(name) + name).getBytes("UTF-8"));
        StringBuilder s = new StringBuilder();
        for (byte b : d) s.append(String.format(Locale.US, "%02x", b & 0xff));
        return s.toString();
    }

    /** True: the server has the report, or will never take it. */
    private boolean post(String url, byte[] body, long now) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(url).openConnection();
            c.setConnectTimeout(TIMEOUT_MS);
            c.setReadTimeout(TIMEOUT_MS);
            c.setInstanceFollowRedirects(false);
            c.setRequestMethod("POST");
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "application/json");
            c.setFixedLengthStreamingMode(body.length);
            c.connect();
            // From here the server may have the report: this counts as a send whatever the answer.
            lastSend = now;
            try {
                write(new File(dir, LAST_SEND), String.valueOf(now));
            } catch (IOException e) {
                // the disk is full or read-only: lastSend holds for this process
            }
            try (OutputStream out = c.getOutputStream()) {
                out.write(body);
            }
            int code = c.getResponseCode();
            return (code >= 200 && code < 300) || code == 400 || code == 413 || code == 415;
        } catch (Exception e) {
            return false;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    // --- Files --------------------------------------------------------------------------------------------------

    private String[] names() {
        String[] names = dir.list();
        if (names == null) return new String[0];
        Arrays.sort(names);
        return names;
    }

    /** The day in a counts file's name, or null for any other file. */
    private static String dayOf(String name) {
        if (!name.endsWith(JSON)) return null;
        String s = name.startsWith(OUTBOX) || name.startsWith(COUNTS) ? name.substring(OUTBOX.length()) : name;
        return s.matches("\\d{4}-\\d{2}-\\d{2}[-.].*") ? s.substring(0, 10) : null;
    }

    private static String read(File f) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[(int) f.length()];
            int n = 0;
            while (n < buf.length) {
                int r = in.read(buf, n, buf.length - n);
                if (r < 0) break;
                n += r;
            }
            return new String(buf, 0, n, "UTF-8");
        }
    }

    static void write(File f, String text) throws IOException {
        File tmp = new File(f.getPath() + ".tmp");
        try (OutputStream out = new FileOutputStream(tmp)) {
            out.write(text.getBytes("UTF-8"));
        }
        if (!tmp.renameTo(f)) throw new IOException("can't replace " + f);
    }
}
