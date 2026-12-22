package com.neuphonic.neutts;

import android.app.Activity;
import android.app.Application;
import android.content.ComponentName;
import android.content.Context;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.content.pm.ProviderInfo;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;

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
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Iterator;
import java.util.Locale;
import java.util.TimeZone;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;

/**
 * The usage report's Android layer (README.md, "Telemetry").
 *
 * <p>It takes libneutts's counts (neutts_telemetry_report), adds what only the app can say when the AAR reports every
 * field (its version, a debug or release build, where it was installed from), keeps each UTC day's counts in one file
 * in the app's cache folder and sends each finished day once. Files older than a week go. The AAR's manifest has its
 * provider only when it was built with a URL; without a URL it does nothing. It takes the counts at
 * launch, when the app goes to the background and every 15 minutes, through libneutts_telemetry.so, which reads them
 * only if the app has loaded libneutts: it never loads libneutts. It sends nothing if the app doesn't have the INTERNET
 * permission, which the AAR doesn't ask for.
 */
final class Telemetry {
    private static final String TAG = "NeuTTS";
    private static final String URL_KEY = "com.neuphonic.neutts.telemetry_url";
    private static final String FIELDS_KEY = "com.neuphonic.neutts.telemetry_fields";
    private static final long FLUSH_EVERY_MINUTES = 15;
    private static final long KEEP_DAYS = 7;
    private static final long DAY_MS = 24L * 60 * 60 * 1000;

    private static final ScheduledExecutorService executor =
            Executors.newSingleThreadScheduledExecutor(new ThreadFactory() {
                @Override
                public Thread newThread(Runnable r) {
                    Thread t = new Thread(r, "neutts-telemetry");
                    t.setDaemon(true);
                    t.setPriority(Thread.MIN_PRIORITY);
                    return t;
                }
            });

    private static Context app;
    private static File dir;
    private static String url;  // null: do nothing
    private static int fields = 1;  // NEUTTS_TELEMETRY_FIELDS
    private static boolean loaded;

    private Telemetry() {}

    private static native String nativeReport();

    static synchronized void start(Context context) {
        if (app != null) return;
        app = context.getApplicationContext() != null ? context.getApplicationContext() : context;
        dir = new File(app.getCacheDir(), "neutts-telemetry");
        if (app instanceof Application) {
            ((Application) app).registerActivityLifecycleCallbacks(new Lifecycle());
        }
        executor.execute(new Runnable() {
            @Override
            public void run() {
                url = configuredUrl();
                fields = configuredFields();
                flush(true);
            }
        });
    }

    // --- When -------------------------------------------------------------------------------------------------

    /** Flushes when the app's last activity stops: the app has gone to the background. */
    private static final class Lifecycle implements Application.ActivityLifecycleCallbacks {
        private int started;

        @Override
        public void onActivityStarted(Activity activity) {
            started++;
        }

        @Override
        public void onActivityStopped(Activity activity) {
            if (--started <= 0) {
                started = 0;
                executor.execute(new Runnable() {
                    @Override
                    public void run() {
                        flush(true);
                    }
                });
            }
        }

        @Override
        public void onActivityCreated(Activity activity, Bundle state) {}

        @Override
        public void onActivityResumed(Activity activity) {}

        @Override
        public void onActivityPaused(Activity activity) {}

        @Override
        public void onActivitySaveInstanceState(Activity activity, Bundle state) {}

        @Override
        public void onActivityDestroyed(Activity activity) {}
    }

    /**
     * Loads libneutts_telemetry.so, a few KB, which reads the counts only when this process has loaded libneutts: it
     * never loads libneutts itself, so a run that doesn't use NeuTTS doesn't load it.
     */
    private static boolean probeLoaded() {
        if (loaded) return true;
        try {
            System.loadLibrary("neutts_telemetry");
        } catch (Throwable t) {
            return false;
        }
        loaded = true;
        executor.scheduleWithFixedDelay(new Runnable() {
            @Override
            public void run() {
                flush(true);
            }
        }, FLUSH_EVERY_MINUTES, FLUSH_EVERY_MINUTES, TimeUnit.MINUTES);
        return true;
    }

    // --- What the app is ----------------------------------------------------------------------------------------

    private static String configuredUrl() {
        try {
            ProviderInfo info = app.getPackageManager().getProviderInfo(
                    new ComponentName(app, TelemetryProvider.class), PackageManager.GET_META_DATA);
            String u = info.metaData != null ? info.metaData.getString(URL_KEY) : null;
            return u != null && !u.isEmpty() ? u : null;
        } catch (Exception e) {
            return null;
        }
    }

    private static int configuredFields() {
        try {
            ProviderInfo info = app.getPackageManager().getProviderInfo(
                    new ComponentName(app, TelemetryProvider.class), PackageManager.GET_META_DATA);
            return info.metaData != null ? info.metaData.getInt(FIELDS_KEY, 1) : 1;
        } catch (Exception e) {
            return 1;
        }
    }

    private static boolean debuggable() {
        return (app.getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0;
    }

    @SuppressWarnings("deprecation")
    private static String appVersion() {
        try {
            PackageInfo p = app.getPackageManager().getPackageInfo(app.getPackageName(), 0);
            long code = Build.VERSION.SDK_INT >= 28 ? p.getLongVersionCode() : p.versionCode;
            String name = p.versionName != null ? p.versionName : "";
            return name.isEmpty() ? String.valueOf(code) : name + " (" + code + ")";
        } catch (Exception e) {
            return "";
        }
    }

    @SuppressWarnings("deprecation")
    private static String installSource() {
        String installer;
        try {
            PackageManager pm = app.getPackageManager();
            installer = Build.VERSION.SDK_INT >= 30
                    ? pm.getInstallSourceInfo(app.getPackageName()).getInstallingPackageName()
                    : pm.getInstallerPackageName(app.getPackageName());
        } catch (Exception e) {
            return "unknown";
        }
        if (installer == null) return "unknown";
        return installer.equals("com.android.vending") ? "play" : "other";
    }

    // --- A day's file -------------------------------------------------------------------------------------------

    private static String utcDay(long ms) {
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

    private static void write(File f, String text) throws IOException {
        File tmp = new File(f.getPath() + ".tmp");
        try (OutputStream out = new FileOutputStream(tmp)) {
            out.write(text.getBytes("UTF-8"));
        }
        if (!tmp.renameTo(f)) throw new IOException("can't replace " + f);
    }

    private static void keep() throws Exception {
        if (!probeLoaded()) return;
        String json = nativeReport();  // null: libneutts isn't loaded, or counted nothing
        if (json == null) return;
        JSONObject add = new JSONObject(json);
        if (fields >= 3) {
            add.put("app_version", appVersion());
            add.put("app_build", debuggable() ? "debug" : "release");
            add.put("install_source", installSource());
        }
        if (!dir.isDirectory() && !dir.mkdirs()) return;
        notice();
        File f = new File(dir, add.getString("day") + ".json");
        JSONObject day = f.exists() ? new JSONObject(read(f)) : new JSONObject();
        write(f, merged(day, add).toString());
    }

    private static boolean send(File f) {
        if (app.checkCallingOrSelfPermission("android.permission.INTERNET") != PackageManager.PERMISSION_GRANTED) {
            return false;
        }
        HttpURLConnection c = null;
        try {
            byte[] body = read(f).getBytes("UTF-8");
            c = (HttpURLConnection) new URL(url).openConnection();
            c.setConnectTimeout(5000);
            c.setReadTimeout(5000);
            c.setRequestMethod("POST");
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "application/json");
            c.setFixedLengthStreamingMode(body.length);
            try (OutputStream out = c.getOutputStream()) {
                out.write(body);
            }
            int code = c.getResponseCode();
            return code >= 200 && code < 300;
        } catch (Exception e) {
            return false;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    /**
     * The counts into today's file, then each finished day sent once and any day older than a week dropped. Never
     * throws: reporting must not break the app.
     */
    private static void flush(boolean maySend) {
        if (url == null) return;
        try {
            keep();
            File[] files = dir.listFiles();
            if (files == null) return;
            long now = System.currentTimeMillis();
            String today = utcDay(now), oldest = utcDay(now - KEEP_DAYS * DAY_MS);
            for (File f : files) {
                String name = f.getName();
                if (!name.endsWith(".json")) continue;
                String day = name.substring(0, name.length() - ".json".length());
                if (day.compareTo(today) >= 0) continue;
                if (day.compareTo(oldest) < 0 || (maySend && send(f))) f.delete();
            }
        } catch (Throwable t) {
            // nothing: the next flush tries again
        }
    }

    /** Once per install, in debug builds: what is sent and how to stop it. */
    private static void notice() throws IOException {
        File marker = new File(dir, "notice-shown");
        if (!debuggable() || marker.exists()) return;
        write(marker, "");
        Log.i(TAG, "neutts collects anonymous usage counts (calls, languages, speed, errors) to guide development; "
                + "no text or audio. Disable with NEUTTS_TELEMETRY=0.");
    }
}
