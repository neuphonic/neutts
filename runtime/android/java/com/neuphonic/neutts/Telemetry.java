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
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * The usage report's Android layer (README.md, "Telemetry").
 *
 * <p>It takes libneutts's counts (neutts_telemetry_report), adds what only the app can say when the AAR reports every
 * field (its version, a debug or release build, where it was installed from) and keeps and sends them
 * ({@link TelemetryStore}). The AAR's manifest has its provider only when it was built with a URL; without a URL it
 * does nothing. It works when the app goes to the background and, for apps that stay in front or have no activity,
 * every 15 minutes; never at launch or while speech is being generated. The work runs on a thread that ends with it.
 * It reads the counts through libneutts_telemetry.so, only if the app has loaded libneutts, which it never loads
 * itself, and writes and sends only in a run that has counted something. It sends nothing if the app doesn't
 * have the INTERNET permission, which the AAR doesn't ask for.
 */
final class Telemetry {
    private static final String TAG = "NeuTTS";
    private static final String URL_KEY = "com.neuphonic.neutts.telemetry_url";
    private static final String FIELDS_KEY = "com.neuphonic.neutts.telemetry_fields";
    private static final long FLUSH_EVERY_MS = 15L * 60 * 1000;
    private static final long RETRY_MS = 2000;  // while speech is being generated

    private static final Handler main = new Handler(Looper.getMainLooper());
    private static final ThreadPoolExecutor executor = new ThreadPoolExecutor(
            1, 1, 1, TimeUnit.SECONDS, new LinkedBlockingQueue<Runnable>(), new ThreadFactory() {
                @Override
                public Thread newThread(Runnable r) {
                    Thread t = new Thread(r, "neutts-telemetry");
                    t.setDaemon(true);
                    t.setPriority(Thread.MIN_PRIORITY);
                    return t;
                }
            });

    static {
        executor.allowCoreThreadTimeOut(true);
    }

    private static final Runnable flush = new Runnable() {
        @Override
        public void run() {
            flush();
        }
    };
    private static final Runnable requestFlush = new Runnable() {
        @Override
        public void run() {
            requestFlush();
        }
    };

    private static Context app;
    private static TelemetryStore store;
    private static File dir;
    private static volatile boolean loaded;  // libneutts_telemetry.so
    // On the executor's thread:
    private static String url;
    private static int fields;  // NEUTTS_TELEMETRY_FIELDS
    private static boolean counted;  // this run has counted something: reporting is on

    private Telemetry() {}

    /** "" while speech is being generated; otherwise, with take, the counts since the last call (null: none). */
    private static native String nativeReport(boolean take);

    static synchronized void start(Context context) {
        if (app != null) return;
        app = context.getApplicationContext() != null ? context.getApplicationContext() : context;
        dir = new File(app.getCacheDir(), "neutts-telemetry");
        store = new TelemetryStore(dir);
        if (app instanceof Application) {
            ((Application) app).registerActivityLifecycleCallbacks(new Lifecycle());
        }
        main.postDelayed(new Runnable() {
            @Override
            public void run() {
                requestFlush();
                main.postDelayed(this, FLUSH_EVERY_MS);
            }
        }, FLUSH_EVERY_MS);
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
                requestFlush();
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

    /** On the main thread, which waits without a thread of ours while speech is being generated. */
    private static void requestFlush() {
        main.removeCallbacks(requestFlush);
        if (loaded && nativeReport(false) != null) {
            main.postDelayed(requestFlush, RETRY_MS);
        } else {
            executor.execute(flush);
        }
    }

    /** Keeps the counts and sends what waits. Never throws: reporting must not break the app. */
    private static void flush() {
        try {
            if (!loaded) {
                System.loadLibrary("neutts_telemetry");
                loaded = true;
            }
            String json = nativeReport(true);
            if (json != null && json.isEmpty()) {
                main.postDelayed(requestFlush, RETRY_MS);
                return;
            }
            if (json == null && !counted) return;
            if (!counted) {
                url = configuredUrl();
                fields = configuredFields();
                counted = true;
            }
            if (url == null) return;
            keep(json);
            long now = System.currentTimeMillis();
            store.purge(now);
            if (!mayConnect()) return;
            boolean done = store.send(url, now, new TelemetryStore.Busy() {
                @Override
                public boolean busy() {
                    return nativeReport(false) != null;
                }
            });
            if (!done) main.postDelayed(requestFlush, RETRY_MS);
        } catch (Throwable t) {
            // nothing: the next flush tries again
        }
    }

    private static boolean mayConnect() {
        return app.checkCallingOrSelfPermission("android.permission.INTERNET") == PackageManager.PERMISSION_GRANTED;
    }

    private static void keep(String json) throws Exception {
        if (json == null) {
            store.keep(null);
            return;
        }
        JSONObject add = new JSONObject(json);
        if (fields >= 3) {
            add.put("app_version", appVersion());
            add.put("app_build", debuggable() ? "debug" : "release");
            add.put("install_source", installSource());
        }
        store.keep(add);
        notice();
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

    /** Once per install, in debug builds: what is sent and how to stop it. */
    private static void notice() throws IOException {
        File marker = new File(dir, "notice-shown");
        if (!debuggable() || marker.exists()) return;
        TelemetryStore.write(marker, "");
        Log.i(TAG, "neutts collects anonymous usage counts (calls, languages, speed, errors) to guide development; "
                + "no text or audio. Disable with NEUTTS_TELEMETRY=0.");
    }
}
