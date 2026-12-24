package ai.neuphonic.tts.bench;

import static org.junit.Assert.fail;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.res.AssetManager;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.PowerManager;
import android.util.Log;

import androidx.test.platform.app.InstrumentationRegistry;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * TTSBench's Android runner, an instrumentation test: the counterpart of the iPhone's XCUITest runner
 * (ios/TTSBenchUITests). It runs on a phone over adb (../../run-android.sh) or on any device cloud that runs Android
 * instrumentation tests.
 *
 * <p>It runs the cases in ttsbench-cases.json, which ../../build.sh writes into this test APK's own assets (not the
 * app's: a new case list then costs a new test APK, a few MB, and the app of several hundred MB stays the same). One
 * test each, named run[&lt;label&gt;], so a per-test time limit applies per case and one case can be run alone (the
 * class filter "ai.neuphonic.tts.bench.BenchTest#run[&lt;label&gt;]": androidx.test matches a parameterised test's full
 * name). A case runs the benchmark executable (../ttsbench.cpp, shipped as lib/arm64-v8a/libttsbench.so) in its own
 * process, so no engine starts from another one's memory, with the app's BenchActivity in the foreground. It is the
 * same program and arguments an adb shell would run, but as the app's user.
 *
 * <p>The models, voice and sentences come in the app's assets (ttsbench-data/) and are copied to its files folder
 * once per install. The test adds to the row's device what only the app can read: the thermal status and battery
 * temperature before and after the case, and power-save mode. The row goes out in numbered pieces
 * ("TTSBENCH_ROW &lt;run&gt; &lt;case&gt; &lt;i&gt;/&lt;n&gt; &lt;piece&gt;|") in logcat and as instrumentation status,
 * because logcat cuts long lines; ../../collect.py rebuilds results.jsonl from either. A case that ends without a row
 * (killed, crashed, timed out) gets a "no result" row instead, and fails.
 */
@RunWith(Parameterized.class)
public class BenchTest {
    private static final String TAG = "TTSBENCH";
    private static final String ROW = "TTSBENCH_ROW_JSON ";
    private static final int PIECE = 800;
    private static final int STATUS_IN_PROGRESS = 2;

    private final String label;
    private final int index;

    public BenchTest(String label, int index) {
        this.label = label;
        this.index = index;
    }

    @Parameterized.Parameters(name = "{0}")
    public static List<Object[]> cases() throws Exception {
        List<Object[]> out = new ArrayList<>();
        JSONArray cases = config().getJSONArray("cases");
        for (int i = 0; i < cases.length(); i++) {
            out.add(new Object[] {cases.getJSONObject(i).getString("label"), i});
        }
        return out;
    }

    // The case list, from this test APK's assets (the instrumentation's own context; the app's are target()'s).
    private static JSONObject config() throws IOException, org.json.JSONException {
        AssetManager assets = InstrumentationRegistry.getInstrumentation().getContext().getAssets();
        try (InputStream in = assets.open("ttsbench-cases.json")) {
            return new JSONObject(new String(readAll(in), StandardCharsets.UTF_8));
        } catch (java.io.FileNotFoundException e) {
            throw new IOException("no ttsbench-cases.json in the test APK's assets (build.sh puts it in)", e);
        }
    }

    private static Context target() {
        return InstrumentationRegistry.getInstrumentation().getTargetContext();
    }

    @Test
    public void run() throws Exception {
        JSONObject cfg = config();
        JSONObject c = cfg.getJSONArray("cases").getJSONObject(index);
        String token = cfg.optString("run_id", "-");
        long timeoutS = c.optLong("timeout_s", 1800);
        long coolS = cfg.optLong("cooldown_s", 0);
        if (index > 0 && coolS > 0) Thread.sleep(coolS * 1000);

        File data = copyData();
        String libDir = target().getApplicationInfo().nativeLibraryDir;
        Instrumentation inst = InstrumentationRegistry.getInstrumentation();
        shell(inst, "input keyevent KEYCODE_WAKEUP");   // a sleeping, locked phone: see BenchActivity
        shell(inst, "wm dismiss-keyguard");
        Intent intent = new Intent(Intent.ACTION_MAIN)
                .setClassName(target().getPackageName(), BenchActivity.class.getName())
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        Activity activity = inst.startActivitySync(intent);
        String row = null;
        String why = null;
        String thermalStart = thermal(), cpusets = "?";
        double batteryStart = batteryC();
        try {
            // The benchmark process keeps the cpuset it starts in, so start it once the app is the top app: on some
            // phones the foreground set leaves out a big core (the Galaxy A25: top-app 0-7, foreground 0-4,6-7).
            cpusets = "app " + waitForCpuset("/top-app", 10_000) + ", benchmark " + oneLine(data, "cat", "/proc/self/cpuset");
            Log.i(TAG, label + ": " + cpusets + ", thermal " + thermalStart + ", battery " + batteryStart + " C");
            List<String> cmd = new ArrayList<>();
            cmd.add(new File(libDir, "libttsbench.so").getPath());
            JSONArray args = c.getJSONArray("args");
            for (int i = 0; i < args.length(); i++) cmd.add(args.getString(i));
            ProcessBuilder pb = new ProcessBuilder(cmd).directory(data).redirectErrorStream(true);
            pb.environment().put("LD_LIBRARY_PATH", libDir);
            pb.environment().put("TTSBENCH_DATA", data.getPath());
            pb.environment().put("TTSBENCH_TOKEN", token);
            Process p = pb.start();
            List<String> lines = new ArrayList<>();
            Thread reader = new Thread(() -> readLines(p.getInputStream(), lines));
            reader.start();
            if (!p.waitFor(timeoutS, TimeUnit.SECONDS)) {
                p.destroyForcibly();
                why = "no row after " + timeoutS + " s (the case's timeout)";
            }
            reader.join(10_000);
            synchronized (lines) {
                for (String line : lines) {
                    if (line.startsWith(ROW)) row = line.substring(ROW.length());
                }
            }
            if (row == null && why == null) why = "the case wrote no row (exit code " + p.exitValue() + ")";
        } finally {
            activity.finish();
        }
        JSONObject r = row != null ? new JSONObject(row) : noResult(token, c, why);
        JSONObject device = r.optJSONObject("device");
        if (device == null) r.put("device", device = new JSONObject());
        device.put("thermal_start", thermalStart).put("thermal_end", thermal())
                .put("battery_c_start", batteryStart).put("battery_c_end", batteryC())
                .put("low_power", powerSave()).put("cpusets", cpusets);
        writeRow(inst, token, r.toString());
        if (why != null) fail(label + ": " + why);
    }

    private void readLines(InputStream in, List<String> lines) {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            for (String line; (line = r.readLine()) != null; ) {
                synchronized (lines) {
                    lines.add(line);
                }
                if (!line.startsWith(ROW)) Log.i(TAG, label + ": " + line);
            }
        } catch (IOException e) {
            Log.w(TAG, label + ": reading the output: " + e);
        }
    }

    private void writeRow(Instrumentation inst, String token, String row) {
        int n = (row.length() + PIECE - 1) / PIECE;
        for (int i = 0; i < n; i++) {
            String piece = row.substring(i * PIECE, Math.min(row.length(), (i + 1) * PIECE));
            String line = "TTSBENCH_ROW " + token + " " + label + " " + (i + 1) + "/" + n + " " + piece + "|";
            Log.i(TAG, line);
            Bundle b = new Bundle();
            b.putString(Instrumentation.REPORT_KEY_STREAMRESULT, line + "\n");
            inst.sendStatus(STATUS_IN_PROGRESS, b);
        }
    }

    private JSONObject noResult(String token, JSONObject c, String why) throws org.json.JSONException {
        JSONObject device = new JSONObject()
                .put("platform", "android")
                .put("machine", Build.MANUFACTURER + " " + Build.MODEL)
                .put("os", Build.VERSION.RELEASE);
        return new JSONObject()
                .put("schema", "ttsbench/2")
                .put("run_id", token)
                .put("case", label)
                .put("device", device)
                .put("engine", c.optString("engine"))
                .put("status", "no result: " + why);
    }

    /** The phone's thermal status (PowerManager, Android 10 and later), named as the iPhone's are in lower case. */
    private static String thermal() {
        if (Build.VERSION.SDK_INT < 29) return "unknown (Android " + Build.VERSION.RELEASE + ")";
        PowerManager pm = (PowerManager) target().getSystemService(Context.POWER_SERVICE);
        switch (pm.getCurrentThermalStatus()) {
            case PowerManager.THERMAL_STATUS_NONE: return "none";
            case PowerManager.THERMAL_STATUS_LIGHT: return "light";
            case PowerManager.THERMAL_STATUS_MODERATE: return "moderate";
            case PowerManager.THERMAL_STATUS_SEVERE: return "severe";
            case PowerManager.THERMAL_STATUS_CRITICAL: return "critical";
            case PowerManager.THERMAL_STATUS_EMERGENCY: return "emergency";
            case PowerManager.THERMAL_STATUS_SHUTDOWN: return "shutdown";
            default: return "unknown";
        }
    }

    private static boolean powerSave() {
        return ((PowerManager) target().getSystemService(Context.POWER_SERVICE)).isPowerSaveMode();
    }

    /** The battery's temperature in degrees C, or -1. */
    private static double batteryC() {
        Intent b = target().registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int t = b == null ? Integer.MIN_VALUE : b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
        return t == Integer.MIN_VALUE ? -1 : t / 10.0;
    }

    /** A shell command with adb's rights (UiAutomation), waiting for it to finish. */
    private static void shell(Instrumentation inst, String cmd) {
        try (android.os.ParcelFileDescriptor pfd = inst.getUiAutomation().executeShellCommand(cmd);
                InputStream in = new android.os.ParcelFileDescriptor.AutoCloseInputStream(pfd)) {
            readAll(in);
        } catch (IOException e) {
            Log.w(TAG, cmd + ": " + e);
        }
    }

    /** This process's cpuset once it is `want`, or whatever it is after `ms`. */
    private static String waitForCpuset(String want, long ms) throws InterruptedException {
        long end = System.currentTimeMillis() + ms;
        String cs = "?";
        while (true) {
            try {
                cs = new String(readAll(new java.io.FileInputStream("/proc/self/cpuset")), StandardCharsets.UTF_8).trim();
            } catch (IOException e) {
                return "? (" + e + ")";
            }
            if (cs.equals(want) || System.currentTimeMillis() > end) return cs;
            Thread.sleep(100);
        }
    }

    /** The output's first line of a quick command, for the log. */
    private static String oneLine(File dir, String... cmd) {
        try {
            Process p = new ProcessBuilder(cmd).directory(dir).redirectErrorStream(true).start();
            String s = new String(readAll(p.getInputStream()), StandardCharsets.UTF_8).trim();
            p.waitFor(5, TimeUnit.SECONDS);
            int nl = s.indexOf('\n');
            return nl < 0 ? s : s.substring(0, nl);
        } catch (Exception e) {
            return "? (" + e + ")";
        }
    }

    // The data, copied from the assets once per install (files of the same size are kept). Returns the folder the
    // cases run in.
    private static synchronized File copyData() throws IOException {
        File dst = new File(target().getFilesDir(), "ttsbench-data");
        copyAssets(target().getAssets(), "ttsbench-data", dst);
        return dst;
    }

    private static void copyAssets(AssetManager assets, String path, File dst) throws IOException {
        String[] children = assets.list(path);
        if (children != null && children.length > 0) {
            dst.mkdirs();
            for (String child : children) copyAssets(assets, path + "/" + child, new File(dst, child));
            return;
        }
        long size = -1;
        try (android.content.res.AssetFileDescriptor fd = assets.openFd(path)) {
            size = fd.getLength();  // stored (uncompressed) assets only
        } catch (IOException compressed) {
            // compressed: copy it every time
        }
        if (dst.isFile() && size >= 0 && dst.length() == size) return;
        try (InputStream in = assets.open(path)) {
            try (OutputStream out = new FileOutputStream(dst)) {
                byte[] buf = new byte[1 << 20];
                for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
            }
        }
    }

    private static byte[] readAll(InputStream in) throws IOException {
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
        return out.toByteArray();
    }
}
