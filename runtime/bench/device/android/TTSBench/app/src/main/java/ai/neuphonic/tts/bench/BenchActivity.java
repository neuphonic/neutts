package ai.neuphonic.tts.bench;

import android.app.Activity;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;

/**
 * Keeps the app in the foreground while BenchTest runs a case, so the benchmark
 * process it starts gets a foreground app's scheduling. Like the iOS app it shows
 * nothing: all black, screen on, at the lowest brightness, so the screen adds
 * little heat to the measurement.
 */
public class BenchActivity extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        View v = new View(this);
        v.setBackgroundColor(Color.BLACK);
        setContentView(v);
        // On a sleeping or locked phone the activity wouldn't be the top app, and the
        // benchmark would start in a smaller cpuset (BenchTest): turn the screen on
        // and show over the lock screen.
        if (Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
            setTurnScreenOn(true);
        } else {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED
                    | WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON);
        }
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        WindowManager.LayoutParams lp = getWindow().getAttributes();
        lp.screenBrightness = 0.01f;
        getWindow().setAttributes(lp);
    }
}
