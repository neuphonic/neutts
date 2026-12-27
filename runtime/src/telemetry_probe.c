// telemetry_probe.c - libneutts_telemetry.so, the AAR's Java layer's (com.neuphonic.neutts.Telemetry) way to the usage
// report. It is a few KB and never loads libneutts: it reads the counts only when the app has loaded libneutts itself,
// so an app that doesn't use NeuTTS in a run doesn't load it.
#include <dlfcn.h>
#include <jni.h>
#include <stddef.h>

typedef int (*busy_fn)(void);
typedef int (*report_fn)(char ** out_json);
typedef void (*free_fn)(char * s);

// "" while the process is generating speech; otherwise, with take, the counts since the last call (NULL: none).
JNIEXPORT jstring JNICALL Java_com_neuphonic_neutts_Telemetry_nativeReport(JNIEnv * env, jclass cls, jboolean take) {
    (void) cls;
    void * lib = dlopen("libneutts.so", RTLD_NOW | RTLD_NOLOAD);  // NULL: this process hasn't loaded libneutts
    if (!lib) return NULL;
    busy_fn   busy = (busy_fn) dlsym(lib, "neutts_telemetry_busy");
    report_fn report = (report_fn) dlsym(lib, "neutts_telemetry_report");
    free_fn   release = (free_fn) dlsym(lib, "neutts_string_free");
    jstring   s = NULL;
    char *    json = NULL;
    if (busy && busy()) {
        s = (*env)->NewStringUTF(env, "");
    } else if (take && report && release && report(&json) == 0 && json) {
        s = (*env)->NewStringUTF(env, json);  // the report is ASCII, so this is its modified UTF-8 too
        release(json);
    }
    dlclose(lib);  // undoes this dlopen only: the app's own load stays
    return s;
}
