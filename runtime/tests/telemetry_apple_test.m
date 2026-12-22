// telemetry_apple_test.m - the Apple layer (src/telemetry_apple.m) end to end on a Mac. This test is an app as far as
// the layer can tell (its Info.plist is linked in: tests/telemetry_test_info.plist). It opts in, speaks, quits, and
// finds the day's counts in its caches, with the app's own fields added when the build reports every field. It also
// leaves a finished day's file there and checks that the layer sends it and removes it (run a server at
// NEUTTS_TELEMETRY_URL first). In builds without a URL or without reporting it checks that nothing is written.
// With --caller-sends it checks the Python package's way instead: after neutts_telemetry_caller_sends() the layer
// never starts, and the counts are left for the caller.
//
//   neutts-telemetry-apple-test <backbone.gguf> <decoder.gguf> <voice.mtv> <voice transcript .txt> <data dir>
//                               [--caller-sends]
#import <Foundation/Foundation.h>

#include "neutts.h"

static int failures = 0;

#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL telemetry_apple_test.m:%d: ", __LINE__); \
            fprintf(stderr, __VA_ARGS__);                                 \
            fputc('\n', stderr);                                          \
            failures++;                                                   \
        }                                                                 \
    } while (0)

static NSString * utc_day(NSTimeInterval from_now) {
    NSDateFormatter * f = [NSDateFormatter new];
    f.locale            = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.timeZone          = [NSTimeZone timeZoneForSecondsFromGMT:0];
    f.dateFormat        = @"yyyy-MM-dd";
    return [f stringFromDate:[NSDate dateWithTimeIntervalSinceNow:from_now]];
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        const BOOL caller_sends = argc == 7 && strcmp(argv[6], "--caller-sends") == 0;
        if (argc != 6 && !caller_sends) {
            fprintf(stderr,
                    "usage: %s <backbone.gguf> <decoder.gguf> <voice.mtv> <voice transcript .txt> <data dir> "
                    "[--caller-sends]\n",
                    argv[0]);
            return 2;
        }
        NSString * bundle = NSBundle.mainBundle.bundleIdentifier;
        if (!bundle) {
            fprintf(stderr, "no bundle identifier: the Info.plist wasn't linked in\n");
            return 2;
        }
        NSString * caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
        NSString * dir    = [[caches stringByAppendingPathComponent:bundle] stringByAppendingPathComponent:@"neutts-telemetry"];
        [NSFileManager.defaultManager removeItemAtPath:[caches stringByAppendingPathComponent:bundle] error:NULL];

        NSString * transcript = [[NSString stringWithContentsOfFile:@(argv[4]) encoding:NSUTF8StringEncoding error:NULL]
            stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        neutts_options o = neutts_options_default();
        o.data_dir       = argv[5];
        o.telemetry      = 1;
        neutts_model * m = NULL;
        neutts_voice * v = NULL;
        neutts_audio * a = NULL;
        if (caller_sends) neutts_telemetry_caller_sends();
        CHECK(neutts_model_open(argv[1], argv[2], &o, &m) == NEUTTS_OK, "model: %s", neutts_last_error());
        CHECK(neutts_voice_open(m, argv[3], transcript.UTF8String, "en", &v) == NEUTTS_OK, "voice: %s",
              neutts_last_error());
        CHECK(neutts_synthesize(m, v, "Hello there.", "en", 0, &a) == NEUTTS_OK, "synthesis: %s", neutts_last_error());
        neutts_audio_free(a);
        neutts_voice_close(v);
        neutts_model_close(m);

        if (caller_sends) {
            [NSNotificationCenter.defaultCenter postNotificationName:@"NSApplicationWillTerminateNotification" object:nil];
            CHECK(![NSFileManager.defaultManager fileExistsAtPath:dir], "the layer started: %s exists", dir.UTF8String);
            char * json = NULL;
            if (NEUTTS_TELEMETRY_DEFAULT < 0) {
                CHECK(neutts_telemetry_report(&json) == NEUTTS_OK && !json, "counts in a build without reporting");
            } else {
                CHECK(neutts_telemetry_report(&json) == NEUTTS_OK && json && strstr(json, "\"synth_oneshot\":1"),
                      "the counts weren't left for the caller: %s", json ? json : "(none)");
            }
            neutts_string_free(json);
#ifdef NEUTTS_TELEMETRY_URL
            CHECK(strcmp(neutts_telemetry_url(), NEUTTS_TELEMETRY_URL) == 0, "neutts_telemetry_url: %s",
                  neutts_telemetry_url());
#endif
            [NSFileManager.defaultManager removeItemAtPath:[caches stringByAppendingPathComponent:bundle] error:NULL];
            fprintf(stderr, "telemetry_apple_test --caller-sends: %s\n", failures ? "FAILED" : "ok");
            return failures ? 1 : 0;
        }

        // Quitting keeps what is left: the counts end up in today's file either way.
        [NSNotificationCenter.defaultCenter postNotificationName:@"NSApplicationWillTerminateNotification" object:nil];
        if (!*NEUTTS_TELEMETRY_URL || NEUTTS_TELEMETRY_DEFAULT < 0) {
            CHECK(![NSFileManager.defaultManager fileExistsAtPath:dir], "%s exists in a build that doesn't report",
                  dir.UTF8String);
            fprintf(stderr, "telemetry_apple_test: %s\n", failures ? "FAILED" : "ok");
            return failures ? 1 : 0;
        }
        NSString *     today = [dir stringByAppendingPathComponent:[utc_day(0) stringByAppendingPathExtension:@"json"]];
        NSData *       data  = [NSData dataWithContentsOfFile:today];
        NSDictionary * day   = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
        CHECK([day isKindOfClass:NSDictionary.class], "no day file at %s", today.UTF8String);
        CHECK([day[@"app_id"] isEqual:bundle], "app_id %s", [day[@"app_id"] description].UTF8String);
        if (NEUTTS_TELEMETRY_FIELDS >= 3) {
            CHECK([day[@"app_version"] isEqual:@"1.0 (7)"], "app_version %s",
                  [day[@"app_version"] description].UTF8String);
            CHECK(([@[ @"debug", @"release" ] containsObject:day[@"app_build"]]), "app_build %s",
                  [day[@"app_build"] description].UTF8String);
            CHECK([day[@"install_source"] isEqual:@"other"], "install_source %s",
                  [day[@"install_source"] description].UTF8String);
        } else {
            CHECK(!day[@"app_version"] && !day[@"app_build"] && !day[@"install_source"], "app fields below level 3");
        }
        CHECK([day[@"model_opens"] isEqual:@1] && [day[@"synth_oneshot"] isEqual:@1], "counts: %s",
              day.description.UTF8String);
        printf("%s\n", data ? [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding].UTF8String : "");

        {
            // A finished day is sent when the app leaves the foreground, then removed.
            NSString * yesterday =
                [dir stringByAppendingPathComponent:[utc_day(-86400) stringByAppendingPathExtension:@"json"]];
            [data writeToFile:yesterday atomically:YES];
            [NSNotificationCenter.defaultCenter postNotificationName:@"NSApplicationDidResignActiveNotification"
                                                              object:nil];
            for (int i = 0; i < 100 && [NSFileManager.defaultManager fileExistsAtPath:yesterday]; ++i) usleep(100000);
            CHECK(![NSFileManager.defaultManager fileExistsAtPath:yesterday], "the finished day wasn't sent to %s",
                  NEUTTS_TELEMETRY_URL);
            CHECK([NSFileManager.defaultManager fileExistsAtPath:today], "today's file was sent before the day ended");
        }
        [NSFileManager.defaultManager removeItemAtPath:[caches stringByAppendingPathComponent:bundle] error:NULL];
        fprintf(stderr, "telemetry_apple_test: %s\n", failures ? "FAILED" : "ok");
        return failures ? 1 : 0;
    }
}
