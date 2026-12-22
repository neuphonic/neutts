// telemetry_apple.m - the usage report's Apple layer (README.md, "Telemetry").
//
// It takes the library's counts (neutts_telemetry_report), adds what only the app can say when the build reports
// every field (NEUTTS_TELEMETRY_FIELDS 3: its version, a debug or release build, where it was installed from), keeps
// each UTC day's counts in one file in the app's caches, and sends each finished day once. Files older than a week go.
// It starts with the first model an app opens that is counted, and only in builds with a URL (NEUTTS_TELEMETRY_URL);
// a process without a bundle identifier (a command-line tool) never starts it.
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#include <os/log.h>
#if !TARGET_OS_IPHONE
#    import <Security/Security.h>
#endif

#include "neutts.h"

#ifndef NEUTTS_TELEMETRY_URL
#    define NEUTTS_TELEMETRY_URL ""
#endif

static const NSTimeInterval kFlushEvery = 15 * 60;
static const NSInteger      kKeepDays   = 7;

static dispatch_queue_t  g_queue;
static dispatch_source_t g_timer;
static NSString *        g_dir;
static NSURL *           g_url;

static NSString * utc_day(NSDate * date) {
    NSDateFormatter * f = [NSDateFormatter new];
    f.locale            = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.timeZone          = [NSTimeZone timeZoneForSecondsFromGMT:0];
    f.dateFormat        = @"yyyy-MM-dd";
    return [f stringFromDate:date];
}

// --- What the app is -----------------------------------------------------------------------------------------------

static NSString * app_version(void) {
    NSDictionary * info = NSBundle.mainBundle.infoDictionary;
    NSString *     v = info[@"CFBundleShortVersionString"], *b = info[@"CFBundleVersion"];
    if (v && b && ![v isEqualToString:b]) return [NSString stringWithFormat:@"%@ (%@)", v, b];
    return v ?: b ?: @"";
}

static NSData * provisioning_profile(void) {
#if TARGET_OS_IPHONE
    NSString * path = [NSBundle.mainBundle pathForResource:@"embedded" ofType:@"mobileprovision"];
#else
    NSString * path = [NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"Contents/embedded.provisionprofile"];
#endif
    return path ? [NSData dataWithContentsOfFile:path] : nil;
}

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
// The profile is a signed plist: a development build's entitlements say <key>get-task-allow</key><true/>.
static BOOL profile_allows_debugger(NSData * profile) {
    NSData * key   = [@"<key>get-task-allow</key>" dataUsingEncoding:NSUTF8StringEncoding];
    NSRange  found = [profile rangeOfData:key options:0 range:NSMakeRange(0, profile.length)];
    if (found.location == NSNotFound) return NO;
    const NSUInteger from  = NSMaxRange(found);
    NSData *         after = [profile subdataWithRange:NSMakeRange(from, MIN((NSUInteger) 64, profile.length - from))];
    NSString *       text  = [[NSString alloc] initWithData:after encoding:NSISOLatin1StringEncoding];
    return [[text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] hasPrefix:@"<true/>"];
}
#endif

static NSString * app_build(void) {
#if TARGET_OS_SIMULATOR
    return @"debug";
#elif TARGET_OS_IPHONE
    NSData * profile = provisioning_profile();
    return profile && profile_allows_debugger(profile) ? @"debug" : @"release";
#else
    BOOL       debug = NO;
    SecTaskRef task  = SecTaskCreateFromSelf(NULL);
    if (task) {
        CFTypeRef v = SecTaskCopyValueForEntitlement(task, CFSTR("com.apple.security.get-task-allow"), NULL);
        debug       = v && CFGetTypeID(v) == CFBooleanGetTypeID() && CFBooleanGetValue((CFBooleanRef) v);
        if (v) CFRelease(v);
        CFRelease(task);
    }
    return debug ? @"debug" : @"release";
#endif
}

static NSString * install_source(void) {
#if TARGET_OS_SIMULATOR
    return @"other";
#elif TARGET_OS_IPHONE
    if (provisioning_profile()) return @"other";  // a development, ad hoc or enterprise build
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSURL * receipt = NSBundle.mainBundle.appStoreReceiptURL;
#    pragma clang diagnostic pop
    if (!receipt) return @"unknown";
    return [receipt.lastPathComponent isEqualToString:@"sandboxReceipt"] ? @"testflight" : @"app_store";
#else
    NSString * receipt = [NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"Contents/_MASReceipt/receipt"];
    return [NSFileManager.defaultManager fileExistsAtPath:receipt] ? @"app_store" : @"other";
#endif
}

// --- A day's file --------------------------------------------------------------------------------------------------

// Adds a report to the day's: counts add up (numbers, bucket arrays, per-key maps), and everything else (versions,
// the device, the model) takes the newer value.
static NSDictionary * merged(NSDictionary * day, NSDictionary * add) {
    NSMutableDictionary * out = day ? [day mutableCopy] : [NSMutableDictionary dictionary];
    for (NSString * k in add) {
        id a = add[k], o = out[k];
        if ([@[ @"schema", @"ram_gb", @"threads" ] containsObject:k]) {
            out[k] = a;
        } else if ([a isKindOfClass:NSNumber.class] && [o isKindOfClass:NSNumber.class]) {
            out[k] = @([o longLongValue] + [a longLongValue]);
        } else if ([a isKindOfClass:NSArray.class] && [o isKindOfClass:NSArray.class] && [a count] == [o count]) {
            NSMutableArray * sum = [NSMutableArray array];
            for (NSUInteger i = 0; i < [a count]; ++i) [sum addObject:@([o[i] longLongValue] + [a[i] longLongValue])];
            out[k] = sum;
        } else if ([a isKindOfClass:NSDictionary.class] && [o isKindOfClass:NSDictionary.class]) {
            NSMutableDictionary * sum = [o mutableCopy];
            for (NSString * kk in a) sum[kk] = @([sum[kk] longLongValue] + [a[kk] longLongValue]);
            out[k] = sum;
        } else {
            out[k] = a;
        }
    }
    return out;
}

static void keep(void) {
    char * json = NULL;
    if (neutts_telemetry_report(&json) != NEUTTS_OK || !json) return;
    NSData * data = [NSData dataWithBytes:json length:strlen(json)];
    neutts_string_free(json);
    NSMutableDictionary * add = [[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] mutableCopy];
    if (![add isKindOfClass:NSDictionary.class] || ![add[@"day"] isKindOfClass:NSString.class]) return;
    if (NEUTTS_TELEMETRY_FIELDS >= 3) {
        add[@"app_version"]    = app_version();
        add[@"app_build"]      = app_build();
        add[@"install_source"] = install_source();
    }

    NSString *     path = [g_dir stringByAppendingPathComponent:[add[@"day"] stringByAppendingPathExtension:@"json"]];
    NSData *       old  = [NSData dataWithContentsOfFile:path];
    NSDictionary * day  = old ? [NSJSONSerialization JSONObjectWithData:old options:0 error:NULL] : nil;
    NSDictionary * out  = merged([day isKindOfClass:NSDictionary.class] ? day : nil, add);
    [[NSJSONSerialization dataWithJSONObject:out options:NSJSONWritingSortedKeys error:NULL] writeToFile:path
                                                                                            atomically:YES];
}

static BOOL send(NSString * path) {
    static NSURLSession *  session;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSURLSessionConfiguration * c = NSURLSessionConfiguration.ephemeralSessionConfiguration;
        c.timeoutIntervalForResource  = 10;
        session                       = [NSURLSession sessionWithConfiguration:c];
    });
    NSData * body = [NSData dataWithContentsOfFile:path];
    if (!body) return NO;
    NSMutableURLRequest * request = [NSMutableURLRequest requestWithURL:g_url
                                                            cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                        timeoutInterval:5];
    request.HTTPMethod            = @"POST";
    request.HTTPBody              = body;
    [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    __block BOOL         ok   = NO;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [[session dataTaskWithRequest:request
                completionHandler:^(NSData * d, NSURLResponse * response, NSError * error) {
                    (void) d;
                    const NSInteger code =
                        [response isKindOfClass:NSHTTPURLResponse.class] ? ((NSHTTPURLResponse *) response).statusCode : 0;
                    ok = !error && code >= 200 && code < 300;
                    dispatch_semaphore_signal(done);
                }] resume];
    dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t) (15 * NSEC_PER_SEC)));
    return ok;
}

// On g_queue: the counts into today's file, then each finished day sent once and any day older than a week dropped.
static void flush(BOOL may_send) {
    keep();
    NSFileManager * fm     = NSFileManager.defaultManager;
    NSString *      today  = utc_day(NSDate.date);
    NSString *      oldest = utc_day([NSDate dateWithTimeIntervalSinceNow:-kKeepDays * 86400.0]);
    for (NSString * name in [fm contentsOfDirectoryAtPath:g_dir error:NULL]) {
        if (![name.pathExtension isEqualToString:@"json"]) continue;
        NSString * day = name.stringByDeletingPathExtension, *path = [g_dir stringByAppendingPathComponent:name];
        if ([day compare:today] != NSOrderedAscending) continue;
        if ([day compare:oldest] == NSOrderedAscending || (may_send && send(path))) {
            [fm removeItemAtPath:path error:NULL];
        }
    }
}

// Once per install, in debug builds: say what is sent and how to stop it.
static void notice(void) {
    NSString * marker = [g_dir stringByAppendingPathComponent:@"notice-shown"];
    if (![app_build() isEqualToString:@"debug"] || [NSFileManager.defaultManager fileExistsAtPath:marker]) {
        return;
    }
    [NSData.data writeToFile:marker atomically:YES];
    os_log(OS_LOG_DEFAULT, "neutts collects anonymous usage counts (calls, languages, speed, errors) to guide "
                           "development; no text or audio. Disable with NEUTTS_TELEMETRY=0.");
}

void nt_telemetry_platform_start(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char * url = NEUTTS_TELEMETRY_URL;
        if (!*url) return;
        g_url = [NSURL URLWithString:@(url)];
        if (!g_url) return;
        NSString * bundle = NSBundle.mainBundle.bundleIdentifier;
        NSString * caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
        if (!bundle || !caches) return;
        g_dir = [[caches stringByAppendingPathComponent:bundle] stringByAppendingPathComponent:@"neutts-telemetry"];
        if (![NSFileManager.defaultManager createDirectoryAtPath:g_dir
                                     withIntermediateDirectories:YES
                                                      attributes:nil
                                                           error:NULL]) {
            return;
        }
        g_queue          = dispatch_queue_create("com.neuphonic.neutts.telemetry",
                                        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
        dispatch_async(g_queue, ^{
            notice();
            flush(YES);
        });

        // Every 15 minutes, when the app leaves the foreground, and as it quits (keeping only: no time to send).
        g_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_queue);
        dispatch_source_set_timer(g_timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t) (kFlushEvery * NSEC_PER_SEC)),
                                  (uint64_t) (kFlushEvery * NSEC_PER_SEC), 60 * NSEC_PER_SEC);
        dispatch_source_set_event_handler(g_timer, ^{ flush(YES); });
        dispatch_resume(g_timer);
        NSNotificationCenter * nc = NSNotificationCenter.defaultCenter;
        for (NSString * name in @[ @"UIApplicationDidEnterBackgroundNotification", @"NSApplicationDidResignActiveNotification" ]) {
            [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification * n) {
                (void) n;
                dispatch_async(g_queue, ^{ flush(YES); });
            }];
        }
        for (NSString * name in @[ @"UIApplicationWillTerminateNotification", @"NSApplicationWillTerminateNotification" ]) {
            [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification * n) {
                (void) n;
                dispatch_sync(g_queue, ^{ flush(NO); });
            }];
        }
    });
}
