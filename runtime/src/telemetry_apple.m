// telemetry_apple.m - the usage report's Apple layer (README.md, "Telemetry").
//
// It takes the library's counts (neutts_telemetry_report), adds what only the app can say when the build reports
// every field (NEUTTS_TELEMETRY_FIELDS 3: its version, a debug or release build, where it was installed from), keeps
// them in the app's caches for up to 30 days and sends them. It works when the app leaves the foreground, as it quits
// and every 15 minutes: never as a model opens or while speech is being generated. It starts with the first counted
// model, and only in builds with a URL (NEUTTS_TELEMETRY_URL); a process without a bundle identifier (a command-line
// tool) never starts it.
//
// counts-<day>.json adds up a UTC day's counts. To send them, one atomic rename makes the file
// outbox-<day>-<random>.json: nothing is added to it again, and its name gives the report's id, so every retry carries
// the same id and the server stores the report once. Later counts of that day start a new file and go as another part
// of the day. neutts 2.0.0 kept <day>.json, which the server may have already: it goes without an id, and the server
// compares it with what 2.0.0 sent.
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#include <fcntl.h>
#include <os/log.h>
#include <sys/file.h>
#include <unistd.h>
#if !TARGET_OS_IPHONE
#    import <Security/Security.h>
#endif

#include "neutts.h"

#ifndef NEUTTS_TELEMETRY_URL
#    define NEUTTS_TELEMETRY_URL ""
#endif

static const NSTimeInterval kFlushEvery = 15 * 60;
static const NSTimeInterval kSendEvery  = 10 * 60;
static const NSTimeInterval kRetry      = 2;    // while speech is being generated
static const NSTimeInterval kQuitWait   = 0.4;  // the longest a quitting app waits for a send
static const NSInteger      kKeepDays   = 30;
static const NSUInteger     kMaxBody    = 4000;  // bytes; the server refuses more than 4096
static NSString * const     kCounts     = @"counts-";
static NSString * const     kOutbox     = @"outbox-";
static NSString * const     kOld        = @"-2.0.0.json";

static dispatch_queue_t  g_queue;
static dispatch_group_t  g_work;  // the flushes and sends under way
static dispatch_source_t g_timer;
static NSString *        g_dir;
static NSURL *           g_url;

// On g_queue:
static NSMutableDictionary * g_unsaved;  // by day: counts a failed write left
static NSTimeInterval        g_last_send;
static BOOL                  g_sending, g_waiting;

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

// Runs the block holding the folder's lock, which processes of the same app share; NO if it stays taken.
static BOOL locked(void (^block)(void)) {
    const int fd = open([g_dir stringByAppendingPathComponent:@"lock"].fileSystemRepresentation,
                        O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return NO;
    BOOL got = NO;
    for (int i = 0; i < 20 && !(got = flock(fd, LOCK_EX | LOCK_NB) == 0); ++i) usleep(5000);
    if (got) block();
    close(fd);
    return got;
}

static NSDictionary * read_json(NSString * path) {
    NSData * data = [NSData dataWithContentsOfFile:path];
    id       json = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
    return [json isKindOfClass:NSDictionary.class] ? json : nil;
}

// The day in a counts file's name, or nil for any other file.
static NSString * day_of(NSString * name) {
    const BOOL ours = [name hasPrefix:kOutbox] || [name hasPrefix:kCounts];  // of the same length
    NSString * s    = ours ? [name substringFromIndex:kOutbox.length] : name;
    if (![name.pathExtension isEqualToString:@"json"] ||
        [s rangeOfString:@"^\\d{4}-\\d{2}-\\d{2}[-.]" options:NSRegularExpressionSearch].location == NSNotFound) {
        return nil;
    }
    return [s substringToIndex:10];
}

static NSArray * names(void) {
    return [[NSFileManager.defaultManager contentsOfDirectoryAtPath:g_dir error:NULL]
        sortedArrayUsingSelector:@selector(compare:)];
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

static NSString * random_json(void) {
    return [NSString stringWithFormat:@"-%@.json", NSUUID.UUID.UUIDString.lowercaseString];
}

// Adds g_unsaved to counts-<day><suffix>; what can't be written is tried again next time.
static void save(NSString * suffix) {
    for (NSString * day in g_unsaved.allKeys) {
        NSString *     name = [NSString stringWithFormat:@"%@%@%@", kCounts, day, suffix];
        NSString *     path = [g_dir stringByAppendingPathComponent:name];
        NSDictionary * sum  = merged(read_json(path), g_unsaved[day]);
        NSData *       data = [NSJSONSerialization dataWithJSONObject:sum options:NSJSONWritingSortedKeys error:NULL];
        if ([data writeToFile:path atomically:YES]) [g_unsaved removeObjectForKey:day];
    }
}

// The library's counts into their day's file.
static void keep(void) {
    char * json = NULL;
    if (neutts_telemetry_report(&json) == NEUTTS_OK && json) {
        NSData * data = [NSData dataWithBytes:json length:strlen(json)];
        neutts_string_free(json);
        NSMutableDictionary * add = [[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] mutableCopy];
        if ([add isKindOfClass:NSDictionary.class] && [add[@"day"] isKindOfClass:NSString.class]) {
            if (NEUTTS_TELEMETRY_FIELDS >= 3) {
                add[@"app_version"]    = app_version();
                add[@"app_build"]      = app_build();
                add[@"install_source"] = install_source();
            }
            g_unsaved[add[@"day"]] = merged(g_unsaved[add[@"day"]], add);
        }
    }
    if (g_unsaved.count == 0 || ![NSFileManager.defaultManager createDirectoryAtPath:g_dir
                                                        withIntermediateDirectories:YES
                                                                         attributes:nil
                                                                              error:NULL]) {
        return;
    }
    notice();
    if (!locked(^{ save(@".json"); })) save(random_json());  // a file of its own needs no lock
}

static void purge(void) {
    NSString * oldest = utc_day([NSDate dateWithTimeIntervalSinceNow:-kKeepDays * 86400.0]);
    for (NSString * name in names()) {
        NSString * day = day_of(name);
        if (day && [day compare:oldest] == NSOrderedAscending) {
            [NSFileManager.defaultManager removeItemAtPath:[g_dir stringByAppendingPathComponent:name] error:NULL];
        }
    }
}

// --- Sending -------------------------------------------------------------------------------------------------------

static NSMutableSet<NSString *> * g_sent;  // on g_queue: outbox files the server has that couldn't be deleted

static NSString * last_send_path(void) { return [g_dir stringByAppendingPathComponent:@"last-send"]; }

static void set_last_send(NSTimeInterval t) {
    g_last_send = t;
    if (t > 0) {
        NSString * text = [NSString stringWithFormat:@"%.0f", t];
        [text writeToFile:last_send_path() atomically:YES encoding:NSUTF8StringEncoding error:NULL];
    } else {
        unlink(last_send_path().fileSystemRepresentation);
    }
}

static BOOL due(void) {
    NSString * text = [NSString stringWithContentsOfFile:last_send_path() encoding:NSUTF8StringEncoding error:NULL];
    const NSTimeInterval last = MAX(g_last_send, text.doubleValue), now = NSDate.date.timeIntervalSince1970;
    return now < last || now - last >= kSendEvery;
}

// The outbox file to send: one that waits, else the oldest day's file, renamed. nil: nothing waits.
static NSString * next_file(void) {
    for (NSString * name in names()) {
        if ([name hasPrefix:kOutbox] && day_of(name) && ![g_sent containsObject:name]) return name;
    }
    __block NSString * out = nil;
    locked(^{
        for (NSString * name in names()) {
            NSString * day = day_of(name);
            if (!day || [name hasPrefix:kOutbox]) continue;
            NSString * end = [name hasPrefix:kCounts] ? random_json() : kOld;
            NSString * to  = [NSString stringWithFormat:@"%@%@%@", kOutbox, day, end];
            if (rename([g_dir stringByAppendingPathComponent:name].fileSystemRepresentation,
                       [g_dir stringByAppendingPathComponent:to].fileSystemRepresentation) == 0) {
                out = to;
            }
            return;
        }
    });
    return out;
}

static NSString * report_id(NSString * name) {
    NSData *      data = [[day_of(name) stringByAppendingString:name] dataUsingEncoding:NSUTF8StringEncoding];
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG) data.length, digest);
    NSMutableString * hex = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) [hex appendFormat:@"%02x", digest[i]];
    return hex;
}

// The report as sent. Past kMaxBody its per-key maps become one key each, "other": the counts stay.
static NSData * body_of(NSMutableDictionary * report) {
    NSData * body = nil;
    for (NSString * k in @[ @"", @"voices", @"unsupported_languages", @"errors", @"languages" ]) {
        if ([report[k] count] > 0) report[k] = @{ @"other" : [[report[k] allValues] valueForKeyPath:@"@sum.self"] };
        body = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:NULL];
        if (body.length <= kMaxBody) break;
    }
    return body;
}

// The connection was never made, so the server can't have the report.
static BOOL never_connected(NSError * error) {
    switch (error.code) {
        case NSURLErrorNotConnectedToInternet:
        case NSURLErrorCannotFindHost:
        case NSURLErrorDNSLookupFailed:
        case NSURLErrorCannotConnectToHost:
        case NSURLErrorDataNotAllowed: return [error.domain isEqualToString:NSURLErrorDomain];
        default: return NO;
    }
}

static void flush(BOOL quitting);

// On g_queue: sends one report, then the next, until none waits, one isn't taken or speech is being generated.
static void send_next(BOOL quitting) {
    static NSURLSession *  session;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSURLSessionConfiguration * c = NSURLSessionConfiguration.ephemeralSessionConfiguration;
        c.timeoutIntervalForResource  = 10;
        session                       = [NSURLSession sessionWithConfiguration:c];
    });
    g_sending = NO;
    if (!quitting && neutts_telemetry_busy()) {
        flush(NO);
        return;
    }
    NSString * name = next_file();
    if (!name) return;
    NSString *            path   = [g_dir stringByAppendingPathComponent:name];
    NSMutableDictionary * report = [read_json(path) mutableCopy];
    if (!report) {  // damaged
        unlink(path.fileSystemRepresentation);
        return;
    }
    if (![name hasSuffix:kOld]) report[@"report_id"] = report_id(name);
    NSMutableURLRequest * request = [NSMutableURLRequest requestWithURL:g_url
                                                            cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                        timeoutInterval:5];
    request.HTTPMethod            = @"POST";
    request.HTTPBody              = body_of(report);
    [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];

    // Written before the send, which the server may have even if this process ends before the answer.
    const NSTimeInterval before = g_last_send;
    set_last_send(NSDate.date.timeIntervalSince1970);
    g_sending = YES;
    dispatch_group_enter(g_work);
    [[session dataTaskWithRequest:request
                completionHandler:^(NSData * d, NSURLResponse * response, NSError * error) {
                    (void) d;
                    const NSInteger code = [response isKindOfClass:NSHTTPURLResponse.class]
                                               ? ((NSHTTPURLResponse *) response).statusCode
                                               : 0;
                    // Taken, or refused as it is, which a retry can't change.
                    const BOOL done =
                        !error && ((code >= 200 && code < 300) || code == 400 || code == 413 || code == 415);
                    const BOOL left = done && unlink(path.fileSystemRepresentation) != 0;
                    dispatch_async(g_queue, ^{
                        g_sending = NO;
                        if (left) [g_sent addObject:name];
                        if (error && never_connected(error)) set_last_send(before);
                        if (done) send_next(quitting);
                        dispatch_group_leave(g_work);
                    });
                }] resume];
}

// On g_queue: keeps the counts and sends what waits.
static void flush(BOOL quitting) {
    if (!quitting && neutts_telemetry_busy()) {
        if (g_waiting) return;
        g_waiting = YES;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t) (kRetry * NSEC_PER_SEC)), g_queue, ^{
            g_waiting = NO;
            flush(NO);
        });
        return;
    }
    keep();
    purge();
    if (!g_sending && due()) send_next(quitting);
}

#if TARGET_OS_IPHONE
// Holds off the app's suspension while it keeps and sends; when the system ends that time, it only keeps.
static void flush_in_background(void) {
    dispatch_semaphore_t wake = dispatch_semaphore_create(0);
    __block BOOL         over = NO;
    [NSProcessInfo.processInfo
        performExpiringActivityWithReason:@"NeuTTS usage counts"
                               usingBlock:^(BOOL expired) {
                                   if (expired) {
                                       over = YES;
                                       dispatch_semaphore_signal(wake);
                                       dispatch_sync(g_queue, ^{ keep(); });
                                       return;
                                   }
                                   while (!over && neutts_telemetry_busy()) {
                                       dispatch_semaphore_wait(
                                           wake, dispatch_time(DISPATCH_TIME_NOW, (int64_t) (kRetry * NSEC_PER_SEC)));
                                   }
                                   if (over) return;
                                   dispatch_group_async(g_work, g_queue, ^{ flush(NO); });
                                   dispatch_group_notify(g_work, g_queue, ^{ dispatch_semaphore_signal(wake); });
                                   dispatch_semaphore_wait(wake, DISPATCH_TIME_FOREVER);
                               }];
}
#endif

static void quit(void) {
    const dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, (int64_t) (kQuitWait * NSEC_PER_SEC));
    // Ahead of the queue's own low priority, which would leave the work waiting on a busy device.
    dispatch_block_t work = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS,
                                                                 QOS_CLASS_USER_INITIATED, 0, ^{ flush(YES); });
    dispatch_group_async(g_work, g_queue, work);
    dispatch_group_wait(g_work, deadline);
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
        g_dir     = [[caches stringByAppendingPathComponent:bundle] stringByAppendingPathComponent:@"neutts-telemetry"];
        g_unsaved = [NSMutableDictionary dictionary];
        g_sent    = [NSMutableSet set];
        g_work    = dispatch_group_create();
        dispatch_queue_attr_t low =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        g_queue = dispatch_queue_create("com.neuphonic.neutts.telemetry", low);
        g_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_queue);
        dispatch_source_set_timer(g_timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t) (kFlushEvery * NSEC_PER_SEC)),
                                  (uint64_t) (kFlushEvery * NSEC_PER_SEC), 60 * NSEC_PER_SEC);
        dispatch_source_set_event_handler(g_timer, ^{ flush(NO); });
        dispatch_resume(g_timer);

        NSNotificationCenter * nc = NSNotificationCenter.defaultCenter;
#if TARGET_OS_IPHONE
        [nc addObserverForName:@"UIApplicationDidEnterBackgroundNotification"
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification * n) {
                        (void) n;
                        flush_in_background();
                    }];
#else
        [nc addObserverForName:@"NSApplicationDidResignActiveNotification"
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification * n) {
                        (void) n;
                        dispatch_async(g_queue, ^{ flush(NO); });
                    }];
#endif
        for (NSString * name in @[ @"UIApplicationWillTerminateNotification", @"NSApplicationWillTerminateNotification" ]) {
            [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification * n) {
                (void) n;
                quit();
            }];
        }
    });
}
