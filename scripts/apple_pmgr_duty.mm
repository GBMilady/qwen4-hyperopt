// apple_pmgr_duty.mm — Unprivileged 24.0 MHz Apple Silicon PMGR Hardware Duty-Cycle & Energy Monitor
//
// Reads live per-domain hardware power-gating residency counters from IOReport ("SoC Stats" /
// "PMGR Counters") and resolves DEV<N> IDs dynamically via IODeviceTree:/arm-io/pmgr (zero sudo,
// unprivileged userspace, works on stock macOS across Apple Silicon generations), alongside IOReport
// ("Energy Model") rail power.
//
// Note on counter polarity: PMGR DEV<N> counters accumulate off/power-gated residency ticks.
// Normalizing against the window's max off-residency tick count across permanently-gated domains
// eliminates PMGR firmware snapshot jitter and yields exact [0%, 100%] active duty cycle:
//   active_pct = 100.0 * (1.0 - off_ticks / window_max_off_ticks).
//
// Build:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework IOKit \
//     scripts/apple_pmgr_duty.mm -o apple_pmgr_duty
//
// Usage:
//   ./apple_pmgr_duty [--ms 1000] [--all] [--json]
//   ./apple_pmgr_duty [--all] [--json] -- <command> [args...]

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <spawn.h>
#import <sys/wait.h>
#import <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

extern char ** environ;

typedef struct __IOReportSubscriptionRef * IOReportSubscriptionRef;
typedef CFDictionaryRef (*PFN_IORepCopyCh)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef IOReportSubscriptionRef (*PFN_IORepCreateSub)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*PFN_IORepCreateSamples)(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*PFN_IORepCreateDelta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int (*PFN_IORepIterate)(CFDictionaryRef, int (^)(CFDictionaryRef));
typedef CFStringRef (*PFN_IORepChName)(CFDictionaryRef);
typedef CFStringRef (*PFN_IORepSubGrp)(CFDictionaryRef);
typedef CFStringRef (*PFN_IORepUnit)(CFDictionaryRef);
typedef int (*PFN_IORepFmt)(CFDictionaryRef);
typedef int64_t (*PFN_IORepSimpleInt)(CFDictionaryRef, int32_t);

static double now_sec() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double) mach_absolute_time() * (double) tb.numer / (double) tb.denom * 1e-9;
}

static std::map<int, std::string> load_pmgr_device_names() {
    std::map<int, std::string> out;
    io_registry_entry_t pmgr = IORegistryEntryFromPath(kIOMainPortDefault, "IODeviceTree:/arm-io/pmgr");
    if (!pmgr) {
        return out;
    }
    CFDataRef devs = (CFDataRef) IORegistryEntryCreateCFProperty(pmgr, CFSTR("devices"), kCFAllocatorDefault, 0);
    if (devs && CFGetTypeID(devs) == CFDataGetTypeID()) {
        const uint8_t * ptr = CFDataGetBytePtr(devs);
        const size_t len = (size_t) CFDataGetLength(devs);
        if (len % 48 == 0) {
            for (size_t off = 0; off + 48 <= len; off += 48) {
                uint16_t dev_id = 0;
                memcpy(&dev_id, ptr + off + 26, sizeof(dev_id));
                char name_buf[17];
                memcpy(name_buf, ptr + off + 32, 16);
                name_buf[16] = '\0';
                bool ascii_ok = (name_buf[0] != '\0');
                for (size_t j = 0; ascii_ok && name_buf[j] != '\0'; ++j) {
                    const unsigned char ch = (unsigned char) name_buf[j];
                    if (ch < 0x20 || ch > 0x7E) ascii_ok = false;
                }
                if (ascii_ok) {
                    out[(int) dev_id] = std::string(name_buf);
                }
            }
        }
    }
    if (devs) CFRelease(devs);
    IOObjectRelease(pmgr);
    return out;
}

static bool is_accelerator_domain(const std::string & name) {
    static const char * kPrefixes[] = {
        "ANE", "MSR", "VENC", "VDEC", "AVE", "JPG", "JPEG", "PRORES", "ISP", "GFX", "AMX", "DISP", "DCP"
    };
    for (const char * p : kPrefixes) {
        if (name.rfind(p, 0) == 0) {
            return true;
        }
    }
    return false;
}

struct DomainSample {
    int         dev_id;
    std::string channel;
    std::string name;
    int64_t     off_ticks;
    double      active_pct;
};

struct IORepHandle {
    IOReportSubscriptionRef sub    = nullptr;
    CFMutableDictionaryRef  sub_ch = nullptr;
    CFDictionaryRef         s0     = nullptr;

    IORepHandle() = default;
    IORepHandle(const IORepHandle &) = delete;
    IORepHandle & operator=(const IORepHandle &) = delete;
    IORepHandle(IORepHandle && o) noexcept : sub(o.sub), sub_ch(o.sub_ch), s0(o.s0) {
        o.sub = nullptr; o.sub_ch = nullptr; o.s0 = nullptr;
    }
    ~IORepHandle() {
        if (s0)     CFRelease(s0);
        if (sub_ch) CFRelease(sub_ch);
        if (sub)    CFRelease(sub);
    }
};

static void print_usage(const char * argv0) {
    fprintf(stderr,
        "Usage:\n"
        "  %s [--ms <duration_ms>] [--all] [--json]\n"
        "  %s [--all] [--json] -- <command> [args...]\n"
        "\n"
        "Samples unprivileged 24.0 MHz Apple Silicon PMGR active-cycle counters\n"
        "(IOReport 'SoC Stats' / 'PMGR Counters') and IOReport 'Energy Model' rails.\n",
        argv0, argv0);
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        int  duration_ms = 1000;
        bool show_all    = false;
        bool json_out    = false;
        int  cmd_idx     = -1;

        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--") == 0) {
                cmd_idx = i + 1;
                break;
            } else if (strcmp(argv[i], "--ms") == 0 && i + 1 < argc) {
                duration_ms = std::max(50, atoi(argv[++i]));
            } else if (strcmp(argv[i], "--all") == 0) {
                show_all = true;
            } else if (strcmp(argv[i], "--json") == 0) {
                json_out = true;
            } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
                print_usage(argv[0]);
                return 0;
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                print_usage(argv[0]);
                return 2;
            }
        }
        if (cmd_idx >= argc) {
            cmd_idx = -1;
        }

        void * lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
        if (!lib) {
            fprintf(stderr, "error: failed to load /usr/lib/libIOReport.dylib\n");
            return 1;
        }
        auto copyCh        = (PFN_IORepCopyCh) dlsym(lib, "IOReportCopyChannelsInGroup");
        auto createSub     = (PFN_IORepCreateSub) dlsym(lib, "IOReportCreateSubscription");
        auto createSamples = (PFN_IORepCreateSamples) dlsym(lib, "IOReportCreateSamples");
        auto createDelta   = (PFN_IORepCreateDelta) dlsym(lib, "IOReportCreateSamplesDelta");
        auto iterate       = (PFN_IORepIterate) dlsym(lib, "IOReportIterate");
        auto chName        = (PFN_IORepChName) dlsym(lib, "IOReportChannelGetChannelName");
        auto subGrp        = (PFN_IORepSubGrp) dlsym(lib, "IOReportChannelGetSubGroup");
        auto chUnit        = (PFN_IORepUnit) dlsym(lib, "IOReportChannelGetUnitLabel");
        auto getFmt        = (PFN_IORepFmt) dlsym(lib, "IOReportChannelGetFormat");
        auto simpleInt     = (PFN_IORepSimpleInt) dlsym(lib, "IOReportSimpleGetIntegerValue");

        if (!copyCh || !createSub || !createSamples || !createDelta || !iterate ||
            !chName || !subGrp || !chUnit || !getFmt || !simpleInt) {
            fprintf(stderr, "error: required IOReport symbols unavailable\n");
            return 1;
        }

        auto open_sub = [&](CFStringRef grp, CFStringRef sub) -> IORepHandle {
            IORepHandle h;
            CFDictionaryRef ch = copyCh(grp, sub, 0, 0, 0);
            if (!ch) return h;
            CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
            CFRelease(ch);
            h.sub = createSub(nullptr, mch, &h.sub_ch, 0, nullptr);
            CFRelease(mch);
            if (h.sub && h.sub_ch) {
                h.s0 = createSamples(h.sub, h.sub_ch, nullptr);
            }
            return h;
        };

        const auto pmgr_names = load_pmgr_device_names();
        IORepHandle soc_h = open_sub(CFSTR("SoC Stats"), CFSTR("PMGR Counters"));
        IORepHandle eng_h = open_sub(CFSTR("Energy Model"), nullptr);
        const double t0 = now_sec();

        int child_rc = 0;
        if (cmd_idx > 0) {
            pid_t pid = 0;
            int rc = posix_spawnp(&pid, argv[cmd_idx], nullptr, nullptr, &argv[cmd_idx], environ);
            if (rc != 0) {
                fprintf(stderr, "error: failed to spawn '%s': %s\n", argv[cmd_idx], strerror(rc));
                return 127;
            }
            int status = 0;
            pid_t wr = -1;
            do {
                wr = waitpid(pid, &status, 0);
            } while (wr < 0 && errno == EINTR);
            if (wr < 0) {
                fprintf(stderr, "error: waitpid failed: %s\n", strerror(errno));
                child_rc = 1;
            } else if (WIFEXITED(status)) {
                child_rc = WEXITSTATUS(status);
            } else if (WIFSIGNALED(status)) {
                child_rc = 128 + WTERMSIG(status);
            }
        } else {
            usleep((useconds_t) duration_ms * 1000u);
        }

        const double dt = std::max(1e-6, now_sec() - t0);

        struct RawDomain {
            int         dev_id;
            std::string channel;
            std::string name;
            int64_t     off_ticks;
        };
        std::vector<RawDomain> raw_domains;
        int64_t max_off_ticks = 0;
        auto * raw_ptr = &raw_domains;
        auto * max_ptr = &max_off_ticks;
        if (soc_h.s0 && soc_h.sub && soc_h.sub_ch) {
            CFDictionaryRef s1 = createSamples(soc_h.sub, soc_h.sub_ch, nullptr);
            CFDictionaryRef delta = s1 ? createDelta(soc_h.s0, s1, nullptr) : nullptr;
            if (delta) {
                iterate(delta, ^int(CFDictionaryRef c) {
                    if (getFmt(c) != 1) return 0;
                    CFStringRef nm = chName(c);
                    if (!nm) return 0;
                    NSString * nsNm = (__bridge NSString *) nm;
                    if (![nsNm hasPrefix:@"DEV"]) return 0;
                    const char * cstr = [nsNm UTF8String];
                    if (!cstr) return 0;
                    int dev_id = atoi(cstr + 3);
                    int64_t ticks = simpleInt(c, 0);
                    if (ticks < 0) {
                        // Unwrap 32-bit counter rollover for windows > 178.95s
                        ticks += (int64_t) (1ULL << 32);
                    }
                    if (ticks > *max_ptr) *max_ptr = ticks;
                    std::string dname = cstr;
                    auto it = pmgr_names.find(dev_id);
                    if (it != pmgr_names.end()) {
                        dname = it->second;
                    }
                    raw_ptr->push_back({dev_id, std::string(cstr), dname, ticks});
                    return 0;
                });
                CFRelease(delta);
            }
            if (s1) CFRelease(s1);
        }

        std::vector<DomainSample> domains;
        const double expected_ticks = 24.0e6 * dt;
        // Fall back to 24 MHz wall-clock timebase if no domain was mostly off during the window
        // (or if max_off_ticks looks implausibly skewed vs wall-clock ticks).
        const double denom = (max_off_ticks > 0 && (double) max_off_ticks >= 0.5 * expected_ticks &&
                              (double) max_off_ticks <= 2.0 * expected_ticks)
            ? (double) max_off_ticks
            : expected_ticks;
        for (const auto & r : raw_domains) {
            double off_frac = std::clamp((double) r.off_ticks / denom, 0.0, 1.0);
            double active_pct = 100.0 * (1.0 - off_frac);
            if (show_all || (is_accelerator_domain(r.name) && active_pct >= 0.05)) {
                domains.push_back({r.dev_id, r.channel, r.name, r.off_ticks, active_pct});
            }
        }

        std::map<std::string, double> watts;
        auto * watts_ptr = &watts;
        if (eng_h.s0 && eng_h.sub && eng_h.sub_ch) {
            CFDictionaryRef s1 = createSamples(eng_h.sub, eng_h.sub_ch, nullptr);
            CFDictionaryRef delta = s1 ? createDelta(eng_h.s0, s1, nullptr) : nullptr;
            if (delta) {
                iterate(delta, ^int(CFDictionaryRef c) {
                    if (getFmt(c) != 1) return 0;
                    CFStringRef nm = chName(c);
                    CFStringRef u  = chUnit(c);
                    if (!nm) return 0;
                    NSString * nsNm = (__bridge NSString *) nm;
                    if ([nsNm isEqualToString:@"CPU Energy"] || [nsNm isEqualToString:@"GPU Energy"] ||
                        [nsNm isEqualToString:@"ANE"] || [nsNm isEqualToString:@"MSR"] ||
                        [nsNm isEqualToString:@"DRAM"] || [nsNm isEqualToString:@"AVE"] ||
                        [nsNm isEqualToString:@"ISP"]) {
                        int64_t v = simpleInt(c, 0);
                        NSString * nsU = u
                            ? [(__bridge NSString *) u stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]]
                            : nil;
                        double sc = [nsU isEqualToString:@"nJ"] ? 1e-9 :
                                    [nsU isEqualToString:@"uJ"] ? 1e-6 :
                                    [nsU isEqualToString:@"mJ"] ? 1e-3 :
                                    [nsU isEqualToString:@"J"]  ? 1.0  : 1e-3;
                        const char * kstr = [nsNm UTF8String];
                        if (kstr) {
                            (*watts_ptr)[kstr] += ((double) v * sc) / dt;
                        }
                    }
                    return 0;
                });
                CFRelease(delta);
            }
            if (s1) CFRelease(s1);
        }

        std::sort(domains.begin(), domains.end(), [](const DomainSample & a, const DomainSample & b) {
            if (a.active_pct != b.active_pct) return a.active_pct > b.active_pct;
            return a.dev_id < b.dev_id;
        });

        if (json_out) {
            NSMutableArray * domArr = [NSMutableArray array];
            for (const auto & d : domains) {
                NSString * nsCh  = [NSString stringWithUTF8String:d.channel.c_str()] ?: @"";
                NSString * nsDom = [NSString stringWithUTF8String:d.name.c_str()] ?: nsCh;
                [domArr addObject:@{
                    @"channel": nsCh,
                    @"dev_id": @(d.dev_id),
                    @"dev_hex": [NSString stringWithFormat:@"0x%03x", d.dev_id],
                    @"domain": nsDom,
                    @"off_ticks": @(d.off_ticks),
                    @"active_pct": @(d.active_pct),
                }];
            }
            NSMutableDictionary * wDict = [NSMutableDictionary dictionary];
            for (const auto & kv : watts) {
                wDict[[NSString stringWithUTF8String:kv.first.c_str()]] = @(kv.second);
            }
            NSDictionary * root = @{
                @"elapsed_s": @(dt),
                @"child_rc": @(child_rc),
                @"pmgr_domains_mapped": @((int) pmgr_names.size()),
                @"window_max_off_ticks": @(max_off_ticks),
                @"energy_watts": wDict,
                @"pmgr_duty": domArr,
            };
            NSData * jd = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted error:nil];
            fwrite(jd.bytes, 1, jd.length, stdout);
            fputc('\n', stdout);
        } else {
            fprintf(stdout, "\n=== Apple Silicon PMGR Hardware Duty-Cycle & Energy (dt=%.3fs, %zu DT domains, ref_ticks=%lld) ===\n",
                    dt, pmgr_names.size(), (long long) max_off_ticks);
            if (!watts.empty()) {
                fprintf(stdout, "Energy Rails:");
                for (const auto & kv : watts) {
                    fprintf(stdout, "  %s=%.3f W", kv.first.c_str(), kv.second);
                }
                fprintf(stdout, "\n");
            }
            fprintf(stdout, "  %-8s | %-6s | %-18s | %12s | %8s\n",
                    "Channel", "DevID", "PMGR Domain", "Off Ticks", "Active %");
            fprintf(stdout, "  ---------+--------+--------------------+--------------+---------\n");
            for (const auto & d : domains) {
                fprintf(stdout, "  %-8s | 0x%03x  | %-18s | %12lld | %7.2f%%\n",
                        d.channel.c_str(), d.dev_id, d.name.c_str(), (long long) d.off_ticks, d.active_pct);
            }
            if (domains.empty()) {
                fprintf(stdout, "  (no active accelerator PMGR domains during window; pass --all for full list)\n");
            }
        }

        return child_rc;
    }
}
