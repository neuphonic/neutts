#include "neurun/coreml.h"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <sys/sysctl.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace neurun {

namespace {

MLComputeUnits units_of(CoreMLModel::Units u) {
    switch (u) {
        case CoreMLModel::Units::cpu: return MLComputeUnitsCPUOnly;
        case CoreMLModel::Units::ane: return MLComputeUnitsCPUAndNeuralEngine;
        case CoreMLModel::Units::gpu: return MLComputeUnitsCPUAndGPU;
        case CoreMLModel::Units::all: return MLComputeUnitsAll;
    }
    return MLComputeUnitsAll;
}

NSArray<NSNumber *> * numbers(const std::vector<int64_t> & v) {
    NSMutableArray<NSNumber *> * a = [NSMutableArray arrayWithCapacity:v.size()];
    for (const int64_t x : v) [a addObject:@(x)];
    return a;
}

std::vector<int64_t> contiguous(const std::vector<int64_t> & shape) {
    std::vector<int64_t> s(shape.size(), 1);
    for (int i = (int) shape.size() - 2; i >= 0; --i) s[i] = s[i + 1] * shape[i + 1];
    return s;
}

}

struct CoreMLModel::Impl {
    MLModel * model = nil;
    NSURL * url = nil;
    MLModelConfiguration * cfg = nil;
    MLPredictionOptions * opts = nil;

    struct Wrap {
        void * data = nullptr;
        std::vector<int64_t> shape, strides;
        bool f32 = false;
        MLMultiArray * array = nil;
    };
    std::map<std::string, std::array<Wrap, 2>> in, out;
    NSMutableDictionary<NSString *, MLMultiArray *> * owned = nil;
    NSMutableDictionary<NSString *, MLMultiArray *> * owned_in = nil;

    MLMultiArray * wrap(std::map<std::string, std::array<Wrap, 2>> & cache, const Tensor & t, NSError ** err) {
        const std::vector<int64_t> st = t.strides.empty() ? contiguous(t.shape) : t.strides;
        std::array<Wrap, 2> & ws = cache[t.name];
        for (const Wrap & w : ws)
            if (w.array && w.data == t.data && w.shape == t.shape && w.strides == st && w.f32 == t.f32) return w.array;
        ws[1] = std::move(ws[0]);
        Wrap & w = ws[0];
        w.array = [[MLMultiArray alloc] initWithDataPointer:t.data
                                                      shape:numbers(t.shape)
                                                   dataType:t.f32 ? MLMultiArrayDataTypeFloat32 : MLMultiArrayDataTypeFloat16
                                                    strides:numbers(st)
                                                deallocator:nil
                                                      error:err];
        w.data = t.data;
        w.shape = t.shape;
        w.strides = st;
        w.f32 = t.f32;
        return w.array;
    }
};

CoreMLModel::CoreMLModel() : p_(new Impl) {}
CoreMLModel::~CoreMLModel() = default;

bool CoreMLModel::available() {
    static const bool ok = [] {
        if (const char * env = ((const char *) 0); env && std::strcmp(env, "1") == 0) return true;
        int has = 0;
        size_t len = sizeof(has);
        const bool i8mm = sysctlbyname("hw.optional.arm.FEAT_I8MM", &has, &len, nullptr, 0) == 0 && has != 0;
        if (!i8mm) (void) 0;
        return i8mm;
    }();
    return ok;
}

bool CoreMLModel::loaded() const { return p_->model != nil; }

bool CoreMLModel::load(const std::string & path, Units units, std::string * why, const std::string & function) {
    @autoreleasepool {
        p_->model = nil;
        p_->in.clear();
        p_->out.clear();
        p_->owned = nil;
        p_->owned_in = nil;
        MLModelConfiguration * cfg = [MLModelConfiguration new];
        cfg.computeUnits = units_of(units);
        if (!function.empty()) {
            if (@available(macOS 15.0, iOS 18.0, *)) {
                cfg.functionName = [NSString stringWithUTF8String:function.c_str()];
            } else {
                if (why) *why = "a model's functions need iOS 18 / macOS 15";
                return false;
            }
        }
        NSError * err = nil;
        NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        MLModel * m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!m) {
            if (why) *why = err ? err.localizedDescription.UTF8String : "unknown error";
            return false;
        }
        p_->model = m;
        p_->url = url;
        p_->cfg = cfg;
        p_->opts = [MLPredictionOptions new];
        return true;
    }
}

int CoreMLModel::off_ane_ops(std::string * which) const {
    if (!p_->model) return -1;
    if (@available(macOS 14.4, iOS 17.4, *)) {
        @autoreleasepool {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block MLComputePlan * loaded = nil;
            [MLComputePlan loadContentsOfURL:p_->url configuration:p_->cfg completionHandler:^(MLComputePlan * pl, NSError *) {
                loaded = pl;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            MLComputePlan * plan = loaded;
            MLModelStructureProgram * prog = plan ? plan.modelStructure.program : nil;
            if (!prog) return -1;
            int off = 0;
            std::map<std::string, int> names;
            std::function<void(MLModelStructureProgramBlock *)> walk = [&](MLModelStructureProgramBlock * b) {
                for (MLModelStructureProgramOperation * op in b.operations) {
                    for (MLModelStructureProgramBlock * nb in op.blocks) walk(nb);
                    if ([op.operatorName isEqualToString:@"const"]) continue;
                    id<MLComputeDeviceProtocol> d = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
                    if (d && [(id) d isKindOfClass:[MLNeuralEngineComputeDevice class]]) continue;
                    ++off;
                    ++names[op.operatorName.UTF8String];
                }
            };
            for (NSString * fn in prog.functions) walk(prog.functions[fn].block);
            if (which) {
                which->clear();
                for (const auto & kv : names) *which += (which->empty() ? "" : " ") + kv.first + " x" + std::to_string(kv.second);
            }
            return off;
        }
    }
    return -1;
}

std::vector<int64_t> CoreMLModel::shape(const std::string & name, bool output) const {
    std::vector<int64_t> s;
    if (!p_->model) return s;
    MLModelDescription * d = p_->model.modelDescription;
    NSString * n = [NSString stringWithUTF8String:name.c_str()];
    MLFeatureDescription * f = output ? d.outputDescriptionsByName[n] : d.inputDescriptionsByName[n];
    if (!f || f.type != MLFeatureTypeMultiArray) return s;
    for (NSNumber * x in f.multiArrayConstraint.shape) s.push_back(x.longLongValue);
    return s;
}

bool CoreMLModel::predict(const std::vector<Tensor> & in, const std::vector<Tensor> & out, std::string * why) {
    return predict(in, out, why, nullptr);
}

bool CoreMLModel::predict(const std::vector<Tensor> & in, const std::vector<Tensor> & out, std::string * why,
                          const std::function<void(const std::vector<View> &)> & read) {
    @autoreleasepool {
        if (!p_->model) {
            if (why) *why = "no model loaded";
            return false;
        }
        NSError * err = nil;
        NSMutableDictionary<NSString *, MLFeatureValue *> * feats = [NSMutableDictionary dictionaryWithCapacity:in.size()];
        for (const Tensor & t : in) {
            NSString * tn = [NSString stringWithUTF8String:t.name.c_str()];
            if (MLMultiArray * o = p_->owned_in ? p_->owned_in[tn] : nil) {
                if (t.data) {
                    bool fits = !t.f32 && o.shape.count == t.shape.size();
                    for (size_t i = 0; fits && i < t.shape.size(); ++i) fits = o.shape[i].longLongValue == t.shape[i];
                    if (fits)
                        [o getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * st) {

                            const int64_t w = t.shape.back(), rows = (int64_t) (o.count / w), rs = st[st.count - 2].longLongValue;
                            for (int64_t r = 0; r < rows; ++r)
                                std::memcpy(static_cast<uint16_t *>(bytes) + r * rs, static_cast<const uint16_t *>(t.data) + r * w,
                                            (size_t) w * sizeof(uint16_t));
                        }];
                    if (!fits) {
                        if (why) *why = "input " + t.name + ": not the owned input's shape";
                        return false;
                    }
                }
                feats[tn] = [MLFeatureValue featureValueWithMultiArray:o];
                continue;
            }
            MLMultiArray * a = p_->wrap(p_->in, t, &err);
            if (!a) {
                if (why) *why = "input " + t.name + ": " + (err ? err.localizedDescription.UTF8String : "?");
                return false;
            }
            feats[[NSString stringWithUTF8String:t.name.c_str()]] = [MLFeatureValue featureValueWithMultiArray:a];
        }
        NSMutableDictionary<NSString *, id> * back = [NSMutableDictionary dictionaryWithCapacity:out.size()];
        if (p_->owned) [back addEntriesFromDictionary:p_->owned];
        for (const Tensor & t : out) {
            MLMultiArray * a = p_->wrap(p_->out, t, &err);
            if (!a) {
                if (why) *why = "output " + t.name + ": " + (err ? err.localizedDescription.UTF8String : "?");
                return false;
            }
            back[[NSString stringWithUTF8String:t.name.c_str()]] = a;
        }
        p_->opts.outputBackings = back;
        MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feats error:&err];
        id<MLFeatureProvider> r = fp ? [p_->model predictionFromFeatures:fp options:p_->opts error:&err] : nil;
        if (!r) {
            if (why) *why = err ? err.localizedDescription.UTF8String : "prediction failed";
            return false;
        }

        for (const Tensor & t : out) {
            MLMultiArray * o = [r featureValueForName:[NSString stringWithUTF8String:t.name.c_str()]].multiArrayValue;
            if (!o || o.dataPointer == t.data) continue;
            const std::vector<int64_t> dst = t.strides.empty() ? contiguous(t.shape) : t.strides;
            std::vector<int64_t> src;
            for (NSNumber * x in o.strides) src.push_back(x.longLongValue);
            const bool f32 = o.dataType == MLMultiArrayDataTypeFloat32;
            if (src.size() != t.shape.size() || f32 != t.f32 || (!f32 && o.dataType != MLMultiArrayDataTypeFloat16)) {
                if (why) *why = "output " + t.name + ": unexpected layout";
                return false;
            }
            const size_t es = f32 ? 4 : 2, rank = t.shape.size();
            int64_t count = 1;
            for (const int64_t d : t.shape) count *= d;
            std::vector<int64_t> idx(rank, 0);
            const char * sp = static_cast<const char *>(o.dataPointer);
            char * dp = static_cast<char *>(t.data);
            for (int64_t e = 0; e < count; ++e) {
                int64_t so = 0, d0 = 0;
                for (size_t a = 0; a < rank; ++a) {
                    so += idx[a] * src[a];
                    d0 += idx[a] * dst[a];
                }
                std::memcpy(dp + d0 * es, sp + so * es, es);
                for (size_t a = rank; a-- > 0;) {
                    if (++idx[a] < t.shape[a]) break;
                    idx[a] = 0;
                }
            }
        }
        if (read) {
            std::vector<MLMultiArray *> arrays;
            std::vector<View> views;
            for (NSString * name in r.featureNames) {
                bool backed = false;
                for (const Tensor & t : out) backed = backed || t.name == name.UTF8String;
                MLMultiArray * o = [r featureValueForName:name].multiArrayValue;
                if (backed || !o) continue;
                if (o.dataType != MLMultiArrayDataTypeFloat16 && o.dataType != MLMultiArrayDataTypeFloat32) {
                    if (why) *why = std::string("output ") + name.UTF8String + ": neither fp16 nor fp32";
                    return false;
                }
                View v;
                v.name = name.UTF8String;
                for (NSNumber * x in o.shape) v.shape.push_back(x.longLongValue);
                for (NSNumber * x in o.strides) v.strides.push_back(x.longLongValue);
                v.f32 = o.dataType == MLMultiArrayDataTypeFloat32;
                arrays.push_back(o);
                views.push_back(v);
            }

            std::function<void(size_t)> hold = [&](size_t i) {
                if (i == arrays.size()) {
                    read(views);
                    return;
                }
                [arrays[i] getBytesWithHandler:^(const void * bytes, NSInteger) {
                    views[i].data = bytes;
                    hold(i + 1);
                }];
            };
            hold(0);
        }
        return true;
    }
}

bool CoreMLModel::with_input(const std::string & name, const std::function<void(uint16_t *, int64_t)> & f) {
    @autoreleasepool {
        MLMultiArray * o = p_->owned_in ? p_->owned_in[[NSString stringWithUTF8String:name.c_str()]] : nil;
        if (!o) return false;
        [o getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * st) {
            f(static_cast<uint16_t *>(bytes), st[st.count - 2].longLongValue);
        }];
        return true;
    }
}

bool CoreMLModel::own_inputs(const std::vector<std::string> & names, std::string * why) {
    @autoreleasepool {
        p_->owned_in = nil;
        if (!p_->model) {
            if (why) *why = "no model loaded";
            return false;
        }
        NSMutableDictionary<NSString *, MLMultiArray *> * owned = [NSMutableDictionary dictionaryWithCapacity:names.size()];
        for (const std::string & name : names) {
            NSString * n = [NSString stringWithUTF8String:name.c_str()];
            MLFeatureDescription * f = p_->model.modelDescription.inputDescriptionsByName[n];
            MLMultiArrayConstraint * c = f ? f.multiArrayConstraint : nil;
            if (!c || c.shape.count != 4 || c.dataType != MLMultiArrayDataTypeFloat16) {
                if (why) *why = "input " + name + ": not a rank-4 fp16 array";
                return false;
            }
            const size_t w = c.shape[3].unsignedLongValue;
            const size_t h = c.shape[0].unsignedLongValue * c.shape[1].unsignedLongValue * c.shape[2].unsignedLongValue;
            CVPixelBufferRef pb = nullptr;
            NSDictionary * attr = @{(id) kCVPixelBufferIOSurfacePropertiesKey : @{}};
            if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_OneComponent16Half,
                                    (__bridge CFDictionaryRef) attr, &pb) != kCVReturnSuccess || !pb) {
                if (why) *why = "input " + name + ": no IOSurface buffer";
                return false;
            }
            MLMultiArray * a = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:c.shape];
            CVPixelBufferRelease(pb);
            if (!a) {
                if (why) *why = "input " + name + ": no array on the IOSurface buffer";
                return false;
            }
            [a getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> *) { std::memset(bytes, 0, (size_t) size); }];
            owned[n] = a;
        }
        p_->owned_in = owned;
        return true;
    }
}

bool CoreMLModel::own_outputs(const std::vector<std::string> & names, std::string * why) {
    @autoreleasepool {
        p_->owned = nil;
        if (!p_->model) {
            if (why) *why = "no model loaded";
            return false;
        }
        NSMutableDictionary<NSString *, MLMultiArray *> * owned = [NSMutableDictionary dictionaryWithCapacity:names.size()];
        for (const std::string & name : names) {
            NSString * n = [NSString stringWithUTF8String:name.c_str()];
            MLFeatureDescription * f = p_->model.modelDescription.outputDescriptionsByName[n];
            MLMultiArrayConstraint * c = f ? f.multiArrayConstraint : nil;
            if (!c || c.shape.count != 4 || c.dataType != MLMultiArrayDataTypeFloat16) {
                if (why) *why = "output " + name + ": not a rank-4 fp16 array";
                return false;
            }

            const size_t w = c.shape[3].unsignedLongValue;
            const size_t h = c.shape[0].unsignedLongValue * c.shape[1].unsignedLongValue * c.shape[2].unsignedLongValue;
            CVPixelBufferRef pb = nullptr;
            NSDictionary * attr = @{(id) kCVPixelBufferIOSurfacePropertiesKey : @{}};
            if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_OneComponent16Half,
                                    (__bridge CFDictionaryRef) attr, &pb) != kCVReturnSuccess || !pb) {
                if (why) *why = "output " + name + ": no IOSurface buffer";
                return false;
            }
            MLMultiArray * a = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:c.shape];
            CVPixelBufferRelease(pb);
            if (!a) {
                if (why) *why = "output " + name + ": no array on the IOSurface buffer";
                return false;
            }
            owned[n] = a;
        }
        p_->owned = owned;
        return true;
    }
}

CoreMLModel::Units coreml_units_from_env(const char * name, CoreMLModel::Units def) {
    const char * v = nullptr;
    (void) name;
    if (!v) return def;
    if (!std::strcmp(v, "cpu")) return CoreMLModel::Units::cpu;
    if (!std::strcmp(v, "ane")) return CoreMLModel::Units::ane;
    if (!std::strcmp(v, "gpu")) return CoreMLModel::Units::gpu;
    if (!std::strcmp(v, "all")) return CoreMLModel::Units::all;
    return def;
}

}
