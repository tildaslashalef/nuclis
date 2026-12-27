// Model-independent Metal boundary. The bridge owns device, queue, compiled
// pipelines, and buffers; it knows nothing about layers, encodings, or shapes.
// Zig records dispatches between nu_metal_begin and nu_metal_commit; commit
// waits for completion, so CPU access to shared memory after it is race-free
// and destruction cannot overlap submitted work. nu_metal_discard drops an
// open command buffer unsubmitted: none of its dispatches run.
//
// Profiling (opt-in, nu_metal_profile_enable): Apple GPUs sample timestamps only
// at encoder stage boundaries, never per dispatch, so in profile mode every
// dispatch is recorded in its own compute encoder whose start/end timestamps
// land in a counter sample buffer. Commit resolves them into seconds per
// dispatch, in recording order; Zig knows which kernel each index was.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Observed device limit for one counter sample buffer: 32768 bytes of 8-byte
// timestamps. Two samples per dispatch, so 2048 dispatches per buffer.
static const uint32_t samples_per_buffer = 4096;

typedef struct {
    id<MTLSharedEvent> event;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    uint32_t refs;
    int destroyed;
} NuEvent;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> * pipelines;
    uint32_t * max_threads;
    uint32_t pipeline_count;
    uint32_t pipeline_cap;
    id<MTLBuffer> * buffers;
    size_t * buffer_lengths;
    uint32_t buffer_count;
    uint32_t buffer_cap;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder; // nil while profiling or after an event op
    int concurrent; // dispatch type of the current command buffer
    int has_events; // current command buffer recorded at least one event op
    uint32_t last_pipeline; // cached pipeline id in `encoder`; UINT32_MAX when unset
    double gpu_seconds; // accumulated GPU busy time of completed command buffers
    uint32_t dispatches; // recorded in the current command buffer
    // Shared events for GPU<->CPU synchronization (lazy listener allocation).
    int events_mutex_init;
    pthread_mutex_t events_mutex;
    dispatch_queue_t event_queue;
    MTLSharedEventListener * event_listener;
    NuEvent ** events;
    uint32_t event_count;
    uint32_t event_cap;
    // Profiling state; `samples` is nil when profiling is off.
    NSMutableArray<id<MTLCounterSampleBuffer>> * samples;
    uint32_t sample_capacity; // dispatches that can be timed per command buffer
    uint32_t sampled; // timed dispatches in the current command buffer
    uint32_t resolved; // entries valid in `durations` after the last commit
    double * durations; // seconds per timed dispatch, `sample_capacity` entries
    int capturing; // a GPU capture is open; the next commit closes it
} NuMetal;

// Timestamp counters are undocumented in unit; measured on Apple M4 Pro (macOS
// 26) they are nanoseconds on the same timeline as MTLCommandBuffer.GPUStartTime
// (the first encoder's start stamp / 1e9 equals GPUStartTime to the microsecond).
static const double seconds_per_timestamp = 1e-9;

typedef struct { uint32_t buffer; size_t offset; } NuBinding;

static void message(char * error, size_t capacity, NSString * text) {
    if (capacity) snprintf(error, capacity, "%s", text.UTF8String ?: "Metal failure");
}

static int ensurePipelines(NuMetal * m) {
    if (m->pipeline_count < m->pipeline_cap) return 0;
    uint32_t cap = m->pipeline_cap ? m->pipeline_cap * 2u : 64u;
    if (cap <= m->pipeline_cap) return 1;
    id<MTLComputePipelineState> * p = realloc(m->pipelines, (size_t)cap * sizeof(*p));
    if (!p) return 1;
    m->pipelines = p;
    uint32_t * mt = realloc(m->max_threads, (size_t)cap * sizeof(*mt));
    if (!mt) return 1;
    m->max_threads = mt;
    m->pipeline_cap = cap;
    return 0;
}

static int ensureBuffers(NuMetal * m) {
    if (m->buffer_count < m->buffer_cap) return 0;
    uint32_t cap = m->buffer_cap ? m->buffer_cap * 2u : 256u;
    if (cap <= m->buffer_cap) return 1;
    id<MTLBuffer> * b = realloc(m->buffers, (size_t)cap * sizeof(*b));
    if (!b) return 1;
    m->buffers = b;
    size_t * lens = realloc(m->buffer_lengths, (size_t)cap * sizeof(*lens));
    if (!lens) return 1;
    m->buffer_lengths = lens;
    m->buffer_cap = cap;
    return 0;
}

static int ensureEvents(NuMetal * m) {
    if (m->event_count < m->event_cap) return 0;
    uint32_t cap = m->event_cap ? m->event_cap * 2u : 16u;
    if (cap <= m->event_cap) return 1;
    NuEvent ** ev = realloc(m->events, (size_t)cap * sizeof(*ev));
    if (!ev) return 1;
    m->events = ev;
    m->event_cap = cap;
    return 0;
}

static void nu_event_release(NuEvent * e) {
    pthread_mutex_lock(&e->mutex);
    uint32_t rem = --e->refs;
    pthread_mutex_unlock(&e->mutex);
    if (rem == 0) {
        [e->event release];
        pthread_cond_destroy(&e->cond);
        pthread_mutex_destroy(&e->mutex);
        free(e);
    }
}

static NuEvent * nu_event_acquire(NuMetal * m, uint32_t event_id) {
    pthread_mutex_lock(&m->events_mutex);
    NuEvent * e = (event_id < m->event_count) ? m->events[event_id] : NULL;
    if (e) {
        pthread_mutex_lock(&e->mutex);
        if (e->destroyed) e = NULL;
        else e->refs += 1;
        pthread_mutex_unlock(&e->mutex);
    }
    pthread_mutex_unlock(&m->events_mutex);
    return e;
}

int nu_metal_event_destroy(void * opaque, uint32_t event_id);

// Ends and releases an open command buffer without committing it. An open
// buffer is never committed (commit clears `command` first), and waiting on
// an uncommitted buffer never returns, so dropping it is the only release.
static void discardCommand(NuMetal * m) {
    if (m->encoder) { [m->encoder endEncoding]; [m->encoder release]; m->encoder = nil; }
    if (m->command) { [m->command release]; m->command = nil; }
    m->last_pipeline = UINT32_MAX;
    m->dispatches = 0;
    m->has_events = 0;
    m->sampled = 0;
}

void nu_metal_destroy(void * opaque) {
    if (!opaque) return;
    NuMetal * m = opaque;
    discardCommand(m);
    if (m->capturing) [[MTLCaptureManager sharedCaptureManager] stopCapture];
    if (m->events_mutex_init) {
        for (uint32_t i = 0; i < m->event_count; ++i) {
            if (m->events[i]) nu_metal_event_destroy(m, i);
        }
        if (m->event_queue) {
            dispatch_sync(m->event_queue, ^{});
            [m->event_listener release];
            dispatch_release(m->event_queue);
        }
        free(m->events);
        pthread_mutex_destroy(&m->events_mutex);
    }
    [m->samples release]; free(m->durations);
    for (uint32_t i = 0; i < m->buffer_count; ++i) if (m->buffers[i]) [m->buffers[i] release];
    free(m->buffers); free(m->buffer_lengths);
    for (uint32_t i = 0; i < m->pipeline_count; ++i) if (m->pipelines[i]) [m->pipelines[i] release];
    free(m->pipelines); free(m->max_threads);
    [m->library release];
    [m->queue release]; [m->device release];
    free(m);
}

void * nu_metal_create(const char * source, size_t length, char * error, size_t capacity) {
    @autoreleasepool {
        NuMetal * m = calloc(1, sizeof(*m));
        if (!m) { message(error, capacity, @"Host allocation failed"); return NULL; }
        if (pthread_mutex_init(&m->events_mutex, NULL) != 0) { message(error, capacity, @"Host allocation failed"); free(m); return NULL; }
        m->events_mutex_init = 1;
        m->last_pipeline = UINT32_MAX;
        m->device = MTLCreateSystemDefaultDevice();
        if (!m->device) { message(error, capacity, @"Metal device unavailable"); nu_metal_destroy(m); return NULL; }
        m->queue = [m->device newCommandQueue];
        NSString * text = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
        MTLCompileOptions * options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe; // no reassociation or contraction: comparable with the CPU reference
        NSError * failure = nil;
        m->library = [m->device newLibraryWithSource:text options:options error:&failure];
        [text release]; [options release];
        if (!m->queue || !m->library) {
            message(error, capacity, failure.localizedDescription ?: @"Metal preparation failed");
            nu_metal_destroy(m); return NULL;
        }
        return m;
    }
}

// Compiles one kernel function into a pipeline; the returned id is stable.
int nu_metal_pipeline(void * opaque, const char * name, uint32_t * out_id, char * error, size_t capacity) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (m->pipeline_count >= UINT32_MAX || ensurePipelines(m) != 0) {
            message(error, capacity, @"pipeline table allocation failed"); return 1;
        }
        id<MTLFunction> function = [m->library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!function) { message(error, capacity, [NSString stringWithFormat:@"missing kernel %s", name]); return 1; }
        NSError * failure = nil;
        id<MTLComputePipelineState> pipeline = [m->device newComputePipelineStateWithFunction:function error:&failure];
        [function release];
        if (!pipeline) { message(error, capacity, failure.localizedDescription ?: @"pipeline creation failed"); return 1; }
        uint32_t id = m->pipeline_count++;
        m->pipelines[id] = pipeline; // retained by newComputePipelineStateWithFunction
        m->max_threads[id] = (uint32_t)pipeline.maxTotalThreadsPerThreadgroup;
        *out_id = id;
        return 0;
    }
}

// What the compiler made of a pipeline: out[0] its thread limit per
// threadgroup (below the device's 1024 when registers limit occupancy),
// out[1] its SIMD width, out[2] its static threadgroup memory in bytes.
int nu_metal_pipeline_stats(void * opaque, uint32_t index, uint32_t * out) {
    NuMetal * m = opaque;
    if (index >= m->pipeline_count) return 1;
    id<MTLComputePipelineState> state = m->pipelines[index];
    out[0] = m->max_threads[index];
    out[1] = (uint32_t)state.threadExecutionWidth;
    out[2] = (uint32_t)state.staticThreadgroupMemoryLength;
    return 0;
}

// Zero-filled shared buffer owned by the bridge for the handle's lifetime.
int nu_metal_buffer_create(void * opaque, size_t length, uint32_t * out_id) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (length == 0 || length > m->device.maxBufferLength || m->buffer_count >= UINT32_MAX) return 1;
        if (ensureBuffers(m) != 0) return 1;
        id<MTLBuffer> buffer = [m->device newBufferWithLength:length options:MTLResourceStorageModeShared];
        if (!buffer) return 1;
        memset(buffer.contents, 0, length);
        uint32_t id = m->buffer_count++;
        m->buffers[id] = buffer; // retained by newBufferWithLength
        m->buffer_lengths[id] = buffer.length;
        *out_id = id;
        return 0;
    }
}

// Borrowed memory must outlive this handle. The no-copy buffer covers whole
// pages; the returned offset restores the exact start. Nothing unmaps it.
int nu_metal_buffer_wrap(void * opaque, const void * bytes, size_t length, uint32_t * out_id, size_t * offset) {
    @autoreleasepool {
        NuMetal * m = opaque;
        size_t page = (size_t)getpagesize();
        uintptr_t base = (uintptr_t)bytes & ~(page - 1);
        *offset = (uintptr_t)bytes - base;
        if (length > SIZE_MAX - *offset - (page - 1)) return 1;
        size_t size = (length + *offset + page - 1) & ~(page - 1);
        if (size > m->device.maxBufferLength || m->buffer_count >= UINT32_MAX) return 1;
        if (ensureBuffers(m) != 0) return 1;
        id<MTLBuffer> buffer = [m->device newBufferWithBytesNoCopy:(void *)base length:size options:MTLResourceStorageModeShared deallocator:nil];
        if (!buffer) return 1;
        uint32_t id = m->buffer_count++;
        m->buffers[id] = buffer; // retained by newBufferWithBytesNoCopy
        m->buffer_lengths[id] = buffer.length;
        *out_id = id;
        return 0;
    }
}

void * nu_metal_buffer_contents(void * opaque, uint32_t index) {
    NuMetal * m = opaque;
    if (index >= m->buffer_count || !m->buffers[index]) return NULL;
    return m->buffers[index].contents;
}

// Frees a created buffer's memory, or drops a wrapped buffer's no-copy view
// (the borrowed memory stays the caller's), before the handle is destroyed; its id is
// never reused and binding it afterwards fails the dispatch. Only valid
// after the last commit that used it (commit waits, so any time between).
int nu_metal_buffer_release(void * opaque, uint32_t index) {
    NuMetal * m = opaque;
    if (m->command || index >= m->buffer_count || !m->buffers[index]) return 1;
    [m->buffers[index] release];
    m->buffers[index] = nil;
    m->buffer_lengths[index] = 0;
    return 0;
}

// Opens a command buffer with one serial compute pass: dispatches execute in
// order and each one's writes are visible to the next. Separate encoders in
// one command buffer (profile mode) keep the same ordering guarantee. With
// `concurrent` the pass orders nothing: the caller's dispatches must not
// read or write what another of them writes.
int nu_metal_begin(void * opaque, int concurrent) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (m->command || m->encoder) return 1;
        m->command = [[m->queue commandBuffer] retain];
        if (!m->command) return 1;
        m->concurrent = concurrent;
        m->has_events = 0;
        if (!m->samples) {
            m->encoder = [[m->command computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
            if (!m->encoder) { [m->command release]; m->command = nil; return 1; }
        }
        m->last_pipeline = UINT32_MAX;
        m->dispatches = 0;
        m->sampled = 0;
        return 0;
    }
}

// Drops the open command buffer unsubmitted (an error path); a pending
// capture stays armed for the next commit. Returns 1 when none is open.
int nu_metal_discard(void * opaque) {
    NuMetal * m = opaque;
    if (!m->command) return 1;
    discardCommand(m);
    return 0;
}

// Profile mode: an encoder for exactly one dispatch, timestamped at its start
// and end. Beyond the sample capacity the dispatch still runs, untimed.
static id<MTLComputeCommandEncoder> profiledEncoder(NuMetal * m) {
    if (m->sampled >= m->sample_capacity) return [m->command computeCommandEncoder];
    uint32_t sample = m->sampled * 2;
    MTLComputePassDescriptor * pass = [MTLComputePassDescriptor computePassDescriptor];
    MTLComputePassSampleBufferAttachmentDescriptor * attachment = pass.sampleBufferAttachments[0];
    attachment.sampleBuffer = m->samples[sample / samples_per_buffer];
    attachment.startOfEncoderSampleIndex = sample % samples_per_buffer;
    attachment.endOfEncoderSampleIndex = sample % samples_per_buffer + 1;
    id<MTLComputeCommandEncoder> encoder = [m->command computeCommandEncoderWithDescriptor:pass];
    if (encoder) m->sampled += 1;
    return encoder;
}

// Records one kernel: buffers at indices 0..count-1, constants at index 7.
// Non-profiling fast path avoids @autoreleasepool, NSMutableArray indexing,
// redundant setComputePipelineState, and per-binding Obj-C message sends.
int nu_metal_dispatch(void * opaque, uint32_t pipeline, const NuBinding * bindings, uint32_t count,
                      const void * constants, size_t constants_length,
                      uint32_t groups_x, uint32_t groups_y, uint32_t threads_x, uint32_t threads_y) {
    NuMetal * m = opaque;
    if (!m->command) return 1;
    if (pipeline >= m->pipeline_count || count > 7 || constants_length > 4096) return 1;
    if (groups_x == 0 || groups_y == 0 || threads_x == 0 || threads_y == 0) return 1;
    if (threads_x * threads_y > m->max_threads[pipeline]) return 1;
    id<MTLBuffer> bufs[7];
    NSUInteger offs[7];
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t bid = bindings[i].buffer;
        if (bid >= m->buffer_count || !m->buffers[bid] || bindings[i].offset >= m->buffer_lengths[bid]) return 1;
        bufs[i] = m->buffers[bid];
        offs[i] = bindings[i].offset;
    }
    id<MTLComputePipelineState> state = m->pipelines[pipeline];
    if (!m->samples) {
        if (!m->encoder) {
            @autoreleasepool {
                m->encoder = [[m->command computeCommandEncoderWithDispatchType:m->concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
            }
            if (!m->encoder) return 1;
            m->last_pipeline = UINT32_MAX;
        }
        id<MTLComputeCommandEncoder> encoder = m->encoder;
        if (pipeline != m->last_pipeline) {
            [encoder setComputePipelineState:state];
            m->last_pipeline = pipeline;
        }
        if (count) [encoder setBuffers:bufs offsets:offs withRange:NSMakeRange(0, count)];
        if (constants_length) [encoder setBytes:constants length:constants_length atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1) threadsPerThreadgroup:MTLSizeMake(threads_x, threads_y, 1)];
        m->dispatches += 1;
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = profiledEncoder(m);
        if (!encoder) return 1;
        [encoder setComputePipelineState:state];
        if (count) [encoder setBuffers:bufs offsets:offs withRange:NSMakeRange(0, count)];
        if (constants_length) [encoder setBytes:constants length:constants_length atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1) threadsPerThreadgroup:MTLSizeMake(threads_x, threads_y, 1)];
        [encoder endEncoding];
        m->dispatches += 1;
        return 0;
    }
}

// Reads the resolved timestamps of the completed command buffer into
// `durations`. A dispatch whose timestamps the GPU did not report gets -1.
static void resolveProfile(NuMetal * m) {
    m->resolved = 0;
    for (uint32_t i = 0; i < m->sampled; i += samples_per_buffer / 2) {
        uint32_t in_buffer = MIN(m->sampled - i, samples_per_buffer / 2);
        NSData * data = [m->samples[i * 2 / samples_per_buffer] resolveCounterRange:NSMakeRange(0, in_buffer * 2)];
        const MTLCounterResultTimestamp * stamps = data.bytes;
        for (uint32_t j = 0; j < in_buffer; ++j) {
            double seconds = -1;
            if (stamps && data.length >= (j * 2 + 2) * sizeof(*stamps)) {
                MTLTimestamp start = stamps[j * 2].timestamp, end = stamps[j * 2 + 1].timestamp;
                if (start != MTLCounterErrorValue && end != MTLCounterErrorValue && end >= start)
                    seconds = (double)(end - start) * seconds_per_timestamp;
            }
            m->durations[i + j] = seconds;
        }
    }
    m->resolved = m->sampled;
}

// Ends the pass, submits, waits, and accounts GPU time. Returns 0 on completion.
// With a `tick`, the wait is a semaphore the completion handler signals, timed
// out every `tick_interval_ns` to call back: completion still returns at once,
// so only a wait longer than the interval ever pays for the callback.
static const int64_t tick_interval_ns = 100 * 1000 * 1000;

int nu_metal_commit(void * opaque, void (*tick)(void *), void * tick_context) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (!m->command) return 1;
        if (m->encoder) { [m->encoder endEncoding]; [m->encoder release]; m->encoder = nil; }
        id<MTLCommandBuffer> command = m->command;
        m->command = nil;
        m->resolved = 0;
        int has_work = (m->dispatches != 0 || m->has_events != 0);
        m->dispatches = 0;
        m->has_events = 0;
        int status = 0;
        if (has_work) {
            if (tick) {
                dispatch_semaphore_t done = dispatch_semaphore_create(0);
                [command addCompletedHandler:^(id<MTLCommandBuffer> finished) { (void)finished; dispatch_semaphore_signal(done); }];
                [command commit];
                while (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, tick_interval_ns)) != 0) tick(tick_context);
                dispatch_release(done);
            } else {
                [command commit];
                [command waitUntilCompleted];
            }
            if (m->capturing) { [[MTLCaptureManager sharedCaptureManager] stopCapture]; m->capturing = 0; }
            if (command.status != MTLCommandBufferStatusCompleted) status = 1;
            else {
                m->gpu_seconds += command.GPUEndTime - command.GPUStartTime;
                if (m->samples) resolveProfile(m);
            }
        }
        [command release];
        return status;
    }
}

// Creates a shared GPU<->CPU synchronization event (initial value 0).
int nu_metal_event_create(void * opaque, uint32_t * out_id) {
    @autoreleasepool {
        NuMetal * m = opaque;
        pthread_mutex_lock(&m->events_mutex);
        if (!m->event_queue) {
            m->event_queue = dispatch_queue_create("nu.metal.event", DISPATCH_QUEUE_SERIAL);
            if (!m->event_queue) { pthread_mutex_unlock(&m->events_mutex); return 1; }
            m->event_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:m->event_queue];
            if (!m->event_listener) {
                dispatch_release(m->event_queue); m->event_queue = NULL;
                pthread_mutex_unlock(&m->events_mutex); return 1;
            }
        }
        if (m->event_count >= UINT32_MAX || ensureEvents(m) != 0) {
            pthread_mutex_unlock(&m->events_mutex); return 1;
        }
        id<MTLSharedEvent> ev = [m->device newSharedEvent];
        if (!ev) { pthread_mutex_unlock(&m->events_mutex); return 1; }
        NuEvent * e = calloc(1, sizeof(*e));
        if (!e) { [ev release]; pthread_mutex_unlock(&m->events_mutex); return 1; }
        if (pthread_mutex_init(&e->mutex, NULL) != 0) { [ev release]; free(e); pthread_mutex_unlock(&m->events_mutex); return 1; }
        if (pthread_cond_init(&e->cond, NULL) != 0) { pthread_mutex_destroy(&e->mutex); [ev release]; free(e); pthread_mutex_unlock(&m->events_mutex); return 1; }
        e->event = ev;
        e->refs = 1;
        uint32_t id = m->event_count++;
        m->events[id] = e;
        pthread_mutex_unlock(&m->events_mutex);
        *out_id = id;
        return 0;
    }
}

// Releases a shared event, waking any CPU waiter or listener block cleanly.
int nu_metal_event_destroy(void * opaque, uint32_t event_id) {
    NuMetal * m = opaque;
    pthread_mutex_lock(&m->events_mutex);
    if (event_id >= m->event_count || !m->events[event_id]) {
        pthread_mutex_unlock(&m->events_mutex);
        return 1;
    }
    NuEvent * e = m->events[event_id];
    m->events[event_id] = NULL;
    pthread_mutex_unlock(&m->events_mutex);
    pthread_mutex_lock(&e->mutex);
    __atomic_store_n(&e->destroyed, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&e->cond);
    pthread_mutex_unlock(&e->mutex);
    // Satisfy any pending Metal listener notifications before dropping our ref.
    e->event.signaledValue = UINT64_MAX;
    nu_event_release(e);
    return 0;
}

// Ends the active compute encoder (if any) and encodes a GPU signal on the
// open command buffer. The next dispatch re-opens the encoder lazily.
int nu_metal_encode_signal_event(void * opaque, uint32_t event_id, uint64_t value) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (!m->command) return 1;
        NuEvent * e = nu_event_acquire(m, event_id);
        if (!e) return 1;
        if (m->encoder) { [m->encoder endEncoding]; [m->encoder release]; m->encoder = nil; m->last_pipeline = UINT32_MAX; }
        [m->command encodeSignalEvent:e->event value:value];
        m->has_events = 1;
        nu_event_release(e);
        return 0;
    }
}

// Ends the active compute encoder (if any) and encodes a GPU wait on the
// open command buffer. The next dispatch re-opens the encoder lazily.
int nu_metal_encode_wait_event(void * opaque, uint32_t event_id, uint64_t value) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (!m->command) return 1;
        NuEvent * e = nu_event_acquire(m, event_id);
        if (!e) return 1;
        if (m->encoder) { [m->encoder endEncoding]; [m->encoder release]; m->encoder = nil; m->last_pipeline = UINT32_MAX; }
        [m->command encodeWaitForEvent:e->event value:value];
        m->has_events = 1;
        nu_event_release(e);
        return 0;
    }
}

// Signals a shared event from the CPU, unblocking any GPU wait or CPU waiter.
int nu_metal_event_signal_cpu(void * opaque, uint32_t event_id, uint64_t value) {
    NuMetal * m = opaque;
    NuEvent * e = nu_event_acquire(m, event_id);
    if (!e) return 1;
    e->event.signaledValue = value;
    pthread_mutex_lock(&e->mutex);
    pthread_cond_broadcast(&e->cond);
    pthread_mutex_unlock(&e->mutex);
    nu_event_release(e);
    return 0;
}

// Waits on the CPU until the event reaches `value`. Returns 0 on signal,
// 2 on timeout (`timeout_ms > 0`), or 1 on invalid/destroyed event.
// Uses a brief user-space poll (`sched_yield`) before registering a Metal
// listener callback so sub-millisecond GPU->CPU handoffs avoid IOKit/GCD
// wakeup jitter while longer waits sleep with zero CPU burn.
int nu_metal_event_wait_cpu(void * opaque, uint32_t event_id, uint64_t value, uint64_t timeout_ms) {
    @autoreleasepool {
        NuMetal * m = opaque;
        NuEvent * e = nu_event_acquire(m, event_id);
        if (!e) return 1;
        uint64_t cur = e->event.signaledValue;
        if (__atomic_load_n(&e->destroyed, __ATOMIC_ACQUIRE)) {
            nu_event_release(e);
            return 1;
        }
        if (cur >= value) {
            nu_event_release(e);
            return 0;
        }
        // Brief user-space poll (up to 4 ms, bounded by timeout_ms) before
        // falling back to asynchronous MTLSharedEventListener notification.
        struct timespec now = {0, 0};
        clock_gettime(CLOCK_MONOTONIC, &now);
        uint64_t start_ns = (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
        uint64_t spin_limit_ns = 4000000ULL;
        if (timeout_ms > 0 && timeout_ms < 4u) spin_limit_ns = timeout_ms * 1000000ULL;
        for (uint32_t iter = 0; ; ++iter) {
            cur = e->event.signaledValue;
            if (__atomic_load_n(&e->destroyed, __ATOMIC_ACQUIRE)) {
                nu_event_release(e);
                return 1;
            }
            if (cur >= value) {
                nu_event_release(e);
                return 0;
            }
            if ((iter & 31u) == 31u) {
                clock_gettime(CLOCK_MONOTONIC, &now);
                uint64_t elapsed_ns = ((uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec) - start_ns;
                if (elapsed_ns >= spin_limit_ns) break;
            }
            sched_yield();
        }
        if (timeout_ms > 0 && timeout_ms < 4u) {
            cur = e->event.signaledValue;
            int destroyed = __atomic_load_n(&e->destroyed, __ATOMIC_ACQUIRE);
            nu_event_release(e);
            if (destroyed) return 1;
            return (cur >= value) ? 0 : 2;
        }
        pthread_mutex_lock(&e->mutex);
        if (e->destroyed) {
            pthread_mutex_unlock(&e->mutex);
            nu_event_release(e);
            return 1;
        }
        e->refs += 1;
        pthread_mutex_unlock(&e->mutex);
        [e->event notifyListener:m->event_listener atValue:value block:^(id<MTLSharedEvent> ev, uint64_t val) {
            (void)ev; (void)val;
            pthread_mutex_lock(&e->mutex);
            pthread_cond_broadcast(&e->cond);
            pthread_mutex_unlock(&e->mutex);
            nu_event_release(e);
        }];
        struct timespec deadline = {0, 0};
        if (timeout_ms > 0) {
            clock_gettime(CLOCK_REALTIME, &deadline);
            // Cap relative wait below ~100 years to prevent time_t overflow -> EINVAL.
            uint64_t capped_ms = timeout_ms > 3153600000000ULL ? 3153600000000ULL : timeout_ms;
            uint64_t add_ns = (capped_ms % 1000u) * 1000000u + (uint64_t)deadline.tv_nsec;
            deadline.tv_sec += (time_t)(capped_ms / 1000u + add_ns / 1000000000u);
            deadline.tv_nsec = (long)(add_ns % 1000000000u);
        }
        int status = 0;
        pthread_mutex_lock(&e->mutex);
        while (e->event.signaledValue < value && !e->destroyed) {
            if (timeout_ms > 0) {
                int rc = pthread_cond_timedwait(&e->cond, &e->mutex, &deadline);
                if (rc == ETIMEDOUT) {
                    status = (e->event.signaledValue >= value && !e->destroyed) ? 0 : 2;
                    break;
                } else if (rc != 0) {
                    status = 1;
                    break;
                }
            } else {
                pthread_cond_wait(&e->cond, &e->mutex);
            }
        }
        if (status == 0 && (e->destroyed || e->event.signaledValue < value)) status = 1;
        pthread_mutex_unlock(&e->mutex);
        nu_event_release(e);
        return status;
    }
}

double nu_metal_gpu_seconds(void * opaque) { return ((NuMetal *)opaque)->gpu_seconds; }

// Enables per-dispatch timing for all later command buffers; up to
// `max_dispatches` per command buffer are timed. Once, while idle.
int nu_metal_profile_enable(void * opaque, uint32_t max_dispatches, char * error, size_t capacity) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (m->command || m->samples || max_dispatches == 0 || max_dispatches > (1u << 20)) {
            message(error, capacity, @"profiling is enabled once, outside a command buffer, for at most 2^20 dispatches");
            return 1;
        }
        if (![m->device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            message(error, capacity, @"device does not sample counters at encoder boundaries");
            return 1;
        }
        id<MTLCounterSet> timestamps = nil;
        for (id<MTLCounterSet> set in m->device.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps = set;
        if (!timestamps) { message(error, capacity, @"device has no timestamp counter set"); return 1; }
        MTLCounterSampleBufferDescriptor * descriptor = [MTLCounterSampleBufferDescriptor new];
        descriptor.counterSet = timestamps;
        descriptor.storageMode = MTLStorageModeShared;
        descriptor.sampleCount = samples_per_buffer;
        NSMutableArray<id<MTLCounterSampleBuffer>> * samples = [NSMutableArray new];
        double * durations = calloc(max_dispatches, sizeof(double));
        uint32_t buffers = (max_dispatches * 2 + samples_per_buffer - 1) / samples_per_buffer;
        NSError * failure = nil;
        for (uint32_t i = 0; durations && i < buffers; ++i) {
            id<MTLCounterSampleBuffer> buffer = [m->device newCounterSampleBufferWithDescriptor:descriptor error:&failure];
            if (!buffer) break;
            [samples addObject:buffer]; [buffer release];
        }
        [descriptor release];
        if (!durations || samples.count != buffers) {
            message(error, capacity, failure.localizedDescription ?: @"counter sample buffer allocation failed");
            [samples release]; free(durations);
            return 1;
        }
        m->samples = samples;
        m->durations = durations;
        m->sample_capacity = max_dispatches;
        return 0;
    }
}

// Copies the timed dispatches of the last completed command buffer, in
// recording order, and returns how many were written.
uint32_t nu_metal_profile_read(void * opaque, double * out, uint32_t capacity) {
    NuMetal * m = opaque;
    uint32_t count = MIN(m->resolved, capacity);
    if (count) memcpy(out, m->durations, count * sizeof(double));
    return count;
}

// Opens a GPU capture of this queue into a `.gputrace` document at `path`
// (which must not exist); the next commit that submits work closes it, so the
// document holds exactly that command buffer. The process needs
// MTL_CAPTURE_ENABLED=1 in its environment. Idle only.
int nu_metal_capture_next(void * opaque, const char * path, char * error, size_t capacity) {
    @autoreleasepool {
        NuMetal * m = opaque;
        if (m->command || m->capturing) { message(error, capacity, @"a capture opens once, outside a command buffer"); return 1; }
        MTLCaptureManager * manager = [MTLCaptureManager sharedCaptureManager];
        if (![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
            message(error, capacity, @"GPU trace documents are unavailable: set MTL_CAPTURE_ENABLED=1");
            return 1;
        }
        MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
        descriptor.captureObject = m->queue;
        descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
        descriptor.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError * failure = nil;
        BOOL started = [manager startCaptureWithDescriptor:descriptor error:&failure];
        [descriptor release];
        if (!started) { message(error, capacity, failure.localizedDescription ?: @"capture failed to start"); return 1; }
        m->capturing = 1;
        return 0;
    }
}
