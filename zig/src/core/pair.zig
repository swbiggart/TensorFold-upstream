//! Two Macs' tensor-parallel exchanges in a command buffer over MCDMA, and rank 0's commands to rank 1.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const fabric = @import("fabric");
const sources = @import("kernel_sources");
const settings = @import("tp_settings.zig");
const Fence = @import("fence.zig").Fence;

pub const Settings = settings.Settings;
pub const Ref = @import("exlr8_projection.zig").Ref;

const PAGE = 16384;
const GAVE_UP = 16;
const seam_failed: u64 = std.math.maxInt(u64);
const ticks_per_ms: u64 = 24_000;
const seam_timeout_ms: u64 = 60_000;
fn pages(n: usize) usize {
    return (n + PAGE - 1) / PAGE * PAGE;
}
/// A command's words at most: a 262,144-token prompt and its head.
pub const command_words = 262144 + 64;
const CMD_BYTES = pages(8 + 4 * command_words);
const JOBS = 4096;

/// The window on both Macs: parts in and out by parity (a page before each out), commands in and out, flags, GPU words.
const Layout = struct {
    slot: usize,

    fn recv(l: Layout, x: u64) usize {
        return @as(usize, @intCast(x % 2)) * l.slot;
    }
    fn send(l: Layout, x: u64) usize {
        return 2 * l.slot + @as(usize, @intCast(x % 2)) * (PAGE + l.slot) + PAGE;
    }
    fn cmdIn(l: Layout) usize {
        return 4 * l.slot + 2 * PAGE;
    }
    fn cmdOut(l: Layout) usize {
        return l.cmdIn() + CMD_BYTES + PAGE;
    }
    fn flags(l: Layout) usize {
        return l.cmdOut() + CMD_BYTES;
    }
    fn sync(l: Layout) usize {
        return l.flags() + PAGE;
    }
    fn window(l: Layout) usize {
        return l.sync() + PAGE;
    }
};
const FLAG = 0; // u64 in the flag page: the last exchange whose peer part has landed
const HELLO = 64;
const CMD_FLAG = 128; // u64, at rank 1: the last command rank 0 has written
const CMD_ACK = 192; // u64, at rank 0: the last command rank 1 has copied out
const READY = 256; // u64: the peer has loaded its model

threadlocal var raised = false;

/// This thread at the user-interactive QoS once: busy CPUs must not delay the pair's sends and commands.
pub fn raise() void {
    if (raised) return;
    _ = platform.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    raised = true;
}

/// Whether 32-bit counter a has reached b across the wrap.
fn reached(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) >= 0;
}

const PairRows = extern struct { width: u32, stride: u32, rank: u32, x: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };

pub const Pair = struct {
    benchmark_group: ?[]const u8 = null,
    benchmark_allocator: ?std.mem.Allocator = null,
    rank: u32,
    peer: u32,
    l: Layout,
    ep: *fabric.mcdma.Endpoint,
    rd: fabric.rdma.Rdma,
    win: []u8,
    wbuf: mtl.Buffer,
    add_rms: mtl.Pipeline,
    argmax_pipe: mtl.Pipeline,
    pick_pipe: mtl.Pipeline,
    /// Orders the window's untracked writes across the encoders a seam splits.
    fence: Fence,
    /// GPU -> host: seam x's part is written, relay it. Host -> GPU: the peer's part for x is in place.
    posted: mtl.SharedEvent,
    landed: mtl.SharedEvent,
    /// Exchanges encoded so far: the same count on both Macs.
    x: u64 = 0,
    bytes: []u32,
    queued: std.atomic.Value(u64) = .init(0),
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    /// Commands sent (rank 0) or taken (rank 1) so far.
    cmd: u64 = 0,

    /// Connect to the peer named in `settings_path` (speed-up mode's file), exchanges up to `bytes`, and start sending.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, settings_path: []const u8, bytes: usize) !*Pair {
        const l: Layout = .{ .slot = pages(bytes) };
        const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
        const s = try settings.read(gpa, text);
        if (s.rank > 1 or s.links.len != 1) return error.PairTwoRanksOneLink;
        const lib = try gpa.dupeSentinel(u8, s.library, 0);
        const ep = try fabric.mcdma.Endpoint.create(gpa, lib, .{ .rank = s.rank, .ranks = 2, .window_bytes = l.window(), .staging_bytes = 4 << 20, .links = s.links, .timeout_ns = 60 * std.time.ns_per_s, .connect_timeout_ns = 300 * std.time.ns_per_s });
        errdefer ep.deinit();
        const rd = ep.rdma();
        const win = rd.window();
        const lib_m = try mtl.Library.fromSource(device, sources.core_pair, mtl.CompileOptions.mlx());
        defer lib_m.deinit();
        const fence = try Fence.init(device);
        errdefer fence.deinit();
        const posted = try device.sharedEvent();
        errdefer posted.deinit();
        const landed = try device.sharedEvent();
        errdefer landed.deinit();
        const p = try gpa.create(Pair);
        p.* = .{
            .benchmark_allocator = gpa,
            .rank = s.rank,
            .peer = 1 - s.rank,
            .l = l,
            .ep = ep,
            .rd = rd,
            .win = win,
            .wbuf = try device.bufferNoCopy(win.ptr, win.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked),
            .add_rms = try mtl.Pipeline.init(device, lib_m, "pair_add_rms", false),
            .argmax_pipe = try mtl.Pipeline.init(device, lib_m, "pair_argmax", false),
            .pick_pipe = try mtl.Pipeline.init(device, lib_m, "pair_pick", false),
            .fence = fence,
            .posted = posted,
            .landed = landed,
            .bytes = try gpa.alloc(u32, JOBS),
        };
        // both Macs up before the first exchange: a word each way
        p.benchmark_group = try @import("benchmark_group.zig").metal(gpa, io, device, rd, l.flags() + 4096, l.flags() + HELLO, 2);
        errdefer if (p.benchmark_group) |b| gpa.free(b);
        p.thread = try std.Thread.spawn(.{}, service, .{p});
        return p;
    }

    /// Rank 0 tells rank 1 it is done (its `next` returns null); then the sending thread and the link close.
    pub fn deinit(p: *Pair) void {
        if (p.rank == 0 and !p.failed.load(.acquire)) p.send(0, &.{}) catch {};
        p.rd.flush() catch {};
        p.stop.store(true, .release);
        p.landed.set(seam_failed);
        if (p.thread) |t| t.join();
        p.posted.deinit();
        p.landed.deinit();
        p.fence.deinit();
        p.wbuf.deinit();
        p.ep.deinit();
        if (p.benchmark_allocator) |a| if (p.benchmark_group) |b| a.free(b);
    }

    fn word64(p: *const Pair, off: usize) *u64 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }
    fn word32(p: *const Pair, off: usize) *u32 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }

    /// GPU waits that gave up (a peer that never answered): nonzero means the run is invalid.
    pub fn gaveUp(p: *const Pair) u32 {
        return @atomicLoad(u32, p.word32(p.l.sync() + GAVE_UP * 4), .acquire);
    }

    /// Where the next exchange's part goes (rows x width fp32, rows packed): the producer writes it here.
    pub fn part(p: *const Pair) Ref {
        return .{ .buf = p.wbuf, .off = p.l.send(p.x + 1) };
    }

    fn queue(p: *Pair, bytes: usize) u64 {
        p.x += 1;
        p.bytes[p.x % JOBS] = @intCast(bytes);
        p.queued.store(p.x, .release);
        return p.x;
    }

    /// Split the compute encoder across an MTLSharedEvent hand-off so host MCDMA relays run without GPU spinning.
    fn seam(enc: *mtl.ComputeEncoder, fence: Fence, posted: mtl.SharedEvent, landed: mtl.SharedEvent, x: u64) void {
        const cb = enc.commandBuffer();
        const mode = enc.dispatchType();
        fence.update(enc.*);
        enc.end();
        cb.signal(posted, x);
        cb.waitFor(landed, x);
        enc.* = cb.compute(mode);
        fence.wait(enc.*);
    }

    /// After `part()` was written: relay it across the shared-event seam, h += rank 0's + rank 1's, y = rms(h) w.
    pub fn addRms(p: *Pair, e: *mtl.ComputeEncoder, h: Ref, w: Ref, y: Ref, rows: u32, width: u32, eps: f32) void {
        const x = p.queue(@as(usize, rows) * width * 4);
        seam(e, p.fence, p.posted, p.landed, x);
        e.setPipeline(p.add_rms);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setValue(PairRows{ .width = width, .stride = width, .rank = p.rank, .x = @truncate(x), .eps = eps }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.setBuffer(p.wbuf, p.l.recv(x), 3);
        e.setBuffer(h.buf, h.off, 4);
        e.setBuffer(w.buf, w.off, 5);
        e.setBuffer(y.buf, y.off, 6);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    }

    /// Each row's pick over both Macs' logits (this one's n columns from id lo, row stride `stride`) into picks.
    pub fn argmax(p: *Pair, e: *mtl.ComputeEncoder, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
        const x = p.queue(@as(usize, rows) * 8);
        e.setPipeline(p.argmax_pipe);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setValue([4]u32{ stride, lo, n, 0 }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
        seam(e, p.fence, p.posted, p.landed, x);
        e.setPipeline(p.pick_pipe);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setValue([2]u32{ rows, @truncate(x) }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.setBuffer(p.wbuf, p.l.recv(x), 3);
        e.setBuffer(picks.buf, picks.off, 4);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    }

    /// Rank 0: command `kind` (never 0, which ends rank 1's loop) and its words, once rank 1 took the one before.
    pub fn send(p: *Pair, kind: u32, words: []const u32) !void {
        if (p.rank != 0) return error.FollowsPeer;
        if (words.len > command_words) return error.CommandTooLong;
        raise();
        try p.reach(p.l.flags() + CMD_ACK, p.cmd, true);
        p.cmd += 1;
        const head: [2]u32 = .{ kind, @intCast(words.len) };
        const out = p.l.cmdOut();
        @memcpy(p.win[out..][0..8], std.mem.asBytes(&head));
        @memcpy(p.win[out + 8 ..][0 .. 4 * words.len], std.mem.sliceAsBytes(words));
        try p.ep.writeSignalFrom(p.peer, out, p.l.cmdIn(), 8 + 4 * words.len, p.l.flags() + CMD_FLAG, p.cmd);
    }

    /// Rank 1: rank 0's next command's words into `out` and its kind; null once rank 0 is done or this Mac stops.
    pub fn next(p: *Pair, gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !?u32 {
        raise();
        p.reach(p.l.flags() + CMD_FLAG, p.cmd + 1, false) catch |err| return if (err == error.PairStopped) null else err;
        p.cmd += 1;
        const in = p.l.cmdIn();
        const head: *const [2]u32 = @ptrCast(@alignCast(p.win.ptr + in));
        if (head[1] > command_words) return error.CommandOutOfStep;
        out.clearRetainingCapacity();
        try out.appendSlice(gpa, @as([*]const u32, @ptrCast(@alignCast(p.win.ptr + in + 8)))[0..head[1]]);
        const kind = head[0];
        try p.rd.signal(p.peer, p.l.flags() + CMD_ACK, p.cmd);
        return if (kind == 0) null else kind;
    }

    /// Both Macs loaded before the first command: a word each way, waited for without a bound.
    pub fn ready(p: *Pair) !void {
        try p.rd.signal(p.peer, p.l.flags() + READY, 1);
        try p.reach(p.l.flags() + READY, 1, false);
    }

    /// This Mac's command wait ends (rank 1 at close).
    pub fn stopFollowing(p: *Pair) void {
        p.stop.store(true, .release);
    }

    /// Wait until this Mac's word at `off` reaches `value`: spins, then short sleeps (`bounded`: 60 s at most).
    fn reach(p: *Pair, off: usize, value: u64, bounded: bool) !void {
        const t0 = platform.c.mach_absolute_time();
        var spins: usize = 0;
        while (@atomicLoad(u64, p.word64(off), .acquire) < value) {
            if (p.stop.load(.acquire)) return error.PairStopped;
            if (p.failed.load(.acquire)) return error.PairLinkFailed;
            if (bounded and platform.c.mach_absolute_time() - t0 > 60 * 24_000_000) return error.PairPeerSilent;
            spins += 1;
            if (spins > 200_000) {
                const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                _ = platform.c.nanosleep(&ts, null);
            } else std.atomic.spinLoopHint();
        }
    }

    fn failSeam(p: *Pair, x: u64, what: []const u8) void {
        if (!p.failed.swap(true, .acq_rel)) {
            _ = @atomicRmw(u32, p.word32(p.l.sync() + GAVE_UP * 4), .Add, 1, .monotonic);
            std.log.err("pair rank {d}: exchange {d} failed: {s}", .{ p.rank, x, what });
        }
        p.landed.set(seam_failed);
    }

    /// Each exchange the GPU posts via `posted` goes to the peer; once the peer's flag lands, `landed` wakes the GPU.
    fn service(p: *Pair) void {
        raise();
        var next_x: u64 = 1;
        while (!p.stop.load(.acquire)) {
            var armed: u64 = 0;
            while (p.posted.value() < next_x) {
                if (p.stop.load(.acquire)) return;
                if (p.queued.load(.acquire) < next_x) {
                    armed = 0;
                    const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                    _ = platform.c.nanosleep(&ts, null);
                    continue;
                }
                if (armed == 0) armed = platform.c.mach_absolute_time();
                if (platform.c.mach_absolute_time() -% armed > seam_timeout_ms * ticks_per_ms) {
                    return p.failSeam(next_x, "GPU did not reach seam within 60 s");
                }
                std.atomic.spinLoopHint();
            }
            p.ep.writeSignalFrom(p.peer, p.l.send(next_x), p.l.recv(next_x), p.bytes[next_x % JOBS], p.l.flags() + FLAG, next_x) catch |err| {
                return p.failSeam(next_x, @errorName(err));
            };
            const t1 = platform.c.mach_absolute_time();
            while (@atomicLoad(u64, p.word64(p.l.flags() + FLAG), .acquire) < next_x) {
                if (p.stop.load(.acquire)) {
                    p.landed.set(seam_failed);
                    return;
                }
                if (platform.c.mach_absolute_time() -% t1 > seam_timeout_ms * ticks_per_ms) {
                    return p.failSeam(next_x, "peer part did not land within 60 s");
                }
                std.atomic.spinLoopHint();
            }
            p.landed.set(next_x);
            next_x += 1;
        }
    }
};

test "MTLSharedEvent seams relay pair_add_rms and pair_pick cleanly and release fast on failure" {
    const gpa = std.testing.allocator;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromSource(dev, sources.core_pair, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const add_rms_pipe = try mtl.Pipeline.init(dev, lib, "pair_add_rms", false);
    defer add_rms_pipe.deinit();
    const pick_pipe = try mtl.Pipeline.init(dev, lib, "pair_pick", false);
    defer pick_pipe.deinit();
    const fence = try Fence.init(dev);
    defer fence.deinit();
    const posted = try dev.sharedEvent();
    defer posted.deinit();
    const landed = try dev.sharedEvent();
    defer landed.deinit();

    const rows: u32 = 4;
    const width: u32 = 256;
    const n_exchanges: u64 = 16;
    const l: Layout = .{ .slot = pages(@as(usize, rows) * width * 4) };
    const mem = try gpa.alignedAlloc(u8, .fromByteUnits(PAGE), l.window());
    defer gpa.free(mem);
    @memset(mem, 0);
    const wbuf = try dev.bufferNoCopy(mem.ptr, mem.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer wbuf.deinit();

    const h_buf = try dev.buffer(@as(usize, rows) * width * 4, mtl.ResourceOptions.shared);
    defer h_buf.deinit();
    const w_buf = try dev.buffer(@as(usize, width) * 2, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    const y_buf = try dev.buffer(@as(usize, rows) * width * 4, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const picks_buf = try dev.buffer(@as(usize, rows) * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();

    @memset(h_buf.slice(f32, @as(usize, rows) * width), 0.0);
    // BF16 1.0 = 0x3F80
    @memset(w_buf.slice(u16, width), 0x3F80);

    // Pre-fill `mine` slots with constant 1.0f; host thread fills `peer` slots with 2.0f per seam,
    // and on seam n_exchanges + 1 fills pair_pick payloads.
    for (1..n_exchanges + 1) |ex| {
        const mine_slice: [*]f32 = @ptrCast(@alignCast(mem.ptr + l.send(ex)));
        for (0..@as(usize, rows) * width) |k| mine_slice[k] = 1.0;
    }

    const Relay = struct {
        mem: []u8,
        l: Layout,
        posted: mtl.SharedEvent,
        landed: mtl.SharedEvent,
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            var x: u64 = 1;
            while (x <= n_exchanges + 1 and !self.stop.load(.acquire)) {
                while (self.posted.value() < x) {
                    if (self.stop.load(.acquire)) return;
                    std.atomic.spinLoopHint();
                }
                if (x <= n_exchanges) {
                    const dst: [*]f32 = @ptrCast(@alignCast(self.mem.ptr + self.l.recv(x)));
                    for (0..@as(usize, rows) * width) |k| dst[k] = 2.0;
                } else {
                    // pair_pick: mine vs peer (peer wins row 0, mine wins row 1, tie lower-id wins row 2, tie lower-id wins row 3)
                    const mine: [*]u32 = @ptrCast(@alignCast(self.mem.ptr + self.l.send(x)));
                    const peer: [*]u32 = @ptrCast(@alignCast(self.mem.ptr + self.l.recv(x)));
                    mine[0] = @bitCast(@as(f32, 1.0));
                    mine[1] = 10;
                    peer[0] = @bitCast(@as(f32, 3.0));
                    peer[1] = 20;
                    mine[2] = @bitCast(@as(f32, 5.0));
                    mine[3] = 30;
                    peer[2] = @bitCast(@as(f32, 2.0));
                    peer[3] = 40;
                    mine[4] = @bitCast(@as(f32, 4.0));
                    mine[5] = 55;
                    peer[4] = @bitCast(@as(f32, 4.0));
                    peer[5] = 50;
                    mine[6] = @bitCast(@as(f32, 4.0));
                    mine[7] = 60;
                    peer[6] = @bitCast(@as(f32, 4.0));
                    peer[7] = 65;
                }
                self.landed.set(x);
                x += 1;
            }
        }
    };
    var relay: Relay = .{ .mem = mem, .l = l, .posted = posted, .landed = landed };
    const th = try std.Thread.spawn(.{}, Relay.run, .{&relay});
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = q.commandBuffer();
        var enc = cb.compute(.concurrent);
        for (1..n_exchanges + 1) |ex| {
            Pair.seam(&enc, fence, posted, landed, ex);
            enc.setPipeline(add_rms_pipe);
            enc.setBuffer(wbuf, l.sync(), 0);
            enc.setValue(PairRows{ .width = width, .stride = width, .rank = 0, .x = @truncate(ex), .eps = 1e-6 }, 1);
            enc.setBuffer(wbuf, l.send(ex), 2);
            enc.setBuffer(wbuf, l.recv(ex), 3);
            enc.setBuffer(h_buf, 0, 4);
            enc.setBuffer(w_buf, 0, 5);
            enc.setBuffer(y_buf, 0, 6);
            enc.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        }
        const pick_x = n_exchanges + 1;
        Pair.seam(&enc, fence, posted, landed, pick_x);
        enc.setPipeline(pick_pipe);
        enc.setBuffer(wbuf, l.sync(), 0);
        enc.setValue([2]u32{ rows, @truncate(pick_x) }, 1);
        enc.setBuffer(wbuf, l.send(pick_x), 2);
        enc.setBuffer(wbuf, l.recv(pick_x), 3);
        enc.setBuffer(picks_buf, 0, 4);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
    }
    relay.stop.store(true, .release);
    th.join();

    // After 16 exchanges adding (1.0 + 2.0) = 3.0 each, every h element == 48.0 and RMSNorm(48.0) ~= 1.0.
    const h_out = h_buf.slice(f32, @as(usize, rows) * width);
    const y_out = y_buf.slice(f32, @as(usize, rows) * width);
    for (h_out, y_out) |hv, yv| {
        try std.testing.expectApproxEqAbs(@as(f32, 48.0), hv, 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), yv, 1e-3);
    }
    try std.testing.expectEqualSlices(u32, &.{ 20, 30, 50, 60 }, picks_buf.slice(u32, rows));

    // Failure path: setting sync[GAVE_UP] and landed = seam_failed releases GPU immediately and writes 0xFFFFFFFF.
    const gave_ptr: *u32 = @ptrCast(@alignCast(mem.ptr + l.sync() + GAVE_UP * 4));
    @atomicStore(u32, gave_ptr, 1, .release);
    landed.set(seam_failed);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = q.commandBuffer();
        var enc = cb.compute(.concurrent);
        Pair.seam(&enc, fence, posted, landed, n_exchanges + 2);
        enc.setPipeline(pick_pipe);
        enc.setBuffer(wbuf, l.sync(), 0);
        enc.setValue([2]u32{ rows, @truncate(n_exchanges + 2) }, 1);
        enc.setBuffer(wbuf, l.send(n_exchanges + 2), 2);
        enc.setBuffer(wbuf, l.recv(n_exchanges + 2), 3);
        enc.setBuffer(picks_buf, 0, 4);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
    }
    try std.testing.expectEqualSlices(u32, &.{ 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF }, picks_buf.slice(u32, rows));
}

test "the window's regions do not overlap and its words sit on their pages" {
    const l: Layout = .{ .slot = pages(256 * 6144 * 4) };
    try std.testing.expect(l.send(1) >= l.recv(1) + l.slot and l.send(0) >= 2 * l.slot + PAGE and l.send(0) + l.slot <= l.send(1));
    try std.testing.expect(l.cmdIn() >= l.send(1) + l.slot and l.cmdOut() >= l.cmdIn() + CMD_BYTES + 64);
    try std.testing.expect(l.flags() >= l.cmdOut() + 8 + 4 * command_words and READY + 8 <= PAGE and l.window() % PAGE == 0);
    try std.testing.expect(reached(1, 0xFFFFFFFF) and !reached(5, 6));
}
