//! Ling-3.x's MTP drafter (num_nextn_predict_layers = 1) on the rank that serves: the layer past the trunk, whole.
//! As the bundled modeling (BailingMoeV3MTPLayer) and exllamav3's bailing_hybrid_mtp.py run it: row p takes the
//! trunk's POST-final-norm state at p and the token at p + 1, x = eh_proj([enorm(embed(t)) | hnorm(h)]), one MLA + MoE
//! block (no SwiGLU clamp) with its own latent cache at position p, final_layernorm, then the whole lm_head: the draft
//! for p + 2. Chained drafts feed the MTP's own final-normed state back as h. Drafts are only proposals: every one is
//! verified by the trunk's window, so the served tokens are the trunk's whether a draft lands or not.
//! The layer loads whole on rank 0 (TP ranks > 0 never see it: no collective of its own, the steps' link unchanged).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const weights = @import("weights.zig");
const fw = @import("forward.zig");
const graph = @import("graph.zig");

const glue = graph.glue;

/// Rows of trunk states a sequence keeps for its next draft (a verify window's).
pub const rows_max = fw.window_rows;
/// Rows one MTP forward takes: prompt rows are absorbed in blocks of these (fewer passes over the experts).
pub const block_rows = 128;
/// Rows one MTP attention call takes (absorbed prompt blocks loop): 2 x 64 heads x the chunks, ~0.2 GiB at 430K.
const att_rows = 2;
/// Drafts a round holds at most.
pub const max_depth = 8;

/// One sequence's MTP part: the layer's latent cache (its own State), the trunk rows' states the next draft absorbs.
pub const Seq = struct {
    st: fw.State,
    hid: cuda.DeviceBuffer, // bf16 [rows_max][hidden]: the trunk's final-normed rows of the last window (or prompt end)
    held: [max_depth]u32 = undefined,
    nheld: usize = 0,

    pub fn deinit(q: *Seq) void {
        q.hid.free();
        q.st.deinit();
    }

    pub fn bytes(q: *const Seq) u64 {
        return q.st.arena.buf.len + q.hid.len;
    }
};

pub const Mtp = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: weights.Weights,
    x: weights.MtpExtra,
    g: fw.Graph,
    att: fw.Att,
    b: fw.Buffers, // draft rows (a verify window's at most)
    bp: fw.Buffers, // prompt rows, block_rows a pass (prompt mode: decode Buffers take a window's rows only)
    last: enum { b, bp } = .b, // whose normed rows the last absorb left
    pairs: cuda.DeviceBuffer,
    depth: u32,
    capacity: usize,
    // counters (rank 0's log)
    drafted: u64 = 0,
    absorbed: u64 = 0,

    /// The MTP layer from `ck` (still open), at `capacity` positions a sequence; `embed` the trunk's embedding rows.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *const fw.Modules, s: cuda.Stream, ck: *core.Checkpoint, c: config.Config, capacity: usize, embed: u64, depth: u32) !*Mtp {
        const t = try gpa.create(Mtp);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .d = d, .w = undefined, .x = undefined, .g = undefined, .att = undefined, .b = undefined, .bp = undefined, .pairs = undefined, .depth = @min(depth, max_depth), .capacity = capacity };
        {
            var pack = try cuda.modelopt.Packer.load(d);
            defer pack.unload();
            const l = try weights.loadMtp(gpa, d, s, &pack, ck, c);
            t.w = l.w;
            t.x = l.x;
        }
        errdefer t.w.drop(weights.drains(s));
        t.w.embed = embed; // not owned: the trunk's
        t.g = try fw.Graph.init(gpa, d, m, s, &t.w);
        errdefer t.g.drop(weights.drains(s));
        t.att = try fw.Att.init(d, &t.w, &.{att_rows}, capacity); // drafts are one row: a small scratch (64 heads)
        errdefer t.att.deinit();
        t.b = try fw.Buffers.init(d, m, &t.w, rows_max, false, capacity, &t.att);
        errdefer t.b.deinit();
        t.bp = try fw.Buffers.initRows(d, m, &t.w, block_rows, true, capacity, &t.att, 1);
        errdefer t.bp.deinit();
        t.pairs = try cuda.DeviceBuffer.alloc(d, 8 * block_rows);
        return t;
    }

    pub fn deinit(t: *Mtp) void {
        t.pairs.free();
        t.bp.deinit();
        t.b.deinit();
        t.att.deinit();
        t.g.deinit();
        t.w.embed = 0;
        t.w.deinit();
        const gpa = t.gpa;
        gpa.destroy(t);
    }

    /// Bytes the drafter holds besides each sequence's part (weights, scratch).
    pub fn fixedBytes(t: *const Mtp) u64 {
        return t.att.arena.buf.len + t.b.arena.buf.len + t.bp.arena.buf.len;
    }

    pub fn newSeq(t: *const Mtp, gpa: std.mem.Allocator) !Seq {
        var st = try fw.State.init(gpa, t.d, &t.g, t.capacity);
        errdefer st.deinit();
        const hid = try cuda.DeviceBuffer.alloc(t.d, rows_max * @as(usize, t.w.config.hidden) * 2);
        try hid.fill8(0, null);
        return .{ .st = st, .hid = hid };
    }

    fn forward(t: *const Mtp, m: *const fw.Modules, s: cuda.Stream, b: *const fw.Buffers) fw.Forward {
        return .{ .m = m, .g = &t.g, .s = s, .b = b };
    }

    fn lastBuf(t: *const Mtp) *const fw.Buffers {
        return if (t.last == .bp) &t.bp else &t.b;
    }

    /// MTP rows at positions at .. at + ids.len: row r's trunk state at `hid` + r rows, its next token ids[r].
    /// The sequence's MTP cache is cut back to `at` first (rows past it were chained drafts or another turn's).
    /// Leaves the last row's final-normed state in b.normed's row (n - 1) of the last block, n returned.
    pub fn absorb(t: *Mtp, m: *const fw.Modules, s: cuda.Stream, q: *Seq, hid: u64, ids: []const u32, at: usize) !usize {
        if (ids.len == 0) return error.NoRows;
        if (at + ids.len + 1 > q.st.capacity) return error.CacheFull;
        const D: usize = t.w.config.hidden;
        t.last = if (ids.len > rows_max) .bp else .b;
        const b = t.lastBuf();
        const step: usize = if (t.last == .bp) block_rows else rows_max;
        const f = t.forward(m, s, b);
        const o = f.ops();
        const eps = t.w.config.eps;
        q.st.pending = 0;
        try q.st.setPos(s, at);
        var done: usize = 0;
        var n: usize = 0;
        while (done < ids.len) {
            n = @min(step, ids.len - done);
            var x: [block_rows]i32 = undefined;
            for (ids[done..][0..n], x[0..n]) |id, *v| v.* = @intCast(id);
            try f.upload(x[0..n]);
            try f.embedRows(n);
            // [enorm(embed) | hnorm(h)] side by side in b.gu (rows x 2 hidden), then eh_proj into the residual b.x
            try glue.rmsnorm(o.set(), s, b.x, D, t.x.enorm, b.gu, 2 * D, null, eps, n, D);
            try glue.rmsnorm(o.set(), s, hid + done * D * 2, D, t.x.hnorm, b.gu + D * 2, 2 * D, null, eps, n, D);
            try o.mm(t.x.eh, b.gu, 2 * D, n, b.x);
            const seg = [_]fw.Seg{.{ .st = &q.st, .row0 = 0, .rows = n }};
            try f.one(&seg, 0, null);
            try f.final(n);
            try f.commit(&q.st, n);
            done += n;
        }
        t.absorbed += ids.len;
        return n;
    }

    /// The greedy draft of b.normed's row `row` through the whole head: the token.
    fn top(t: *Mtp, m: *const fw.Modules, s: cuda.Stream, row: usize) !u32 {
        const D: usize = t.w.config.hidden;
        const V: usize = t.w.config.vocab;
        const head = t.w.head orelse return error.TiedHeadNotBuilt;
        const b = t.lastBuf();
        const f = t.forward(m, s, b);
        try f.ops().mm(head, b.normed + row * D * 2, D, 1, b.logits);
        var a: cuda.Args = .{};
        inline for (.{ b.logits, @as(i64, @intCast(V)), @as(u32, 0), t.pairs.ptr }) |v| a.add(v);
        try cuda.launch.launch(m.glue.top1, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, s, &a);
        try s.synchronize();
        var got: [2]u32 = undefined;
        try t.pairs.download(0, std.mem.sliceAsBytes(&got));
        return got[1];
    }

    /// Absorb the kept rows (q.hid's first follow.len rows, positions first ..) and hold `depth` drafts in q.held.
    pub fn draft(t: *Mtp, m: *const fw.Modules, s: cuda.Stream, q: *Seq, follow: []const u32, first: usize, depth: usize) !void {
        q.nheld = 0;
        const D: usize = t.w.config.hidden;
        var n = try t.absorb(m, s, q, q.hid.ptr, follow, first);
        var pos = first + follow.len;
        const want = @min(depth, @min(t.depth, max_depth));
        var k: usize = 0;
        while (k < want) : (k += 1) {
            const tok = try t.top(m, s, n - 1);
            q.held[k] = tok;
            q.nheld = k + 1;
            t.drafted += 1;
            if (k + 1 == want or pos + 2 >= q.st.capacity) break;
            // chain: the MTP's own final-normed state as h, the draft as the next token, one row at pos
            try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(q.hid.ptr, t.lastBuf().normed + (n - 1) * D * 2, D * 2, s.handle), "cuMemcpyDtoDAsync");
            n = try t.absorb(m, s, q, q.hid.ptr, &.{tok}, pos);
            pos += 1;
        }
    }

    /// A first pass on a scratch sequence at the widest block, before the trunk captures graphs: the shared EXL3
    /// scratch (rotated inputs, split partials, counters) grows here, to eh_proj's and the whole layer's widths.
    pub fn warm(t: *Mtp, gpa: std.mem.Allocator, m: *const fw.Modules, s: cuda.Stream) !void {
        var q = try t.newSeq(gpa);
        defer q.deinit();
        var ids: [block_rows]u32 = undefined;
        for (&ids, 0..) |*v, i| v.* = @intCast(1000 + 37 * i);
        try q.st.reset(s);
        var hid = try cuda.DeviceBuffer.alloc(t.d, block_rows * @as(usize, t.w.config.hidden) * 2);
        defer hid.free();
        try hid.fill8(0, null);
        _ = try t.absorb(m, s, &q, hid.ptr, &ids, 0);
        try t.draft(m, s, &q, ids[0..1], rows_max, 2);
        try s.synchronize();
        t.drafted = 0;
        t.absorbed = 0;
    }
};
