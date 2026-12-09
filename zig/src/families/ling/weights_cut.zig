//! A TP rank's share of Ling's tensors: EXL3 by whole 128-wide blocks (output columns, input rows), bf16 by rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const proj = @import("weights_proj.zig");

const Reader = proj.Reader;
const Proj = proj.Proj;
const Tensor = core.checkpoint.Tensor;

/// [lo, hi) of an axis.
pub const Span = struct {
    lo: usize,
    hi: usize,

    pub fn len(s: Span) usize {
        return s.hi - s.lo;
    }
};

/// A linear [n, k]'s part: output rows in the `out` spans, in order (none: every row), input columns `in` (null: all).
pub const Cut = struct { out: []const Span = &.{}, in: ?Span = null };

/// Rank `rank`'s even share of `total`.
pub fn even(total: usize, rank: usize, world: usize) Span {
    const w = total / world;
    return .{ .lo = rank * w, .hi = (rank + 1) * w };
}

/// Rank `rank`'s share of `units` whole units: the first `units % world` ranks take one more (TP=3: 4/3/3 of 10).
pub fn units(n: usize, rank: usize, world: usize) Span {
    const base = n / world;
    const extra = n % world;
    const lo = rank * base + @min(rank, extra);
    return .{ .lo = lo, .hi = lo + base + @intFromBool(rank < extra) };
}

/// units() with the extra units on the last ranks instead (TP=3: 3/3/4 of 10).
pub fn unitsLast(n: usize, rank: usize, world: usize) Span {
    const r = units(n, world - 1 - rank, world); // the mirror rank's count, laid out from the front
    const base = n / world;
    const extra = n % world;
    const first_plain = world - extra; // ranks before this one hold `base` each
    const lo = if (rank < first_plain) rank * base else first_plain * base + (rank - first_plain) * (base + 1);
    return .{ .lo = lo, .hi = lo + r.len() };
}

/// TF_LING_MOE_EXTRA=a,b,c (one count a rank, summing to the MoE layers): when the routed experts' width does not
/// split evenly (Ling-3.2 at TP=3: 10 blocks, 3/3/3 and one more), in how many MoE layers each rank holds the extra
/// block, spread evenly over the layers. Unset: the last rank holds it in every layer (share()), as before.
pub const moe_extra_switch = "TF_LING_MOE_EXTRA";

pub fn moeQuota(c: *const config.Config, world: usize) !?[8]u32 {
    const raw = std.c.getenv(moe_extra_switch) orelse return null;
    const text = std.mem.span(raw);
    if (text.len == 0 or world <= 1) return null;
    var q: [8]u32 = @splat(0);
    var it = std.mem.splitScalar(u8, text, ',');
    var n: usize = 0;
    var sum: usize = 0;
    while (it.next()) |part| : (n += 1) {
        if (n >= world) return error.InvalidEnvironment;
        q[n] = std.fmt.parseInt(u32, std.mem.trim(u8, part, " "), 10) catch return error.InvalidEnvironment;
        sum += q[n];
    }
    const moe_layers = c.layers - c.dense_layers;
    if (n != world or sum != moe_layers or (c.moe_inter / 128) % world != 1) {
        std.log.err("{s}={s}: needs {d} counts summing to the {d} MoE layers, and a width of {d} blocks one past a multiple of {d}", .{ moe_extra_switch, text, world, moe_layers, c.moe_inter / 128, world });
        return error.InvalidEnvironment;
    }
    return q;
}

/// The rank holding MoE layer `layer`'s extra block under `quota`: layers dealt in order to the rank furthest behind
/// its share (ties to the lowest rank), so each rank's layers spread over the depth.
pub fn moeOwner(c: *const config.Config, quota: [8]u32, world: usize, layer: u32) usize {
    const n: i64 = @intCast(c.layers - c.dense_layers);
    var given: [8]i64 = @splat(0);
    var owner: usize = 0;
    var j: u32 = c.dense_layers;
    while (j <= layer) : (j += 1) {
        const k: i64 = j - c.dense_layers + 1;
        var best: ?usize = null;
        var lead: i64 = 0;
        for (0..world) |r| {
            if (given[r] >= quota[r]) continue;
            const v = @as(i64, quota[r]) * k - given[r] * n;
            if (best == null or v > lead) {
                best = r;
                lead = v;
            }
        }
        owner = best.?;
        given[owner] += 1;
    }
    return owner;
}

/// Rank `rank`'s share of the routed experts' width `total` in MoE layer `layer` (share() without a quota).
pub fn moeShare(c: *const config.Config, total: usize, layer: u32, rank: usize, world: usize) !Span {
    const quota = (try moeQuota(c, world)) orelse return share(total, 128, rank, world);
    const owner = moeOwner(c, quota, world, layer);
    const base = total / 128 / world;
    var lo: usize = 0;
    for (0..rank) |r| lo += base + @intFromBool(r == owner);
    const w = base + @intFromBool(rank == owner);
    return .{ .lo = lo * 128, .hi = (lo + w) * 128 };
}

test "a quota of 13/24/31 over 68 MoE layers deals each rank its count, spread over the depth" {
    var c: config.Config = undefined;
    c.layers = 72;
    c.dense_layers = 4;
    c.moe_inter = 1280;
    const q = [8]u32{ 13, 24, 31, 0, 0, 0, 0, 0 };
    var got: [3]u32 = @splat(0);
    for (4..72) |l| got[moeOwner(&c, q, 3, @intCast(l))] += 1;
    try std.testing.expectEqualSlices(u32, &.{ 13, 24, 31 }, &got);
}

/// Rank `rank`'s share of `total` in whole `unit`s (128-wide blocks for widths and the vocabulary). The extra blocks
/// go to the last ranks, rank 0 (it serves the API and holds the heads' extra pair) keeps the smallest share.
pub fn share(total: usize, unit: usize, rank: usize, world: usize) Span {
    const u = unitsLast(total / unit, rank, world);
    return .{ .lo = u.lo * unit, .hi = u.hi * unit };
}

/// The widest rank's share of `total` (the last rank's: share()).
pub fn widest(total: usize, unit: usize, world: usize) usize {
    return share(total, unit, world - 1, world).len();
}

/// Rank `rank`'s heads of `heads`, in pairs: an MLA head's q is 192 wide, so a pair is the smallest share on whole
/// 128-wide blocks (TP=3 over 64 heads: 22/22/20). Even worlds dividing the pairs get the even share as before.
pub fn heads(n: usize, rank: usize, world: usize) Span {
    const p = units(n / 2, rank, world);
    return .{ .lo = p.lo * 2, .hi = p.hi * 2 };
}

/// `per` values a head, for rank `rank`'s heads of `n`.
pub fn headCols(n: usize, per: usize, rank: usize, world: usize) Span {
    const h = heads(n, rank, world);
    return .{ .lo = h.lo * per, .hi = h.hi * per };
}

/// A rank's config: heads (in pairs) and widths (in whole 128-wide blocks, EXL3's tiles) shared over the world; a
/// world that does not divide them leaves the first ranks one unit more (TP=3: heads 22/22/20, experts 512/384/384).
pub fn rankConfig(c: config.Config, world: u32, rank: u32, why: *config.Why) !config.Config {
    if (world == 1) return c;
    if (c.quant != .exl3) {
        why.set("TP over {d} ranks reads EXL3 packs only (their 128-wide blocks are the cuts)", .{world});
        return error.TpFormat;
    }
    if (rank >= world) return error.BadRank;
    var r = c;
    const widths = [_]struct { []const u8, u32, u32 }{
        .{ "intermediate_size", c.dense_inter, @intFromBool(c.dense_layers > 0) },
        .{ "moe_intermediate_size", c.moe_inter, 1 },
        .{ "the shared expert's width", c.shared_inter, @intFromBool(c.shared_inter > 0) },
        .{ "vocab_size", c.vocab, 1 },
    };
    for (widths) |p| if (p[2] == 1 and (p[1] % 128 != 0 or p[1] / 128 < world)) {
        why.set("{s} {d} does not split into {d} shares of whole 128-wide blocks", .{ p[0], p[1], world });
        return error.TpShape;
    };
    if (c.kda_heads % 2 != 0 or c.mla_heads % 2 != 0 or c.kda_heads / 2 < world or c.mla_heads / 2 < world or
        (c.kda_heads * c.kda_dim) % 128 != 0)
    {
        why.set("{d} KDA and {d} MLA heads do not split in pairs over {d} ranks", .{ c.kda_heads, c.mla_heads, world });
        return error.TpShape;
    }
    r.kda_heads = @intCast(heads(c.kda_heads, rank, world).len());
    r.mla_heads = @intCast(heads(c.mla_heads, rank, world).len());
    if (c.dense_layers > 0) r.dense_inter = @intCast(share(c.dense_inter, 128, rank, world).len());
    r.moe_inter = @intCast(share(c.moe_inter, 128, rank, world).len());
    if (try moeQuota(&c, world) != null) r.moe_inter = @intCast(widest(c.moe_inter, 128, world)); // buffers: the widest layer
    if (c.shared_inter > 0) r.shared_inter = @intCast(share(c.shared_inter, 128, rank, world).len());
    // each head's columns stay on whole blocks: KDA heads are 128 wide, MLA heads in pairs (2 x 192, 2 x 256, 2 x 128)
    if ((r.mla_heads * c.qkDim()) % 128 != 0 or (r.mla_heads * (c.nope + c.v_dim)) % 128 != 0 or (r.mla_heads * c.v_dim) % 128 != 0) {
        why.set("{d} MLA heads a rank are not whole 128-wide blocks", .{r.mla_heads});
        return error.TpShape;
    }
    return r;
}

fn blocks(s: Span) !void {
    if (s.lo % 128 != 0 or s.hi % 128 != 0 or s.hi <= s.lo) return error.TpCut;
}

/// `t` [rows][row bytes] cut to rows `s` (and the shape to match).
fn rowsOf(t: Tensor, s: Span) Tensor {
    var u = t;
    const row = t.bytes.len / t.shape[0];
    u.bytes = t.bytes[s.lo * row .. s.hi * row];
    u.shape[0] = s.len();
    return u;
}

/// Linear `module` [n, k], cut; whole when the cut is empty (the TP=1 path, as Reader.linear reads it).
pub fn linear(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
    if (cut.out.len == 0 and cut.in == null) return r.linear(module, n, k);
    var b: [256]u8 = undefined;
    const trellis = try std.fmt.bufPrint(&b, "{s}.trellis", .{module});
    if (r.c.quant == .exl3 and r.ck.has(trellis)) return .{ .exl3 = try exl3(r, module, n, k, cut) };
    if (r.c.format(module) != .bf16 and r.c.quant != .exl3) return error.TpFormat;
    return plain(r, module, n, k, cut);
}

/// An EXL3 linear's cut as its own stored matrix: each tile row's spans of tile columns, or whole tile rows.
fn exl3(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !cuda.exl3.Weight {
    const g = try Reader.exl3Group(r.ck, module, n, k, r.c.codebook);
    const tile = g.trellis.shape[2] * 2;
    const nt = g.n / 16;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    var sv: std.ArrayList(u8) = .empty;
    defer sv.deinit(r.gpa);
    var su: []const u8 = g.suh.bytes;
    var kk = k;
    var nn = g.n;
    if (cut.in) |s| {
        if (cut.out.len != 0) return error.TpCut;
        try blocks(s);
        try host.appendSlice(r.gpa, g.trellis.bytes[(s.lo / 16) * nt * tile .. (s.hi / 16) * nt * tile]);
        su = g.suh.bytes[s.lo * 2 .. s.hi * 2];
        try sv.appendSlice(r.gpa, g.svh.bytes);
        kk = s.len();
    } else {
        nn = 0;
        for (cut.out) |s| {
            try blocks(s);
            nn += s.len();
            try sv.appendSlice(r.gpa, g.svh.bytes[s.lo * 2 .. s.hi * 2]);
        }
        for (0..k / 16) |row| for (cut.out) |s| {
            try host.appendSlice(r.gpa, g.trellis.bytes[row * nt * tile + (s.lo / 16) * tile ..][0 .. (s.len() / 16) * tile]);
        };
    }
    const st = cuda.exl3.strides(kk, nn, g.halves, false);
    var nb: [256]u8 = undefined;
    return .{
        .trellis = try r.store.keep(host.items, module),
        .suh = try r.store.keep(su, try std.fmt.bufPrint(&nb, "{s}.suh", .{module})),
        .svh = try r.store.keep(sv.items, try std.fmt.bufPrint(&nb, "{s}.svh", .{module})),
        .k = @intCast(kk),
        .n = @intCast(nn),
        .halves = g.halves,
        .codebook = g.codebook,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
}

/// A bf16 (or an EXL3 pack's fp16) linear cut by output rows, or by input columns, rounded to bf16 for the lanes.
fn plain(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
    var b: [256]u8 = undefined;
    const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight", .{module}));
    if (!(t.is(.bf16, &.{ n, k }) or t.is(.f16, &.{ n, k }))) return error.UnexpectedTensor;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    var rows: usize = 0;
    var cols = k;
    if (cut.in) |s| {
        cols = s.len();
        rows = n;
        for (0..n) |i| {
            var u = rowsOf(t, .{ .lo = i, .hi = i + 1 });
            u.bytes = u.bytes[s.lo * 2 .. s.hi * 2];
            u.shape[1] = cols;
            try proj.append(r.gpa, &host, u, .bf16);
        }
    } else for (cut.out) |s| {
        rows += s.len();
        try proj.append(r.gpa, &host, rowsOf(t, s), .bf16);
    }
    var u = t;
    u.dtype = .bf16;
    u.bytes = host.items;
    u.shape[0] = rows;
    u.shape[1] = cols;
    return r.bf16Of(module, u, rows, cols);
}

/// A vector `tensor` of `numel` values (A_log, dt_bias) cut to `s`, as `to`.
pub fn small(r: *Reader, tensor: []const u8, numel: usize, to: core.checkpoint.DType, s: Span) !u64 {
    const t = try r.ck.get(tensor);
    if (t.numel() != numel) return error.UnexpectedTensor;
    var u = t;
    u.rank = 1;
    u.shape[0] = numel;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    try proj.append(r.gpa, &host, rowsOf(u, s), to);
    return r.store.keep(host.items, tensor);
}

/// The fused q|k|v conv1d [3n][taps] cut to `spans` of channels, fp32.
pub fn convs(r: *Reader, tensor: []const u8, n3: usize, taps: usize, spans: []const Span) !u64 {
    const t = try r.ck.get(tensor);
    if (t.numel() != n3 * taps) return error.UnexpectedTensor;
    var u = t;
    u.rank = 2;
    u.shape[0] = n3;
    u.shape[1] = taps;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    for (spans) |s| try proj.append(r.gpa, &host, rowsOf(u, s), .f32);
    return r.store.keep(host.items, tensor);
}

/// One expert's trellis cut by width: gate and up by tile columns, down by tile rows (into `a`, or a view).
pub fn expertTrellis(a: std.mem.Allocator, g: Reader.Group, k: usize, by_cols: bool, s: Span) ![]const u8 {
    try blocks(s);
    const tile = g.trellis.shape[2] * 2;
    const nt = g.n / 16;
    if (!by_cols) return g.trellis.bytes[(s.lo / 16) * nt * tile .. (s.hi / 16) * nt * tile];
    const w = (s.len() / 16) * tile;
    const out = try a.alloc(u8, (k / 16) * w);
    for (0..k / 16) |row| @memcpy(out[row * w ..][0..w], g.trellis.bytes[row * nt * tile + (s.lo / 16) * tile ..][0..w]);
    return out;
}

test "a TP=2 config halves heads and widths on whole 128-wide blocks; other worlds and shapes are refused" {
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    try std.testing.expectError(error.TpFormat, rankConfig(c, 2, 0, &why));
    c.quant = .exl3;
    const r = try rankConfig(c, 2, 0, &why);
    try std.testing.expectEqual(@as(u32, 32), r.kda_heads);
    try std.testing.expectEqual(@as(u32, 32), r.mla_heads);
    try std.testing.expectEqual(@as(u32, 640), r.moe_inter);
    try std.testing.expectEqual(@as(u32, 5120), r.dense_inter);
    try std.testing.expectEqual(c.vocab, r.vocab); // the head's half is the loader's; logits stay whole
    try std.testing.expectEqual(Span{ .lo = 78592, .hi = 157184 }, share(c.vocab, 128, 1, 2));
    c.moe_inter = 128;
    try std.testing.expectError(error.TpShape, rankConfig(c, 2, 0, &why));
}

test "TP=3 shares: heads 22/22/20 in pairs, experts 512/384/384, the vocabulary on 128-wide blocks" {
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    c.quant = .exl3;
    const want_h = [_]u32{ 22, 22, 20 };
    const want_e = [_]u32{ 384, 384, 512 };
    var vsum: usize = 0;
    for (0..3) |rk| {
        const r = try rankConfig(c, 3, @intCast(rk), &why);
        try std.testing.expectEqual(want_h[rk], r.kda_heads);
        try std.testing.expectEqual(want_h[rk], r.mla_heads);
        try std.testing.expectEqual(want_e[rk], r.moe_inter);
        vsum += share(c.vocab, 128, rk, 3).len();
    }
    try std.testing.expectEqual(@as(usize, c.vocab), vsum);
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 22 }, heads(64, 0, 3));
    try std.testing.expectEqual(Span{ .lo = 44, .hi = 64 }, heads(64, 2, 3));
    try std.testing.expectEqual(Span{ .lo = 768, .hi = 1280 }, share(1280, 128, 2, 3));
    try std.testing.expectEqual(Span{ .lo = 384, .hi = 768 }, share(1280, 128, 1, 3));
    try std.testing.expectEqual(@as(usize, 410 * 128), widest(c.vocab, 128, 3));
}
