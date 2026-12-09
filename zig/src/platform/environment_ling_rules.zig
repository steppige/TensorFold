//! Ling's TP rank settings kept in their original startup-table position.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_LING_RANK", .scope = .cuda, .kind = .u32, .max = 7, .forms = "0 to TF_LING_WORLD - 1 (this rank)" },
    .{ .name = "TF_LING_WORLD", .scope = .cuda, .kind = .u32, .min = 1, .max = 8, .forms = "1 to 8 (Ling's ranks; 3 is the GB10 triangle)" },
};
