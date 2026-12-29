#pragma once

// Per-rank registered HCCL window. The TP8 graph already owns two rows
// per rank. Within a group of two or three replicas stripe those two rows.
namespace tp41_cp8 {
constexpr unsigned Base = 5u << 20;
constexpr unsigned Stripe = 32u;
constexpr unsigned Control = 4096u;
constexpr unsigned MaxPad = 527360u;
constexpr unsigned MaxTiles = (MaxPad + 127u) / 128u;
constexpr unsigned MaxLane = ((MaxTiles + 63u) / 64u) * 128u;
constexpr unsigned SlotBytes = 2u * MaxLane * 2u;
constexpr unsigned End = Base + Control + 32u * SlotBytes;
static_assert(24u * Stripe <= Control && MaxLane * 12u <= 192u * 1024u);
}
