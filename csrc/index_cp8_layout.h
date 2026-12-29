#pragma once
#include "megamla_layout.h"

// One registered HCCL window per rank. Epoch, ready and consumed rows are
// separate cache lines. No aliasing of the earlier row-pair traffic.
namespace tp41_cp8 {
constexpr unsigned Base = 5u << 20;
constexpr unsigned Stripe = 32u;
constexpr unsigned Control = 4096u;
constexpr unsigned MaxPad = 527360u;
constexpr unsigned MaxTiles = (MaxPad + 127u) / 128u;
constexpr unsigned MaxLane = ((MaxTiles + 63u) / 64u) * 128u;
constexpr unsigned SlotBytes = 6u * MaxLane * 2u;
constexpr unsigned End = Base + Control + 8u * SlotBytes;
static_assert(Base >= megamla::kBase + megamla::kBytes);
static_assert(24u * Stripe <= Control && MaxLane * 20u <= 192u * 1024u);
}
