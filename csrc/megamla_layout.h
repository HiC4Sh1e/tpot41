#pragma once
// Separate from the normal TP8 flags and RS/AG workspaces (end at 2.54 MiB).
// 6 KV stripes, 12 ID stripes. Each has a local sequence and a remote notification.
namespace megamla {
constexpr unsigned kBase = 4u << 20;
constexpr unsigned kLanes = 42; // lanes 18..41 carry the three directed XOR links
constexpr unsigned kStride = 32;
constexpr unsigned kData = 4096;
constexpr unsigned kBytes = kData + kLanes * 1024u;
}
