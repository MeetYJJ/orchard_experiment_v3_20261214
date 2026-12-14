// Experimental integer block hash. No ROS or production library dependencies.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
using Key = std::array<int64_t, 3>;
using Clock = std::chrono::steady_clock;
struct KeyHash {
    size_t operator()(const Key& key) const {
        size_t hash = 0;
        for (auto value : key) {
            hash ^= std::hash<int64_t>{}(value) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};
using Bucket = std::vector<int32_t>;

struct Index {
    const double* const xyz;
    const double size;
    Key low, high;
    std::unordered_map<Key, Bucket, KeyHash> buckets;
    std::vector<const Bucket*> candidates;

    Index(const double* points, int32_t count, double block_size) : xyz(points), size(block_size) {
        low.fill(std::numeric_limits<int64_t>::max());
        high.fill(std::numeric_limits<int64_t>::min());
        for (int32_t row = 0; row < count; ++row) {
            Key id;
            const double* point = points + 3 * int64_t(row);
            for (size_t axis = 0; axis < id.size(); ++axis) {
                id[axis] = static_cast<int64_t>(std::floor(point[axis] / size));
                low[axis] = std::min(low[axis], id[axis]);
                high[axis] = std::max(high[axis], id[axis]);
            }
            buckets[id].push_back(row);
        }
        candidates.reserve(64);
    }
};

int64_t elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}
}  // namespace

extern "C" void* make_hash(const double* xyz, int32_t count, double size) {
    try {
        return new Index(xyz, count, size);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void delete_hash(void* handle) { delete static_cast<Index*>(handle); }

extern "C" int32_t query_hash(void* handle, const double* minimum, const double* maximum,
                             int32_t* found, int64_t* stats) {
    const auto started = stats ? Clock::now() : Clock::time_point{};
    auto& index = *static_cast<Index*>(handle);
    if (stats != nullptr) std::fill_n(stats, 4, 0);
    Key lo, hi;
    size_t probe_count = 1;
    const size_t probe_limit = std::max<size_t>(64, index.buckets.size() * 2);
    for (size_t axis = 0; axis < lo.size(); ++axis) {
        const double first = std::floor(std::nextafter(minimum[axis], -INFINITY) / index.size);
        const double last = std::floor(std::nextafter(maximum[axis], INFINITY) / index.size);
        if (first > index.high[axis] || last < index.low[axis]) return 0;
        lo[axis] = std::max(double(index.low[axis]), first);
        hi[axis] = std::min(double(index.high[axis]), last);
        const auto count = static_cast<size_t>(hi[axis] - lo[axis] + 1);
        if (count > probe_limit / probe_count) return -1;  // exact sorted-X fallback
        probe_count *= count;
    }
    try {
        index.candidates.clear();
        for (int64_t x = lo[0]; x <= hi[0]; ++x) {
            for (int64_t y = lo[1]; y <= hi[1]; ++y) {
                for (int64_t z = lo[2]; z <= hi[2]; ++z) {
                    const auto entry = index.buckets.find({x, y, z});
                    if (entry != index.buckets.end()) index.candidates.push_back(&entry->second);
                }
            }
        }
        const auto indexed = stats ? Clock::now() : Clock::time_point{};
        int32_t count = 0;
        int64_t visited = 0;
        for (const auto* bucket : index.candidates) {
            visited += bucket->size();
            for (int32_t row : *bucket) {
                const double* xyz = index.xyz + 3 * int64_t(row);
                if (xyz[0] >= minimum[0] && xyz[0] <= maximum[0] &&
                    xyz[1] >= minimum[1] && xyz[1] <= maximum[1] &&
                    xyz[2] >= minimum[2] && xyz[2] <= maximum[2]) {
                    found[count++] = row;
                }
            }
        }
        std::sort(found, found + count);  // retain the historical first-hit order
        if (stats) {
            stats[0] = probe_count;
            stats[1] = visited;
            stats[2] = elapsed(started, indexed);
            stats[3] = elapsed(indexed, Clock::now());
        }
        return count;
    } catch (...) {
        return -1;
    }
}
