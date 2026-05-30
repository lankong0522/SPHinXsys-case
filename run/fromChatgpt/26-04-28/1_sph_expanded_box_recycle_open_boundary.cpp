#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace SPH;

namespace CaseParam
{
    // -------------------------------------------------------------------------
    // 物性与入口设置
    // -------------------------------------------------------------------------
    Real rho_f = 5.5;                   // kg/m^3, 热燃气密度量级
    Real mu_f = 1.2e-4;                 // Pa*s, 高温燃气动力黏度量级

    // 入口模式：若 inlet_mass_flow_rate > 0，按质量流量换算平均法向速度；
    // 否则使用 fallback_mean_normal_speed。
    Real fallback_mean_normal_speed = 1.0;   // m/s，低速验证默认值
    Real inlet_mass_flow_rate = 0.0;         // kg/s，>0 时优先使用

    // 弱可压缩 SPH 中建议把 Pressure 作为表压/扰动压力。
    // 绝对压力只作为后处理偏置输出 AbsolutePressure。
    Real gauge_initial_pressure = 0.0;       // Pa
    Real absolute_pressure_offset = 5.0e6;   // Pa，仅用于输出 AbsolutePressure

    Real sound_speed_ratio = 10.0;           // c = max(ratio * U_in, minimum_sound_speed)
    Real minimum_sound_speed = 800.0;        // m/s，避免低速时人工声速过小
    Real reference_velocity_for_dt = 10.0;   // m/s，低速验证时限制外层 Dt 过大

    // -------------------------------------------------------------------------
    // 几何扩展参数，均按粒子间距 dp 计
    // -------------------------------------------------------------------------
    Real reference_resolution_divisor = 120.0; // dp = bbox_diag / divisor

    // 从原 fluid.stl 包围盒扩展为更大的全流体 box。
    // x-min 前端固定为 fluid.stl 的 x-min，不向前扩展。
    Real box_expand_yz_layers = 8.0;
    Real box_expand_xmax_layers = 20.0;

    // 入口：入口面外侧 buffer，用于粒子填充和加速。
    Real inlet_buffer_layers = 8.0;
    Real inlet_inside_control_layers = 1.5;
    Real inlet_relaxation_rate = 250.0; // 速度从当前值松弛到入口目标速度
    Real inlet_ramp_time = 2.0e-3;

    // 出口：自由压力层 + 后端回收触发层。
    Real outlet_inner_sample_layers = 4.0;
    Real outlet_outer_support_layers = 6.0;
    Real outlet_recycle_start_layers = 10.0;
    Real recycle_min_outward_speed_ratio = 0.05;

    // 粒子回收到入口 buffer 后侧。深度为入口外侧负法向方向。
    Real inlet_recycle_slot_start_layers = 6.0;
    Real inlet_recycle_slot_end_layers = 9.0;
    Real recycled_initial_speed_ratio = 0.10; // 回收后给很小初速，再由入口层加速
    Real slot_occupancy_radius_ratio = 0.65;
    int max_slot_trials = 256;
    size_t max_recycled_per_outer_step = 20000;

    // -------------------------------------------------------------------------
    // 时间与输出
    // -------------------------------------------------------------------------
    Real end_time = 0.03;
    Real output_interval = 1.0e-3;
    int sorting_interval = 100;
    int screen_output_interval = 20;

    // 输出内部几何标记时，是否使用原始 fluid.stl 做 watertight 内外判断。
    // 若 STL 不封闭或三角面有问题，可改为 false，此时只输出扩展 box 区域标记。
    bool enable_original_fluid_inside_tag = true;

    // 安全限速器，仅建议调试阶段使用，防止单个异常粒子把 acoustic dt 压到 1e-24。
    bool enable_velocity_limiter = true;
    Real max_velocity_limit = 50.0;

    // 是否启用 box 内部硬限制。通常依赖自动 box wall 即可，只有粒子飞出时才打开。
    bool enable_box_position_clamp = false;
}

namespace geometry_utils
{
struct BBox
{
    Vecd lower;
    Vecd upper;
};

inline Real clampReal(Real x, Real a, Real b)
{
    return std::max(a, std::min(b, x));
}

inline Vecd safeNormalize(const Vecd &v, const Vecd &fallback)
{
    Real n = v.norm();
    return (n > TinyReal) ? v / n : fallback;
}

inline BBox uniteBBox(const BBox &a, const BBox &b)
{
    BBox c;
    c.lower = Vecd(std::min(a.lower[0], b.lower[0]),
                   std::min(a.lower[1], b.lower[1]),
                   std::min(a.lower[2], b.lower[2]));
    c.upper = Vecd(std::max(a.upper[0], b.upper[0]),
                   std::max(a.upper[1], b.upper[1]),
                   std::max(a.upper[2], b.upper[2]));
    return c;
}

inline bool insideBBox(const Vecd &p, const BBox &b, Real margin = 0.0)
{
    return p[0] >= b.lower[0] - margin && p[0] <= b.upper[0] + margin &&
           p[1] >= b.lower[1] - margin && p[1] <= b.upper[1] + margin &&
           p[2] >= b.lower[2] - margin && p[2] <= b.upper[2] + margin;
}

struct Triangle
{
    Vecd a, b, c;
    Vecd normal;
    Real area;
};

inline Vecd closestPointOnTriangle(const Vecd &p, const Triangle &tri)
{
    const Vecd &a = tri.a;
    const Vecd &b = tri.b;
    const Vecd &c = tri.c;

    Vecd ab = b - a;
    Vecd ac = c - a;
    Vecd ap = p - a;

    Real d1 = ab.dot(ap);
    Real d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0)
        return a;

    Vecd bp = p - b;
    Real d3 = ab.dot(bp);
    Real d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3)
        return b;

    Real vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
    {
        Real v = d1 / (d1 - d3);
        return a + v * ab;
    }

    Vecd cp = p - c;
    Real d5 = ab.dot(cp);
    Real d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6)
        return c;

    Real vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
    {
        Real w = d2 / (d2 - d6);
        return a + w * ac;
    }

    Real va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
    {
        Vecd bc = c - b;
        Real w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + w * bc;
    }

    Real denom = 1.0 / (va + vb + vc);
    Real v = vb * denom;
    Real w = vc * denom;
    return a + v * ab + w * ac;
}

class STLTriangleSet
{
public:
    StdVec<Triangle> triangles_;
    BBox bbox_;
    Real area_ = 0.0;
    Vecd area_center_ = Vecd::Zero();
    Vecd area_normal_ = Vecd::Zero();

    STLTriangleSet() {}

    STLTriangleSet(const std::string &filename, Real scale)
    {
        load(filename, scale);
    }

    void load(const std::string &filename, Real scale)
    {
        bool ok = loadBinarySTL(filename, scale);
        if (!ok)
            ok = loadAsciiSTL(filename, scale);
        if (!ok || triangles_.empty())
            throw std::runtime_error("Failed to load STL: " + filename);
        computeStatistics();
    }

private:
    void pushTriangle(const Vecd &a, const Vecd &b, const Vecd &c, const Vecd &input_normal)
    {
        Triangle tri;
        tri.a = a;
        tri.b = b;
        tri.c = c;
        Vecd geom = (b - a).cross(c - a);
        Real ar = 0.5 * geom.norm();
        tri.area = ar;
        tri.normal = safeNormalize(input_normal.norm() > TinyReal ? input_normal : geom,
                                   Vecd(1.0, 0.0, 0.0));
        triangles_.push_back(tri);
    }

    bool loadBinarySTL(const std::string &filename, Real scale)
    {
        std::ifstream ifs(filename, std::ios::binary);
        if (!ifs)
            return false;

        char header[80] = {0};
        ifs.read(header, 80);
        if (!ifs)
            return false;

        uint32_t tri_count = 0;
        ifs.read(reinterpret_cast<char *>(&tri_count), sizeof(uint32_t));
        if (!ifs)
            return false;

        std::streampos expected = std::streampos(84) + std::streamoff(50) * std::streamoff(tri_count);
        ifs.seekg(0, std::ios::end);
        std::streampos actual = ifs.tellg();
        if (actual != expected)
            return false;

        ifs.seekg(84, std::ios::beg);
        triangles_.clear();
        triangles_.reserve(tri_count);

        for (uint32_t i = 0; i < tri_count; ++i)
        {
            float n[3], v1[3], v2[3], v3[3];
            uint16_t attr = 0;
            ifs.read(reinterpret_cast<char *>(n), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v1), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v2), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v3), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(&attr), sizeof(uint16_t));
            if (!ifs)
                return false;

            Real a0 = v1[0], a1 = v1[1], a2 = v1[2];
            Real b0 = v2[0], b1 = v2[1], b2 = v2[2];
            Real c0 = v3[0], c1 = v3[1], c2 = v3[2];
            Real n0 = n[0], n1 = n[1], n2 = n[2];
            Vecd a = scale * Vecd(a0, a1, a2);
            Vecd b = scale * Vecd(b0, b1, b2);
            Vecd c = scale * Vecd(c0, c1, c2);
            Vecd input_n(n0, n1, n2);
            pushTriangle(a, b, c, input_n);
        }
        return true;
    }

    bool loadAsciiSTL(const std::string &filename, Real scale)
    {
        std::ifstream ifs(filename);
        if (!ifs)
            return false;

        triangles_.clear();
        std::string line;
        Vecd current_normal = Vecd::Zero();
        StdVec<Vecd> vertices;
        vertices.reserve(3);

        while (std::getline(ifs, line))
        {
            std::stringstream ss(line);
            std::string key;
            ss >> key;
            if (key == "facet")
            {
                std::string tag;
                Real nx, ny, nz;
                ss >> tag >> nx >> ny >> nz;
                current_normal = safeNormalize(Vecd(nx, ny, nz), Vecd(1.0, 0.0, 0.0));
                vertices.clear();
            }
            else if (key == "vertex")
            {
                Real x, y, z;
                ss >> x >> y >> z;
                vertices.push_back(scale * Vecd(x, y, z));
            }
            else if (key == "endfacet")
            {
                if (vertices.size() == 3)
                {
                    pushTriangle(vertices[0], vertices[1], vertices[2], current_normal);
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }

    void computeStatistics()
    {
        bbox_.lower = Vecd(std::numeric_limits<Real>::max(),
                           std::numeric_limits<Real>::max(),
                           std::numeric_limits<Real>::max());
        bbox_.upper = Vecd(-std::numeric_limits<Real>::max(),
                           -std::numeric_limits<Real>::max(),
                           -std::numeric_limits<Real>::max());
        area_ = 0.0;
        area_center_ = Vecd::Zero();
        area_normal_ = Vecd::Zero();

        for (const auto &tri : triangles_)
        {
            const Vecd pts[3] = {tri.a, tri.b, tri.c};
            for (const auto &p : pts)
            {
                for (int k = 0; k < 3; ++k)
                {
                    bbox_.lower[k] = std::min(bbox_.lower[k], p[k]);
                    bbox_.upper[k] = std::max(bbox_.upper[k], p[k]);
                }
            }
            Vecd centroid = (tri.a + tri.b + tri.c) / 3.0;
            area_ += tri.area;
            area_center_ += tri.area * centroid;
            area_normal_ += tri.area * tri.normal;
        }

        if (area_ > TinyReal)
            area_center_ /= area_;
        area_normal_ = safeNormalize(area_normal_, Vecd(1.0, 0.0, 0.0));
    }
};

class AcceleratedOpenSurface
{
public:
    struct Query
    {
        bool valid;
        Vecd closest_point;
        Vecd inward_normal;
        Real signed_inward_distance;
        Real squared_distance;
        Real lateral_distance;
    };

private:
    STLTriangleSet surface_;
    Vecd fluid_reference_;
    BBox expanded_bbox_;
    Real max_layer_distance_;
    Real lateral_margin_;
    Real cell_size_;

    struct CellKey
    {
        int ix, iy, iz;
        bool operator==(const CellKey &other) const
        {
            return ix == other.ix && iy == other.iy && iz == other.iz;
        }
    };

    struct CellKeyHash
    {
        std::size_t operator()(const CellKey &k) const
        {
            std::size_t h1 = std::hash<int>()(k.ix * 73856093);
            std::size_t h2 = std::hash<int>()(k.iy * 19349663);
            std::size_t h3 = std::hash<int>()(k.iz * 83492791);
            return h1 ^ h2 ^ h3;
        }
    };

    std::unordered_map<CellKey, StdVec<size_t>, CellKeyHash> grid_;

public:
    AcceleratedOpenSurface() {}

    AcceleratedOpenSurface(const std::string &filename,
                           Real scale,
                           const Vecd &fluid_reference,
                           Real max_layer_distance,
                           Real lateral_margin,
                           Real dp)
        : surface_(filename, scale),
          fluid_reference_(fluid_reference),
          max_layer_distance_(max_layer_distance),
          lateral_margin_(lateral_margin)
    {
        expanded_bbox_ = surface_.bbox_;
        for (int k = 0; k < 3; ++k)
        {
            expanded_bbox_.lower[k] -= (max_layer_distance_ + lateral_margin_ + 2.0 * dp);
            expanded_bbox_.upper[k] += (max_layer_distance_ + lateral_margin_ + 2.0 * dp);
        }
        cell_size_ = std::max(2.0 * dp, (surface_.bbox_.upper - surface_.bbox_.lower).norm() / 30.0);
        buildGrid();
    }

    Real totalArea() const { return surface_.area_; }
    const Vecd &areaCenter() const { return surface_.area_center_; }
    const BBox &bbox() const { return surface_.bbox_; }
    Vecd meanInwardNormal() const
    {
        Vecd n = surface_.area_normal_;
        if (n.dot(fluid_reference_ - surface_.area_center_) < 0.0)
            n = -n;
        return safeNormalize(n, Vecd(1.0, 0.0, 0.0));
    }

    bool likelyNearSurface(const Vecd &p) const
    {
        return insideBBox(p, expanded_bbox_, 0.0);
    }

    Query query(const Vecd &position) const
    {
        Query q;
        q.valid = false;
        q.closest_point = Vecd::Zero();
        q.inward_normal = meanInwardNormal();
        q.signed_inward_distance = std::numeric_limits<Real>::max();
        q.squared_distance = std::numeric_limits<Real>::max();
        q.lateral_distance = std::numeric_limits<Real>::max();

        if (!likelyNearSurface(position))
            return q;

        StdVec<size_t> candidates;
        collectCandidates(position, candidates);
        if (candidates.empty())
        {
            // 兜底：只在极少数网格遗漏时全局搜索。
            candidates.reserve(surface_.triangles_.size());
            for (size_t i = 0; i < surface_.triangles_.size(); ++i)
                candidates.push_back(i);
        }

        size_t best_id = 0;
        Vecd best_point = Vecd::Zero();
        Real best_d2 = std::numeric_limits<Real>::max();
        for (size_t id : candidates)
        {
            const auto &tri = surface_.triangles_[id];
            Vecd cp = closestPointOnTriangle(position, tri);
            Real d2 = (position - cp).squaredNorm();
            if (d2 < best_d2)
            {
                best_d2 = d2;
                best_id = id;
                best_point = cp;
            }
        }

        const auto &best_tri = surface_.triangles_[best_id];
        Vecd n = best_tri.normal;
        if (n.dot(fluid_reference_ - best_point) < 0.0)
            n = -n;
        n = safeNormalize(n, meanInwardNormal());

        Real signed_d = n.dot(position - best_point);
        Real lateral2 = std::max(Real(0.0), best_d2 - signed_d * signed_d);
        q.valid = true;
        q.closest_point = best_point;
        q.inward_normal = n;
        q.signed_inward_distance = signed_d;
        q.squared_distance = best_d2;
        q.lateral_distance = std::sqrt(lateral2);
        return q;
    }

    bool inLayer(const Vecd &position, Real d_min, Real d_max) const
    {
        Query q = query(position);
        return q.valid && q.signed_inward_distance >= d_min &&
               q.signed_inward_distance <= d_max &&
               q.lateral_distance <= lateral_margin_;
    }

    const StdVec<Triangle> &triangles() const { return surface_.triangles_; }

private:
    CellKey cellOf(const Vecd &p) const
    {
        CellKey k;
        k.ix = static_cast<int>(std::floor(p[0] / cell_size_));
        k.iy = static_cast<int>(std::floor(p[1] / cell_size_));
        k.iz = static_cast<int>(std::floor(p[2] / cell_size_));
        return k;
    }

    void buildGrid()
    {
        grid_.clear();
        for (size_t i = 0; i < surface_.triangles_.size(); ++i)
        {
            const auto &tri = surface_.triangles_[i];
            BBox tb;
            tb.lower = Vecd(std::min({tri.a[0], tri.b[0], tri.c[0]}),
                            std::min({tri.a[1], tri.b[1], tri.c[1]}),
                            std::min({tri.a[2], tri.b[2], tri.c[2]}));
            tb.upper = Vecd(std::max({tri.a[0], tri.b[0], tri.c[0]}),
                            std::max({tri.a[1], tri.b[1], tri.c[1]}),
                            std::max({tri.a[2], tri.b[2], tri.c[2]}));
            for (int k = 0; k < 3; ++k)
            {
                tb.lower[k] -= max_layer_distance_ + lateral_margin_;
                tb.upper[k] += max_layer_distance_ + lateral_margin_;
            }
            CellKey k0 = cellOf(tb.lower);
            CellKey k1 = cellOf(tb.upper);
            for (int ix = k0.ix; ix <= k1.ix; ++ix)
                for (int iy = k0.iy; iy <= k1.iy; ++iy)
                    for (int iz = k0.iz; iz <= k1.iz; ++iz)
                        grid_[CellKey{ix, iy, iz}].push_back(i);
        }
    }

    void collectCandidates(const Vecd &p, StdVec<size_t> &candidates) const
    {
        candidates.clear();
        CellKey kc = cellOf(p);
        std::set<size_t> unique_ids;
        int r = 1 + static_cast<int>(std::ceil((max_layer_distance_ + lateral_margin_) / cell_size_));
        for (int ix = kc.ix - r; ix <= kc.ix + r; ++ix)
        {
            for (int iy = kc.iy - r; iy <= kc.iy + r; ++iy)
            {
                for (int iz = kc.iz - r; iz <= kc.iz + r; ++iz)
                {
                    auto it = grid_.find(CellKey{ix, iy, iz});
                    if (it == grid_.end())
                        continue;
                    for (size_t id : it->second)
                        unique_ids.insert(id);
                }
            }
        }
        candidates.assign(unique_ids.begin(), unique_ids.end());
    }
};

inline void writeBoxSTL(const std::string &filename, const Vecd &bmin, const Vecd &bmax)
{
    std::ofstream os(filename);
    os << "solid box\n";
    auto vertex = [&](const Vecd &p)
    {
        os << "      vertex " << std::setprecision(12) << p[0] << " " << p[1] << " " << p[2] << "\n";
    };
    auto tri = [&](const Vecd &a, const Vecd &b, const Vecd &c)
    {
        Vecd n = safeNormalize((b - a).cross(c - a), Vecd(1.0, 0.0, 0.0));
        os << "  facet normal " << n[0] << " " << n[1] << " " << n[2] << "\n";
        os << "    outer loop\n";
        vertex(a); vertex(b); vertex(c);
        os << "    endloop\n";
        os << "  endfacet\n";
    };

    Vecd p000(bmin[0], bmin[1], bmin[2]);
    Vecd p001(bmin[0], bmin[1], bmax[2]);
    Vecd p010(bmin[0], bmax[1], bmin[2]);
    Vecd p011(bmin[0], bmax[1], bmax[2]);
    Vecd p100(bmax[0], bmin[1], bmin[2]);
    Vecd p101(bmax[0], bmin[1], bmax[2]);
    Vecd p110(bmax[0], bmax[1], bmin[2]);
    Vecd p111(bmax[0], bmax[1], bmax[2]);

    // x-min
    tri(p000, p011, p001); tri(p000, p010, p011);
    // x-max
    tri(p100, p101, p111); tri(p100, p111, p110);
    // y-min
    tri(p000, p001, p101); tri(p000, p101, p100);
    // y-max
    tri(p010, p110, p111); tri(p010, p111, p011);
    // z-min
    tri(p000, p100, p110); tri(p000, p110, p010);
    // z-max
    tri(p001, p011, p111); tri(p001, p111, p101);
    os << "endsolid box\n";
}

class ClosedSTLInsideTester
{
private:
    STLTriangleSet closed_;
    Vecd directions_[7];

public:
    ClosedSTLInsideTester() {}
    ClosedSTLInsideTester(const std::string &filename, Real scale)
        : closed_(filename, scale)
    {
        directions_[0] = safeNormalize(Vecd(1.0, 0.173, 0.231), Vecd(1.0, 0.0, 0.0));
        directions_[1] = safeNormalize(Vecd(0.217, 1.0, 0.379), Vecd(0.0, 1.0, 0.0));
        directions_[2] = safeNormalize(Vecd(0.331, 0.143, 1.0), Vecd(0.0, 0.0, 1.0));
        directions_[3] = safeNormalize(Vecd(-1.0, 0.257, 0.113), Vecd(-1.0, 0.0, 0.0));
        directions_[4] = safeNormalize(Vecd(0.191, -1.0, 0.271), Vecd(0.0, -1.0, 0.0));
        directions_[5] = safeNormalize(Vecd(0.151, 0.293, -1.0), Vecd(0.0, 0.0, -1.0));
        directions_[6] = safeNormalize(Vecd(1.0, 1.0, 1.0), Vecd(1.0, 0.0, 0.0));
    }

    bool inside(const Vecd &p) const
    {
        int votes_inside = 0;
        for (const auto &dir : directions_)
        {
            int count = countRayIntersections(p, dir);
            if (count % 2 == 1)
                votes_inside++;
        }
        return votes_inside >= 4;
    }

private:
    bool rayTriangle(const Vecd &orig, const Vecd &dir, const Triangle &tri, Real &t) const
    {
        const Real eps = 1.0e-12;
        Vecd e1 = tri.b - tri.a;
        Vecd e2 = tri.c - tri.a;
        Vecd h = dir.cross(e2);
        Real det = e1.dot(h);
        if (std::fabs(det) < eps)
            return false;
        Real inv_det = 1.0 / det;
        Vecd s = orig - tri.a;
        Real u = inv_det * s.dot(h);
        if (u < -eps || u > 1.0 + eps)
            return false;
        Vecd q = s.cross(e1);
        Real v = inv_det * dir.dot(q);
        if (v < -eps || u + v > 1.0 + eps)
            return false;
        t = inv_det * e2.dot(q);
        return t > eps;
    }

    int countRayIntersections(const Vecd &p, const Vecd &dir) const
    {
        StdVec<Real> ts;
        ts.reserve(64);
        for (const auto &tri : closed_.triangles_)
        {
            Real t = 0.0;
            if (rayTriangle(p, dir, tri, t))
                ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        int unique_count = 0;
        Real last = -1.0;
        const Real merge_eps = 1.0e-8;
        for (Real t : ts)
        {
            if (unique_count == 0 || std::fabs(t - last) > merge_eps)
            {
                unique_count++;
                last = t;
            }
        }
        return unique_count;
    }
};

} // namespace geometry_utils

using geometry_utils::BBox;
using geometry_utils::AcceleratedOpenSurface;
using geometry_utils::ClosedSTLInsideTester;
using geometry_utils::STLTriangleSet;

class StlClosedVolumeShape : public ComplexShape
{
public:
    explicit StlClosedVolumeShape(const std::string &shape_name,
                                  const std::string &filename,
                                  Real scale)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(filename, translation, scale);
    }
};

class BoxWallShape : public ComplexShape
{
public:
    BoxWallShape(const std::string &shape_name,
                 const std::string &outer_stl,
                 const std::string &inner_stl,
                 Real scale)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(outer_stl, translation, scale);
        subtract<TriangleMeshShapeSTL>(inner_stl, translation, scale);
    }
};

class DerivedFieldAndTagging
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *p_;
    Real *speed_;
    Real *abs_p_;
    int *region_tag_;
    int *control_layer_tag_;
    int *is_inside_original_;

    BBox original_fluid_bbox_;
    AcceleratedOpenSurface &inlet_surface_;
    AcceleratedOpenSurface &outlet_surface_;
    ClosedSTLInsideTester *inside_tester_;
    bool enable_inside_tester_;
    Real inlet_buffer_thickness_;
    Real inlet_inside_thickness_;
    Real outlet_sample_thickness_;
    Real outlet_support_thickness_;
    Real front_layer_thickness_;
    Real absolute_pressure_offset_;

public:
    DerivedFieldAndTagging(FluidBody &fluid_body,
                           const BBox &original_fluid_bbox,
                           AcceleratedOpenSurface &inlet_surface,
                           AcceleratedOpenSurface &outlet_surface,
                           ClosedSTLInsideTester *inside_tester,
                           bool enable_inside_tester,
                           Real inlet_buffer_thickness,
                           Real inlet_inside_thickness,
                           Real outlet_sample_thickness,
                           Real outlet_support_thickness,
                           Real front_layer_thickness,
                           Real absolute_pressure_offset)
        : particles_(fluid_body.getBaseParticles()),
          original_fluid_bbox_(original_fluid_bbox),
          inlet_surface_(inlet_surface),
          outlet_surface_(outlet_surface),
          inside_tester_(inside_tester),
          enable_inside_tester_(enable_inside_tester),
          inlet_buffer_thickness_(inlet_buffer_thickness),
          inlet_inside_thickness_(inlet_inside_thickness),
          outlet_sample_thickness_(outlet_sample_thickness),
          outlet_support_thickness_(outlet_support_thickness),
          front_layer_thickness_(front_layer_thickness),
          absolute_pressure_offset_(absolute_pressure_offset)
    {
        particles_.registerStateVariable<Real>("Speed");
        particles_.registerStateVariable<Real>("AbsolutePressure");
        particles_.registerStateVariable<int>("RegionTag");
        particles_.registerStateVariable<int>("ControlLayerTag");
        particles_.registerStateVariable<int>("IsInternalParticle");

        pos_ = particles_.ParticlePositions();
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
        p_ = particles_.getVariableDataByName<Real>("Pressure");
        speed_ = particles_.getVariableDataByName<Real>("Speed");
        abs_p_ = particles_.getVariableDataByName<Real>("AbsolutePressure");
        region_tag_ = particles_.getVariableDataByName<int>("RegionTag");
        control_layer_tag_ = particles_.getVariableDataByName<int>("ControlLayerTag");
        is_inside_original_ = particles_.getVariableDataByName<int>("IsInternalParticle");
    }

    void exec()
    {
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            speed_[i] = vel_[i].norm();
            abs_p_[i] = p_[i] + absolute_pressure_offset_;

            bool inside_original = false;
            if (enable_inside_tester_ && inside_tester_ != nullptr)
            {
                inside_original = inside_tester_->inside(pos_[i]);
            }
            else
            {
                inside_original = geometry_utils::insideBBox(pos_[i], original_fluid_bbox_, 0.0);
            }

            is_inside_original_[i] = inside_original ? 1 : 0;
            region_tag_[i] = inside_original ? 1 : 4;
            control_layer_tag_[i] = 0;

            auto q_in = inlet_surface_.query(pos_[i]);
            if (q_in.valid && q_in.lateral_distance <= inlet_buffer_thickness_ &&
                q_in.signed_inward_distance >= -inlet_buffer_thickness_ &&
                q_in.signed_inward_distance <= inlet_inside_thickness_)
            {
                control_layer_tag_[i] = 2;
            }

            auto q_out = outlet_surface_.query(pos_[i]);
            if (q_out.valid && q_out.lateral_distance <= outlet_support_thickness_ &&
                q_out.signed_inward_distance >= -outlet_support_thickness_ &&
                q_out.signed_inward_distance <= outlet_sample_thickness_)
            {
                control_layer_tag_[i] = 3;
            }

            if (std::fabs(pos_[i][0] - original_fluid_bbox_.lower[0]) <= front_layer_thickness_)
            {
                control_layer_tag_[i] = 5;
            }
        }
    }
};

class UniformGaugePressureInitialization
{
private:
    BaseParticles &particles_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real p0_;

public:
    UniformGaugePressureInitialization(FluidBody &fluid_body,
                                       Real rho_ref,
                                       Real c_ref,
                                       Real p0)
        : particles_(fluid_body.getBaseParticles()),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_ref_(rho_ref), c_ref_(c_ref), p0_(p0) {}

    void exec()
    {
        size_t total = particles_.TotalRealParticles();
        Real rho0 = rho_ref_ + p0_ / (c_ref_ * c_ref_);
        for (size_t i = 0; i < total; ++i)
        {
            rho_[i] = rho0;
            p_[i] = p0_;
        }
    }
};

class InletVelocityOrMassFlowLayer
{
private:
    BaseParticles &particles_;
    AcceleratedOpenSurface &inlet_surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real p0_;
    Real target_speed_;
    Real buffer_thickness_;
    Real inside_control_thickness_;
    Real ramp_time_;
    Real relaxation_rate_;
    Real *physical_time_;

public:
    InletVelocityOrMassFlowLayer(FluidBody &fluid_body,
                                 AcceleratedOpenSurface &inlet_surface,
                                 Real rho_ref,
                                 Real c_ref,
                                 Real p0,
                                 Real target_speed,
                                 Real buffer_thickness,
                                 Real inside_control_thickness,
                                 Real ramp_time,
                                 Real relaxation_rate)
        : particles_(fluid_body.getBaseParticles()),
          inlet_surface_(inlet_surface),
          rho_ref_(rho_ref), c_ref_(c_ref), p0_(p0), target_speed_(target_speed),
          buffer_thickness_(buffer_thickness), inside_control_thickness_(inside_control_thickness),
          ramp_time_(ramp_time), relaxation_rate_(relaxation_rate),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime"))
    {
        pos_ = particles_.ParticlePositions();
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
        rho_ = particles_.getVariableDataByName<Real>("Density");
        p_ = particles_.getVariableDataByName<Real>("Pressure");
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        if (ramp_time_ <= TinyReal || t >= ramp_time_)
            return target_speed_;
        return 0.5 * target_speed_ * (1.0 - std::cos(Pi * t / ramp_time_));
    }

    void exec(Real dt)
    {
        Real speed = currentSpeed();
        Real alpha = 1.0;
        if (dt > TinyReal)
            alpha = geometry_utils::clampReal(1.0 - std::exp(-relaxation_rate_ * dt), 0.0, 1.0);
        Real rho0 = rho_ref_ + p0_ / (c_ref_ * c_ref_);

        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            auto q = inlet_surface_.query(pos_[i]);
            if (!q.valid)
                continue;
            if (q.lateral_distance > buffer_thickness_)
                continue;
            if (q.signed_inward_distance < -buffer_thickness_ ||
                q.signed_inward_distance > inside_control_thickness_)
                continue;

            Vecd target_v = speed * q.inward_normal;
            vel_[i] = (1.0 - alpha) * vel_[i] + alpha * target_v;

            // 外侧 reservoir 粒子维持入口参考状态，避免旧出口扰动带入入口。
            if (q.signed_inward_distance < 0.0)
            {
                p_[i] = p0_;
                rho_[i] = rho0;
            }
        }
    }
};

class OutletFreePressureLayer
{
private:
    BaseParticles &particles_;
    AcceleratedOpenSurface &outlet_surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real sample_thickness_;
    Real support_thickness_;
    Real sampled_p_ = 0.0;
    Real sampled_rho_ = 0.0;
    size_t sample_count_ = 0;

public:
    OutletFreePressureLayer(FluidBody &fluid_body,
                            AcceleratedOpenSurface &outlet_surface,
                            Real rho_ref,
                            Real c_ref,
                            Real sample_thickness,
                            Real support_thickness)
        : particles_(fluid_body.getBaseParticles()),
          outlet_surface_(outlet_surface), rho_ref_(rho_ref), c_ref_(c_ref),
          sample_thickness_(sample_thickness), support_thickness_(support_thickness)
    {
        pos_ = particles_.ParticlePositions();
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
        rho_ = particles_.getVariableDataByName<Real>("Density");
        p_ = particles_.getVariableDataByName<Real>("Pressure");
        sampled_p_ = 0.0;
        sampled_rho_ = rho_ref_;
    }

    void sampleInnerState()
    {
        Real sum_p = 0.0;
        Real sum_rho = 0.0;
        sample_count_ = 0;
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            auto q = outlet_surface_.query(pos_[i]);
            if (!q.valid)
                continue;
            if (q.lateral_distance > support_thickness_)
                continue;
            if (q.signed_inward_distance >= 0.0 && q.signed_inward_distance <= sample_thickness_)
            {
                sum_p += p_[i];
                sum_rho += rho_[i];
                sample_count_++;
            }
        }
        if (sample_count_ > 0)
        {
            sampled_p_ = sum_p / Real(sample_count_);
            sampled_rho_ = sum_rho / Real(sample_count_);
        }
        else
        {
            sampled_p_ = 0.0;
            sampled_rho_ = rho_ref_;
        }
        sampled_rho_ = std::max(sampled_rho_, Real(0.1) * rho_ref_);
    }

    void applyOuterSupport()
    {
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            auto q = outlet_surface_.query(pos_[i]);
            if (!q.valid)
                continue;
            if (q.lateral_distance > support_thickness_)
                continue;
            if (q.signed_inward_distance < 0.0 && q.signed_inward_distance >= -support_thickness_)
            {
                p_[i] = sampled_p_;
                rho_[i] = sampled_rho_;
                // 自由出口：不强制速度，只弱抑制明显回流。
                Vecd outward = -q.inward_normal;
                Real u_out = vel_[i].dot(outward);
                if (u_out < 0.0)
                    vel_[i] -= Real(0.25) * u_out * outward;
            }
        }
    }

    Real sampledPressure() const { return sampled_p_; }
    Real sampledDensity() const { return sampled_rho_; }
    size_t sampleCount() const { return sample_count_; }
};

class OutletToInletRecycler
{
public:
    struct Slot
    {
        Vecd pos;
        Vecd normal;
    };

private:
    BaseParticles &particles_;
    AcceleratedOpenSurface &inlet_surface_;
    AcceleratedOpenSurface &outlet_surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real p0_;
    Real target_speed_;
    Real recycle_distance_;
    Real recycle_min_outward_speed_;
    Real occupancy_radius_;
    int max_slot_trials_;
    size_t max_recycled_per_outer_step_;
    StdVec<Slot> slots_;
    size_t slot_cursor_ = 0;
    size_t recycled_total_ = 0;
    size_t recycled_last_ = 0;
    size_t skipped_speed_last_ = 0;
    size_t skipped_occupied_last_ = 0;

public:
    OutletToInletRecycler(FluidBody &fluid_body,
                          AcceleratedOpenSurface &inlet_surface,
                          AcceleratedOpenSurface &outlet_surface,
                          Real rho_ref,
                          Real c_ref,
                          Real p0,
                          Real target_speed,
                          Real dp,
                          Real slot_depth_min,
                          Real slot_depth_max,
                          Real recycle_distance,
                          Real recycle_min_outward_speed,
                          Real occupancy_radius,
                          int max_slot_trials,
                          size_t max_recycled_per_outer_step)
        : particles_(fluid_body.getBaseParticles()), inlet_surface_(inlet_surface), outlet_surface_(outlet_surface),
          rho_ref_(rho_ref), c_ref_(c_ref), p0_(p0), target_speed_(target_speed),
          recycle_distance_(recycle_distance), recycle_min_outward_speed_(recycle_min_outward_speed),
          occupancy_radius_(occupancy_radius), max_slot_trials_(max_slot_trials),
          max_recycled_per_outer_step_(max_recycled_per_outer_step)
    {
        pos_ = particles_.ParticlePositions();
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
        rho_ = particles_.getVariableDataByName<Real>("Density");
        p_ = particles_.getVariableDataByName<Real>("Pressure");
        buildSlotsFromInletTriangles(dp, slot_depth_min, slot_depth_max);
    }

    void buildSlotsFromInletTriangles(Real dp, Real depth_min, Real depth_max)
    {
        slots_.clear();
        const auto &tris = inlet_surface_.triangles();
        for (const auto &tri : tris)
        {
            Vecd n = tri.normal;
            Vecd center = (tri.a + tri.b + tri.c) / 3.0;
            if (n.dot(inlet_surface_.meanInwardNormal()) < 0.0)
                n = -n;
            n = geometry_utils::safeNormalize(n, inlet_surface_.meanInwardNormal());

            Vecd e1 = tri.b - tri.a;
            Vecd e2 = tri.c - tri.a;
            Real l1 = e1.norm();
            Real l2 = e2.norm();
            int nu = std::max(1, static_cast<int>(std::ceil(l1 / dp)));
            int nv = std::max(1, static_cast<int>(std::ceil(l2 / dp)));

            for (int iu = 0; iu <= nu; ++iu)
            {
                for (int iv = 0; iv <= nv; ++iv)
                {
                    Real u = (Real(iu) + 0.5) / Real(nu + 1);
                    Real v = (Real(iv) + 0.5) / Real(nv + 1);
                    if (u + v >= 0.95)
                        continue;
                    Vecd base = tri.a + u * e1 + v * e2;
                    for (Real depth = depth_min; depth <= depth_max + TinyReal; depth += dp)
                    {
                        Slot s;
                        s.normal = n;
                        s.pos = base - depth * n;
                        slots_.push_back(s);
                    }
                }
            }
        }
        if (slots_.empty())
            throw std::runtime_error("No inlet recycle slots generated. Check inlet.stl and dp.");
        std::cout << "[Recycler] inlet slots = " << slots_.size() << std::endl;
    }

    void exec()
    {
        recycled_last_ = 0;
        skipped_speed_last_ = 0;
        skipped_occupied_last_ = 0;
        Real rho0 = rho_ref_ + p0_ / (c_ref_ * c_ref_);
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            if (recycled_last_ >= max_recycled_per_outer_step_)
                break;
            auto q = outlet_surface_.query(pos_[i]);
            if (!q.valid)
                continue;
            if (q.lateral_distance > recycle_distance_)
                continue;
            if (q.signed_inward_distance > -recycle_distance_)
                continue;

            Vecd outward = -q.inward_normal;
            Real outward_speed = vel_[i].dot(outward);
            if (outward_speed < recycle_min_outward_speed_)
            {
                skipped_speed_last_++;
                continue;
            }

            Slot slot;
            if (!findClearSlot(slot, i, total))
            {
                skipped_occupied_last_++;
                continue;
            }

            pos_[i] = slot.pos;
            vel_[i] = CaseParam::recycled_initial_speed_ratio * target_speed_ * slot.normal;
            p_[i] = p0_;
            rho_[i] = rho0;
            recycled_last_++;
            recycled_total_++;
        }
    }

    size_t recycledLast() const { return recycled_last_; }
    size_t recycledTotal() const { return recycled_total_; }
    size_t skippedSpeedLast() const { return skipped_speed_last_; }
    size_t skippedOccupiedLast() const { return skipped_occupied_last_; }

private:
    bool findClearSlot(Slot &slot, size_t moving_id, size_t total_particles)
    {
        if (slots_.empty())
            return false;
        Real occ2 = occupancy_radius_ * occupancy_radius_;
        for (int trial = 0; trial < max_slot_trials_; ++trial)
        {
            const Slot &candidate = slots_[slot_cursor_ % slots_.size()];
            slot_cursor_++;
            bool occupied = false;
            for (size_t j = 0; j < total_particles; ++j)
            {
                if (j == moving_id)
                    continue;
                if ((pos_[j] - candidate.pos).squaredNorm() < occ2)
                {
                    occupied = true;
                    break;
                }
            }
            if (!occupied)
            {
                slot = candidate;
                return true;
            }
        }
        return false;
    }
};

class VelocityLimiter
{
private:
    BaseParticles &particles_;
    Vecd *vel_;
    Real vmax_;
    size_t limited_last_ = 0;

public:
    VelocityLimiter(FluidBody &fluid_body, Real vmax)
        : particles_(fluid_body.getBaseParticles()), vmax_(vmax)
    {
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
    }

    void exec()
    {
        limited_last_ = 0;
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            Real v = vel_[i].norm();
            if (v > vmax_ && v > TinyReal)
            {
                vel_[i] *= vmax_ / v;
                limited_last_++;
            }
        }
    }
    size_t limitedLast() const { return limited_last_; }
};

class BoxPositionLimiter
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    BBox box_;
    Real margin_;

public:
    BoxPositionLimiter(FluidBody &fluid_body, const BBox &box, Real margin)
        : particles_(fluid_body.getBaseParticles()), box_(box), margin_(margin)
    {
        pos_ = particles_.ParticlePositions();
        vel_ = particles_.getVariableDataByName<Vecd>("Velocity");
    }

    void exec()
    {
        size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            for (int k = 0; k < 3; ++k)
            {
                Real lo = box_.lower[k] + margin_;
                Real hi = box_.upper[k] - margin_;
                if (pos_[i][k] < lo)
                {
                    pos_[i][k] = lo;
                    if (vel_[i][k] < 0.0)
                        vel_[i][k] = 0.0;
                }
                if (pos_[i][k] > hi)
                {
                    pos_[i][k] = hi;
                    if (vel_[i][k] > 0.0)
                        vel_[i][k] = 0.0;
                }
            }
        }
    }
};

int main(int ac, char *av[])
{
    using Kernel = float;
    using Index = int;

    SPH_Parameters<Kernel, Index> parameters("../input/sph_parameter.in");

    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string inlet_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;
    const Real length_scale = parameters.lengthScale;
    const Real parameter_margin = Real(parameters.margin);

    STLTriangleSet fluid_triangles(fluid_stl, length_scale);
    STLTriangleSet inlet_triangles_for_bbox(inlet_stl, length_scale);
    STLTriangleSet outlet_triangles_for_bbox(outlet_stl, length_scale);

    BBox fluid_bbox = fluid_triangles.bbox_;
    BBox all_input_bbox = geometry_utils::uniteBBox(geometry_utils::uniteBBox(fluid_bbox, inlet_triangles_for_bbox.bbox_),
                                                    outlet_triangles_for_bbox.bbox_);

    Real base_diag = (fluid_bbox.upper - fluid_bbox.lower).norm();
    Real dp = base_diag / CaseParam::reference_resolution_divisor;
    Real margin = std::max(parameter_margin, 4.0 * dp);

    Real inlet_max_layer = (CaseParam::inlet_buffer_layers + 2.0) * dp;
    Real outlet_max_layer = (CaseParam::outlet_recycle_start_layers + 3.0) * dp;

    Vecd fluid_reference = 0.5 * (fluid_bbox.lower + fluid_bbox.upper);
    AcceleratedOpenSurface inlet_surface(inlet_stl, length_scale, fluid_reference,
                                          inlet_max_layer, 2.0 * dp, dp);
    AcceleratedOpenSurface outlet_surface(outlet_stl, length_scale, fluid_reference,
                                           outlet_max_layer, 2.0 * dp, dp);

    Real inlet_area = inlet_surface.totalArea();
    if (inlet_area <= TinyReal)
    {
        std::cerr << "[Error] inlet area <= 0" << std::endl;
        return 1;
    }

    Real target_mdot = CaseParam::inlet_mass_flow_rate;
    if (target_mdot <= TinyReal)
        target_mdot = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;
    Real inlet_mean_speed = target_mdot / (CaseParam::rho_f * inlet_area);
    Real c_f = std::max(CaseParam::sound_speed_ratio * inlet_mean_speed, CaseParam::minimum_sound_speed);
    Real advection_reference_velocity = std::max(inlet_mean_speed, CaseParam::reference_velocity_for_dt);

    Real inlet_buffer_thickness = CaseParam::inlet_buffer_layers * dp;
    Real inlet_inside_control_thickness = CaseParam::inlet_inside_control_layers * dp;
    Real outlet_sample_thickness = CaseParam::outlet_inner_sample_layers * dp;
    Real outlet_support_thickness = CaseParam::outlet_outer_support_layers * dp;
    Real recycle_distance = CaseParam::outlet_recycle_start_layers * dp;

    // 扩展为更大的全流体计算 box。
    BBox fluid_box;
    fluid_box.lower = all_input_bbox.lower;
    fluid_box.upper = all_input_bbox.upper;

    fluid_box.lower[0] = fluid_bbox.lower[0]; // 前端固定为 fluid.stl 的 x-min
    fluid_box.upper[0] = std::max(fluid_box.upper[0], fluid_bbox.upper[0] + CaseParam::box_expand_xmax_layers * dp);
    fluid_box.lower[1] -= CaseParam::box_expand_yz_layers * dp;
    fluid_box.upper[1] += CaseParam::box_expand_yz_layers * dp;
    fluid_box.lower[2] -= CaseParam::box_expand_yz_layers * dp;
    fluid_box.upper[2] += CaseParam::box_expand_yz_layers * dp;

    // 确保 inlet/outlet buffer 也在 box 内。
    Vecd n_in = inlet_surface.meanInwardNormal();
    Vecd n_out = outlet_surface.meanInwardNormal();
    Vecd inlet_center = inlet_surface.areaCenter();
    Vecd outlet_center = outlet_surface.areaCenter();
    Vecd inlet_outside = inlet_center - (CaseParam::inlet_recycle_slot_end_layers + 3.0) * dp * n_in;
    Vecd outlet_far = outlet_center - (CaseParam::outlet_recycle_start_layers + 3.0) * dp * n_out;
    for (int k = 0; k < 3; ++k)
    {
        fluid_box.lower[k] = std::min(fluid_box.lower[k], std::min(inlet_outside[k], outlet_far[k]) - margin);
        fluid_box.upper[k] = std::max(fluid_box.upper[k], std::max(inlet_outside[k], outlet_far[k]) + margin);
    }
    fluid_box.lower[0] = fluid_bbox.lower[0]; // 再次保证前端不向前扩展

    BBox system_bbox = fluid_box;
    for (int k = 0; k < 3; ++k)
    {
        system_bbox.lower[k] -= margin;
        system_bbox.upper[k] += margin;
    }

    const std::string tmp_fluid_box_stl = "./expanded_fluid_box_runtime.stl";
    const std::string tmp_inner_box_stl = "./expanded_wall_inner_runtime.stl";
    const std::string tmp_outer_box_stl = "./expanded_wall_outer_runtime.stl";
    geometry_utils::writeBoxSTL(tmp_fluid_box_stl, fluid_box.lower, fluid_box.upper);
    geometry_utils::writeBoxSTL(tmp_inner_box_stl, fluid_box.lower, fluid_box.upper);
    BBox outer_wall_box = fluid_box;
    for (int k = 0; k < 3; ++k)
    {
        outer_wall_box.lower[k] -= 4.0 * dp;
        outer_wall_box.upper[k] += 4.0 * dp;
    }
    geometry_utils::writeBoxSTL(tmp_outer_box_stl, outer_wall_box.lower, outer_wall_box.upper);

    std::cout << std::fixed << std::setprecision(9)
              << "[Geometry] dp = " << dp << std::endl
              << "[Geometry] fluid_box.lower = (" << fluid_box.lower[0] << ", " << fluid_box.lower[1] << ", " << fluid_box.lower[2] << ")" << std::endl
              << "[Geometry] fluid_box.upper = (" << fluid_box.upper[0] << ", " << fluid_box.upper[1] << ", " << fluid_box.upper[2] << ")" << std::endl
              << "[Inlet] area = " << inlet_area << std::endl
              << "[Inlet] target_mdot = " << target_mdot << std::endl
              << "[Inlet] mean_normal_speed = " << inlet_mean_speed << std::endl
              << "[Inlet] buffer_thickness = " << inlet_buffer_thickness << std::endl
              << "[Outlet] sample_thickness = " << outlet_sample_thickness << std::endl
              << "[Outlet] support_thickness = " << outlet_support_thickness << std::endl
              << "[Outlet] recycle_distance = " << recycle_distance << std::endl
              << "[Fluid] rho = " << CaseParam::rho_f << ", c = " << c_f << ", mu = " << CaseParam::mu_f << std::endl
              << "[Pressure] gauge_initial = " << CaseParam::gauge_initial_pressure
              << ", absolute_offset = " << CaseParam::absolute_pressure_offset << std::endl;

    SPHSystem system(BoundingBoxd(system_bbox.lower, system_bbox.upper), dp);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("ExpandedBoxFluidShape", tmp_fluid_box_stl, 1.0);
    auto wall_shape = makeShared<BoxWallShape>("AutoBoxWallShape", tmp_outer_box_stl, tmp_inner_box_stl, 1.0);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    fluid_body.generateParticles<BaseParticles, Lattice>();

    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    InnerRelation fluid_inner(fluid_body);
    ContactRelation fluid_wall_contact(fluid_body, {&wall_body});
    ComplexRelation fluid_complex(fluid_inner, fluid_wall_contact);

    SimpleDynamics<NormalDirectionFromBodyShape> wall_normal_direction(wall_body);

    Dynamics1Level<fluid_dynamics::Integration1stHalfWithWallRiemann>
        pressure_relaxation(fluid_inner, fluid_wall_contact);
    Dynamics1Level<fluid_dynamics::Integration2ndHalfWithWallNoRiemann>
        density_relaxation(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::DensitySummationComplex>
        update_density_by_summation(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::ViscousForceWithWall>
        viscous_force(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::TransportVelocityCorrectionComplex<AllParticles>>
        transport_velocity_correction(fluid_inner, fluid_wall_contact);

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep>
        get_fluid_advection_time_step_size(fluid_body, advection_reference_velocity);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    ParticleSorting particle_sorting(fluid_body);

    UniformGaugePressureInitialization initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::gauge_initial_pressure);
    InletVelocityOrMassFlowLayer inlet_condition(fluid_body, inlet_surface,
                                                 CaseParam::rho_f, c_f,
                                                 CaseParam::gauge_initial_pressure,
                                                 inlet_mean_speed,
                                                 inlet_buffer_thickness,
                                                 inlet_inside_control_thickness,
                                                 CaseParam::inlet_ramp_time,
                                                 CaseParam::inlet_relaxation_rate);
    OutletFreePressureLayer outlet_condition(fluid_body, outlet_surface,
                                             CaseParam::rho_f, c_f,
                                             outlet_sample_thickness,
                                             outlet_support_thickness);

    Real slot_depth_min = CaseParam::inlet_recycle_slot_start_layers * dp;
    Real slot_depth_max = CaseParam::inlet_recycle_slot_end_layers * dp;
    Real recycle_min_speed = CaseParam::recycle_min_outward_speed_ratio * std::max(inlet_mean_speed, Real(1.0));
    OutletToInletRecycler recycler(fluid_body, inlet_surface, outlet_surface,
                                   CaseParam::rho_f, c_f,
                                   CaseParam::gauge_initial_pressure,
                                   inlet_mean_speed, dp,
                                   slot_depth_min, slot_depth_max,
                                   recycle_distance, recycle_min_speed,
                                   CaseParam::slot_occupancy_radius_ratio * dp,
                                   CaseParam::max_slot_trials,
                                   CaseParam::max_recycled_per_outer_step);

    VelocityLimiter velocity_limiter(fluid_body, CaseParam::max_velocity_limit);
    BoxPositionLimiter box_limiter(fluid_body, fluid_box, 0.5 * dp);

    ClosedSTLInsideTester inside_tester(fluid_stl, length_scale);
    DerivedFieldAndTagging derived_and_tagging(fluid_body, fluid_bbox,
                                               inlet_surface, outlet_surface,
                                               CaseParam::enable_original_fluid_inside_tag ? &inside_tester : nullptr,
                                               CaseParam::enable_original_fluid_inside_tag,
                                               inlet_buffer_thickness,
                                               inlet_inside_control_thickness,
                                               outlet_sample_thickness,
                                               outlet_support_thickness,
                                               2.0 * dp,
                                               CaseParam::absolute_pressure_offset);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "AbsolutePressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    write_result.addToWrite<Real>(fluid_body, "Speed");
    write_result.addToWrite<int>(fluid_body, "RegionTag");
    write_result.addToWrite<int>(fluid_body, "ControlLayerTag");
    write_result.addToWrite<int>(fluid_body, "IsInternalParticle");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();
    initialize_pressure.exec();
    outlet_condition.sampleInnerState();
    outlet_condition.applyOuterSupport();
    derived_and_tagging.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;
    size_t output_index = 0;
    write_result.writeToFile(output_index);

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;
        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = SMIN(dt_to_output, dt_to_end);
            Real Dt = SMIN(get_fluid_advection_time_step_size.exec(), Dt_limit);
            if (!std::isfinite(Dt) || Dt <= TinyReal)
            {
                std::cerr << "[Error] Invalid Dt = " << Dt
                          << ", physical_time = " << physical_time
                          << ", Dt_limit = " << Dt_limit << std::endl;
                return 2;
            }

            outlet_condition.sampleInnerState();
            outlet_condition.applyOuterSupport();
            inlet_condition.exec(Dt);

            update_density_by_summation.exec();
            outlet_condition.applyOuterSupport();
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;
            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);
                if (!std::isfinite(dt) || dt <= TinyReal)
                {
                    std::cerr << "[Error] Invalid acoustic dt = " << dt
                              << ", physical_time = " << physical_time
                              << ", Dt = " << Dt
                              << ", relaxation_time = " << relaxation_time << std::endl;
                    return 3;
                }

                inlet_condition.exec(dt);
                outlet_condition.applyOuterSupport();
                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);
                inlet_condition.exec(dt);
                outlet_condition.applyOuterSupport();

                if (CaseParam::enable_velocity_limiter)
                    velocity_limiter.exec();
                if (CaseParam::enable_box_position_clamp)
                    box_limiter.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            recycler.exec();
            if (CaseParam::enable_velocity_limiter)
                velocity_limiter.exec();
            if (CaseParam::enable_box_position_clamp)
                box_limiter.exec();

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::sorting_interval == 0 && number_of_iterations != 0)
                particle_sorting.exec();

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << ", p_out_sample=" << outlet_condition.sampledPressure()
                          << ", outlet_sample_count=" << outlet_condition.sampleCount()
                          << ", recycled_last=" << recycler.recycledLast()
                          << ", recycled_total=" << recycler.recycledTotal()
                          << ", skipped_speed=" << recycler.skippedSpeedLast()
                          << ", skipped_occupied=" << recycler.skippedOccupiedLast();
                if (CaseParam::enable_velocity_limiter)
                    std::cout << ", limited=" << velocity_limiter.limitedLast();
                std::cout << std::endl;
            }

            number_of_iterations++;
        }

        derived_and_tagging.exec();
        ++output_index;
        write_result.writeToFile(output_index);
    }

    return 0;
}
