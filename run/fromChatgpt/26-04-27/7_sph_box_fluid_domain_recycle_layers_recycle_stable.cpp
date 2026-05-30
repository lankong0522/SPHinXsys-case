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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace SPH;

//==============================================================================
// 说明：
// 1) 本算例仍读取 fluid.stl / inlet.stl / outlet.stl，但不再用 fluid.stl 的真实封闭几何生成流体；
//    而是根据三者的包围盒自动生成一个更大的 axis-aligned box，box 内全部生成流体粒子。
// 2) 程序自动生成一个外部 wall-shell STL，用于把流体限制在 box 内。
// 3) inlet.stl / outlet.stl 只在初始化时拟合为等效平面：后续不再逐粒子遍历三角形。
// 4) 输出 RegionTag 和 IsInternalParticle，方便在 ParaView 里筛选：
//      IsInternalParticle = 1：在原始 fluid.stl 真实封闭几何内；0：在扩展 box / reservoir 区域。
//      RegionTag = 1：原始 fluid.stl 几何内部；4：扩展 box 外部流体。
//      ControlLayerTag = 0：非控制层；2：入口质量流入控制层；3：出口自由压力层；5：前端 x-min 近壁层。
//==============================================================================

namespace CaseParam
{
    // 固体发动机燃烧室热燃气近似参数，可按工况调整。
    Real rho_f = 5.5;                  // kg/m^3
    Real fallback_mean_normal_speed = 1.0;   // m/s，低速验证入口速度
    Real inlet_mass_flow_rate = 0.0;         // >0 时按质量流量反算平均法向速度

    // 重要：WeaklyCompressibleFluid 中的 Pressure 建议作为“表压/扰动压力”使用。
    // 若要表示 5 MPa 燃烧室绝对压力，请在后处理里加 chamber_absolute_pressure_offset，
    // 不要把 5e6 Pa 直接作为 WCSPH 初始表压，否则低速 c_f 下会导致 rho = rho0 + p/c^2 极大。
    Real initial_pressure = 0.0;             // Pa，表压/扰动压力，低速验证建议为 0
    Real chamber_absolute_pressure_offset = 5.0e6; // Pa，仅作为物理背景绝对压力参考，不参与 EOS

    Real mu_f = 1.2e-4;                      // Pa*s
    Real sound_speed_ratio = 10.0;           // c = max(ratio*U, minimum_sound_speed)
    Real minimum_sound_speed = 800.0;        // m/s，热燃气物理声速量级；低速入口时不能让 c_f 降到 10 m/s
    Real reference_velocity_for_dt = 10.0;   // m/s，Advection 时间步参考速度下限，避免低速工况下 Dt 估计过大

    Real inlet_ramp_time = 2.0e-3;
    Real end_time = 5.0e-2;
    Real output_interval = 2.0e-3;

    // 分辨率：dp = 原始 fluid.stl 包围盒对角线 / reference_resolution_divisor。
    // 若包围盒粒子数过多，先调小到 70~90；若结果太粗，再调到 100~130。
    Real reference_resolution_divisor = 100.0;

    // 扩展层数，均以 dp 为单位。
    Real general_box_margin_layers = 3.0;
    Real inlet_extension_layers = 8.0;         // 入口外侧质量流入控制/粒子池厚度
    Real inlet_inner_control_layers = 2.0;     // 入口面内侧额外强制速度层
    Real inlet_lateral_margin_layers = 3.0;

    Real outlet_support_layers = 6.0;          // 出口外侧自由压力支撑层厚度
    Real outlet_inner_sample_layers = 3.0;     // 出口内侧压力采样层厚度
    Real outlet_recycle_layers = 8.0;          // 出口外侧超过该距离后，粒子重定位到入口 reservoir
    Real outlet_lateral_margin_layers = 3.0;

    int inlet_reservoir_slot_layers = 6;       // 入口外侧回收槽位层数
    Real inlet_slot_jitter_ratio = 0.05;       // 槽位切向微扰比例，避免粒子轨迹完全重复
    bool enable_particle_recycle = true;       // 开启出口到入口的粒子回收
    Real recycle_min_outward_speed_ratio = 0.05; // 只有真正向出口外流动的粒子才回收，避免初始出口延长区粒子被误回收
    Real recycle_slot_clearance_ratio = 0.65;    // 回收到入口槽位前的最小空位距离，防止粒子重叠
    int recycle_max_slot_trials = 64;            // 每个回收粒子最多尝试的入口槽位数
    Real recycle_start_time = 0.0;               // 可设为若干 ramp_time，延迟启动回收；默认靠速度判据控制

    bool enable_velocity_limiter = true;       // 验证版安全阀，防止异常粒子使 dt 退化到 1e-24
    Real max_velocity_limit = 20.0;            // m/s；低速验证时限制非物理尖峰，正式结果可关闭
    bool enable_box_position_clamp = false;    // 默认关闭位置硬截断，避免人为速度/压力尖峰

    Real wall_thickness_layers = 3.0;          // 自动 box 壁面厚度
    Real box_confinement_epsilon_layers = 0.25;

    int sorting_interval = 100;
    int screen_output_interval = 20;
}

//==============================================================================
// 基础几何工具
//==============================================================================

template <class Kernel, class Index>
static inline std::pair<Vec3d, Vec3d>
scaledBoundingBox(const SurfaceMesh<Kernel, Index> &mesh, Real scale)
{
    auto bbox = mesh.boundingBox();
    Vec3d bmin(Real(bbox.first.x()), Real(bbox.first.y()), Real(bbox.first.z()));
    Vec3d bmax(Real(bbox.second.x()), Real(bbox.second.y()), Real(bbox.second.z()));
    bmin *= scale;
    bmax *= scale;
    return {bmin, bmax};
}

static inline Vecd safeNormalize(const Vecd &v, const Vecd &fallback = Vecd(1.0, 0.0, 0.0))
{
    Real n = v.norm();
    return (n > TinyReal) ? v / n : fallback;
}

static inline Vecd componentMin(const Vecd &a, const Vecd &b)
{
    Vecd c;
    for (int k = 0; k < Dimensions; ++k) c[k] = std::min(a[k], b[k]);
    return c;
}

static inline Vecd componentMax(const Vecd &a, const Vecd &b)
{
    Vecd c;
    for (int k = 0; k < Dimensions; ++k) c[k] = std::max(a[k], b[k]);
    return c;
}

static inline bool insideBox(const Vecd &p, const Vecd &bmin, const Vecd &bmax)
{
    for (int k = 0; k < Dimensions; ++k)
    {
        if (p[k] < bmin[k] || p[k] > bmax[k]) return false;
    }
    return true;
}


//==============================================================================
// 原始 fluid.stl 的真实封闭体判定：用于 ParaView 分类显示真实输入几何，而不是 bbox。
// 注意：该类只用于输出标记，不参与入口/出口边界；因此不会再次成为主计算瓶颈。
//==============================================================================

class ClosedSTLVolumeIndicator
{
public:
    struct Triangle
    {
        Vecd a, b, c;
    };

private:
    std::vector<Triangle> triangles_;
    Vecd bmin_, bmax_;
    Real scale_;
    Real bbox_diag_;
    std::array<Vecd, 7> ray_dirs_;

public:
    ClosedSTLVolumeIndicator(const std::string &filename, Real scale)
        : scale_(scale), bbox_diag_(1.0)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok) ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
            throw std::runtime_error("Failed to load original closed fluid STL for tagging: " + filename);

        bmin_ = std::numeric_limits<Real>::max() * Vecd::Ones();
        bmax_ = -std::numeric_limits<Real>::max() * Vecd::Ones();
        for (const auto &tri : triangles_)
        {
            const Vecd verts[3] = {tri.a, tri.b, tri.c};
            for (const auto &x : verts)
            {
                for (int k = 0; k < Dimensions; ++k)
                {
                    bmin_[k] = std::min(bmin_[k], x[k]);
                    bmax_[k] = std::max(bmax_[k], x[k]);
                }
            }
        }
        bbox_diag_ = std::max((bmax_ - bmin_).norm(), Real(1.0));
        Real eps = bbox_diag_ * Real(1.0e-9);
        bmin_ -= eps * Vecd::Ones();
        bmax_ += eps * Vecd::Ones();

        // 多方向射线 + 交点去重。单一射线容易在三角片共享边/顶点处出现奇偶计数错误，
        // 导致 ParaView 中 Threshold 后的原始流体形状被切碎或局部缺失。
        ray_dirs_ = {
            safeNormalize(Vecd( 1.000,  0.137,  0.271)),
            safeNormalize(Vecd( 0.213,  1.000,  0.517)),
            safeNormalize(Vecd( 0.347,  0.719,  1.000)),
            safeNormalize(Vecd(-0.631,  0.229,  1.000)),
            safeNormalize(Vecd( 0.411, -0.823,  1.000)),
            safeNormalize(Vecd( 1.000, -0.379,  0.613)),
            safeNormalize(Vecd(-0.257,  1.000, -0.541))
        };

        std::cout << "[OriginalFluidIndicator] triangles=" << triangles_.size()
                  << ", bbox_min=(" << bmin_[0] << ", " << bmin_[1] << ", " << bmin_[2] << ")"
                  << ", bbox_max=(" << bmax_[0] << ", " << bmax_[1] << ", " << bmax_[2] << ")"
                  << ", robust_rays=" << ray_dirs_.size() << std::endl;
    }

    bool contains(const Vecd &p) const
    {
        if (!insideBox(p, bmin_, bmax_)) return false;

        int inside_votes = 0;
        int valid_votes = 0;
        for (const Vecd &dir : ray_dirs_)
        {
            bool ok = false;
            bool inside = containsByOneRay(p, dir, ok);
            if (!ok) continue;
            ++valid_votes;
            if (inside) ++inside_votes;
        }

        if (valid_votes == 0) return false;
        return inside_votes * 2 >= valid_votes;
    }

private:
    bool containsByOneRay(const Vecd &p, const Vecd &dir, bool &ok) const
    {
        std::vector<Real> ts;
        ts.reserve(64);
        for (const auto &tri : triangles_)
        {
            Real t = 0.0;
            if (rayTriangleIntersection(p, dir, tri, t))
                ts.push_back(t);
        }

        ok = true;
        if (ts.empty()) return false;

        std::sort(ts.begin(), ts.end());
        const Real merge_tol = bbox_diag_ * Real(1.0e-8);
        int unique_count = 0;
        Real last_t = -std::numeric_limits<Real>::max();
        for (Real t : ts)
        {
            if (unique_count == 0 || std::fabs(t - last_t) > merge_tol)
            {
                ++unique_count;
                last_t = t;
            }
        }
        return (unique_count % 2) == 1;
    }

    static bool rayTriangleIntersection(const Vecd &orig, const Vecd &dir, const Triangle &tri, Real &t)
    {
        const Real eps = Real(1.0e-12);
        Vecd edge1 = tri.b - tri.a;
        Vecd edge2 = tri.c - tri.a;
        Vecd h = dir.cross(edge2);
        Real a = edge1.dot(h);
        if (std::fabs(a) < eps) return false;

        Real f = Real(1.0) / a;
        Vecd s = orig - tri.a;
        Real u = f * s.dot(h);
        if (u < -eps || u > Real(1.0) + eps) return false;

        Vecd q = s.cross(edge1);
        Real v = f * dir.dot(q);
        if (v < -eps || u + v > Real(1.0) + eps) return false;

        t = f * edge2.dot(q);
        return t > eps;
    }

    bool loadBinarySTL(const std::string &filename)
    {
        std::ifstream ifs(filename, std::ios::binary);
        if (!ifs) return false;
        char header[80] = {0};
        ifs.read(header, 80);
        if (!ifs) return false;
        uint32_t tri_count = 0;
        ifs.read(reinterpret_cast<char *>(&tri_count), sizeof(uint32_t));
        if (!ifs) return false;
        std::streampos expected = std::streampos(84) + std::streamoff(50) * std::streamoff(tri_count);
        ifs.seekg(0, std::ios::end);
        std::streampos actual = ifs.tellg();
        if (actual != expected) return false;
        ifs.seekg(84, std::ios::beg);
        triangles_.clear(); triangles_.reserve(tri_count);
        for (uint32_t i = 0; i < tri_count; ++i)
        {
            float n[3], v1[3], v2[3], v3[3];
            uint16_t attr = 0;
            ifs.read(reinterpret_cast<char *>(n), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v1), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v2), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v3), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(&attr), sizeof(uint16_t));
            if (!ifs) return false;
            Triangle tri;
            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            Vecd p1(v10, v11, v12);
            Vecd p2(v20, v21, v22);
            Vecd p3(v30, v31, v32);
            tri.a = scale_ * p1;
            tri.b = scale_ * p2;
            tri.c = scale_ * p3;
            triangles_.push_back(tri);
        }
        return true;
    }

    bool loadAsciiSTL(const std::string &filename)
    {
        std::ifstream ifs(filename);
        if (!ifs) return false;
        triangles_.clear();
        std::string line;
        std::vector<Vecd> vertices;
        vertices.reserve(3);
        while (std::getline(ifs, line))
        {
            std::stringstream ss(line);
            std::string key;
            ss >> key;
            if (key == "facet")
            {
                vertices.clear();
            }
            else if (key == "vertex")
            {
                Real x, y, z;
                ss >> x >> y >> z;
                Real x0 = x, x1 = y, x2 = z;
                Vecd vertex(x0, x1, x2);
                vertices.push_back(scale_ * vertex);
            }
            else if (key == "endfacet")
            {
                if (vertices.size() == 3)
                {
                    triangles_.push_back({vertices[0], vertices[1], vertices[2]});
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }
};

//==============================================================================
// 写 ASCII STL box / slab，用于自动生成流体 box 和 wall-shell。
//==============================================================================

struct TriOut
{
    Vecd a, b, c;
};

static inline Vecd triangleNormal(const Vecd &a, const Vecd &b, const Vecd &c)
{
    return safeNormalize((b - a).cross(c - a), Vecd(1.0, 0.0, 0.0));
}

static void addBoxTriangles(const Vecd &bmin, const Vecd &bmax, std::vector<TriOut> &tris)
{
    Vecd p000(bmin[0], bmin[1], bmin[2]);
    Vecd p100(bmax[0], bmin[1], bmin[2]);
    Vecd p010(bmin[0], bmax[1], bmin[2]);
    Vecd p110(bmax[0], bmax[1], bmin[2]);
    Vecd p001(bmin[0], bmin[1], bmax[2]);
    Vecd p101(bmax[0], bmin[1], bmax[2]);
    Vecd p011(bmin[0], bmax[1], bmax[2]);
    Vecd p111(bmax[0], bmax[1], bmax[2]);

    auto add = [&](const Vecd &a, const Vecd &b, const Vecd &c) { tris.push_back({a, b, c}); };

    // x-min
    add(p000, p001, p011); add(p000, p011, p010);
    // x-max
    add(p100, p110, p111); add(p100, p111, p101);
    // y-min
    add(p000, p100, p101); add(p000, p101, p001);
    // y-max
    add(p010, p011, p111); add(p010, p111, p110);
    // z-min
    add(p000, p010, p110); add(p000, p110, p100);
    // z-max
    add(p001, p101, p111); add(p001, p111, p011);
}

static void writeAsciiSTL(const std::string &filename, const std::string &solid_name, const std::vector<TriOut> &tris)
{
    std::ofstream ofs(filename);
    if (!ofs) throw std::runtime_error("Cannot write STL file: " + filename);

    ofs << std::scientific << std::setprecision(9);
    ofs << "solid " << solid_name << "\n";
    for (const auto &t : tris)
    {
        Vecd n = triangleNormal(t.a, t.b, t.c);
        ofs << "  facet normal " << n[0] << " " << n[1] << " " << n[2] << "\n";
        ofs << "    outer loop\n";
        ofs << "      vertex " << t.a[0] << " " << t.a[1] << " " << t.a[2] << "\n";
        ofs << "      vertex " << t.b[0] << " " << t.b[1] << " " << t.b[2] << "\n";
        ofs << "      vertex " << t.c[0] << " " << t.c[1] << " " << t.c[2] << "\n";
        ofs << "    endloop\n";
        ofs << "  endfacet\n";
    }
    ofs << "endsolid " << solid_name << "\n";
}

static void writeBoxSTL(const std::string &filename, const Vecd &bmin, const Vecd &bmax)
{
    std::vector<TriOut> tris;
    addBoxTriangles(bmin, bmax, tris);
    writeAsciiSTL(filename, "box", tris);
}

static void writeWallShellSTL(const std::string &filename, const Vecd &inner_min, const Vecd &inner_max, Real thickness)
{
    std::vector<TriOut> tris;

    Vecd outer_min = inner_min - thickness * Vecd::Ones();
    Vecd outer_max = inner_max + thickness * Vecd::Ones();

    // 六个闭合 slab；角部重叠可以接受，用于生成壁面实体粒子。
    Vecd bmin, bmax;

    // x-min slab
    bmin = Vecd(outer_min[0], outer_min[1], outer_min[2]);
    bmax = Vecd(inner_min[0], outer_max[1], outer_max[2]);
    addBoxTriangles(bmin, bmax, tris);
    // x-max slab
    bmin = Vecd(inner_max[0], outer_min[1], outer_min[2]);
    bmax = Vecd(outer_max[0], outer_max[1], outer_max[2]);
    addBoxTriangles(bmin, bmax, tris);
    // y-min slab
    bmin = Vecd(inner_min[0], outer_min[1], outer_min[2]);
    bmax = Vecd(inner_max[0], inner_min[1], outer_max[2]);
    addBoxTriangles(bmin, bmax, tris);
    // y-max slab
    bmin = Vecd(inner_min[0], inner_max[1], outer_min[2]);
    bmax = Vecd(inner_max[0], outer_max[1], outer_max[2]);
    addBoxTriangles(bmin, bmax, tris);
    // z-min slab
    bmin = Vecd(inner_min[0], inner_min[1], outer_min[2]);
    bmax = Vecd(inner_max[0], inner_max[1], inner_min[2]);
    addBoxTriangles(bmin, bmax, tris);
    // z-max slab
    bmin = Vecd(inner_min[0], inner_min[1], inner_max[2]);
    bmax = Vecd(inner_max[0], inner_max[1], outer_max[2]);
    addBoxTriangles(bmin, bmax, tris);

    writeAsciiSTL(filename, "box_wall_shell", tris);
}

//==============================================================================
// 用 STL 面一次性拟合入口/出口平面；后续只做点到平面的距离，不做三角形最近点搜索。
//==============================================================================

class FastPlanarSurfaceFromSTL
{
public:
    struct Triangle
    {
        Vecd a, b, c;
        Vecd normal;
    };

    struct Query
    {
        Real signed_inward_distance;
        Real u;
        Real v;
        bool inside_lateral_extent;
        Vecd inward_normal;
    };

private:
    std::vector<Triangle> triangles_;
    Vecd reference_point_;
    Real scale_;

    Vecd center_;
    Vecd inward_normal_;
    Vecd tangent1_;
    Vecd tangent2_;
    Real u_min_, u_max_, v_min_, v_max_;
    Real area_;
    Real max_planarity_error_;

public:
    FastPlanarSurfaceFromSTL(const std::string &filename, Real scale, const Vecd &reference_point, Real lateral_margin)
        : reference_point_(reference_point), scale_(scale)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok) ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty()) throw std::runtime_error("Failed to load STL surface: " + filename);
        buildPlane(lateral_margin);
    }

    Query query(const Vecd &position) const
    {
        Vecd r = position - center_;
        Real d = inward_normal_.dot(r);
        Real u = tangent1_.dot(r);
        Real v = tangent2_.dot(r);
        Query q;
        q.signed_inward_distance = d;
        q.u = u;
        q.v = v;
        q.inside_lateral_extent = (u >= u_min_ && u <= u_max_ && v >= v_min_ && v <= v_max_);
        q.inward_normal = inward_normal_;
        return q;
    }

    const Vecd &center() const { return center_; }
    const Vecd &inwardNormal() const { return inward_normal_; }
    const Vecd &tangent1() const { return tangent1_; }
    const Vecd &tangent2() const { return tangent2_; }
    Real totalArea() const { return area_; }
    Real maxPlanarityError() const { return max_planarity_error_; }
    Real uMin() const { return u_min_; }
    Real uMax() const { return u_max_; }
    Real vMin() const { return v_min_; }
    Real vMax() const { return v_max_; }

private:
    void buildPlane(Real lateral_margin)
    {
        center_ = Vecd::Zero();
        Vecd normal_sum = Vecd::Zero();
        area_ = 0.0;

        for (const auto &tri : triangles_)
        {
            Vecd cr = (tri.b - tri.a).cross(tri.c - tri.a);
            Real a = 0.5 * cr.norm();
            Vecd c = (tri.a + tri.b + tri.c) / 3.0;
            if (a <= TinyReal) continue;
            area_ += a;
            center_ += a * c;
            normal_sum += cr;
        }
        if (area_ <= TinyReal) throw std::runtime_error("Surface area is zero when fitting inlet/outlet plane.");
        center_ /= area_;

        inward_normal_ = safeNormalize(normal_sum, Vecd(1.0, 0.0, 0.0));
        if (inward_normal_.dot(reference_point_ - center_) < 0.0) inward_normal_ = -inward_normal_;

        Vecd tmp = std::fabs(inward_normal_[0]) < 0.8 ? Vecd(1.0, 0.0, 0.0) : Vecd(0.0, 1.0, 0.0);
        tangent1_ = safeNormalize(inward_normal_.cross(tmp), Vecd(0.0, 1.0, 0.0));
        tangent2_ = safeNormalize(inward_normal_.cross(tangent1_), Vecd(0.0, 0.0, 1.0));

        u_min_ = v_min_ = std::numeric_limits<Real>::max();
        u_max_ = v_max_ = -std::numeric_limits<Real>::max();
        max_planarity_error_ = 0.0;
        for (const auto &tri : triangles_)
        {
            Vecd verts[3] = {tri.a, tri.b, tri.c};
            for (const auto &x : verts)
            {
                Vecd r = x - center_;
                Real u = tangent1_.dot(r);
                Real v = tangent2_.dot(r);
                Real d = inward_normal_.dot(r);
                u_min_ = std::min(u_min_, u);
                u_max_ = std::max(u_max_, u);
                v_min_ = std::min(v_min_, v);
                v_max_ = std::max(v_max_, v);
                max_planarity_error_ = std::max(max_planarity_error_, std::fabs(d));
            }
        }
        u_min_ -= lateral_margin; u_max_ += lateral_margin;
        v_min_ -= lateral_margin; v_max_ += lateral_margin;
    }

    bool loadBinarySTL(const std::string &filename)
    {
        std::ifstream ifs(filename, std::ios::binary);
        if (!ifs) return false;
        char header[80] = {0};
        ifs.read(header, 80);
        if (!ifs) return false;
        uint32_t tri_count = 0;
        ifs.read(reinterpret_cast<char *>(&tri_count), sizeof(uint32_t));
        if (!ifs) return false;
        std::streampos expected = std::streampos(84) + std::streamoff(50) * std::streamoff(tri_count);
        ifs.seekg(0, std::ios::end);
        std::streampos actual = ifs.tellg();
        if (actual != expected) return false;
        ifs.seekg(84, std::ios::beg);
        triangles_.clear(); triangles_.reserve(tri_count);
        for (uint32_t i = 0; i < tri_count; ++i)
        {
            float n[3], v1[3], v2[3], v3[3];
            uint16_t attr = 0;
            ifs.read(reinterpret_cast<char *>(n), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v1), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v2), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(v3), sizeof(float) * 3);
            ifs.read(reinterpret_cast<char *>(&attr), sizeof(uint16_t));
            if (!ifs) return false;
            Triangle tri;
            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            Vecd p1(v10, v11, v12);
            Vecd p2(v20, v21, v22);
            Vecd p3(v30, v31, v32);
            tri.a = scale_ * p1;
            tri.b = scale_ * p2;
            tri.c = scale_ * p3;
            Real n0 = n[0], n1 = n[1], n2 = n[2];
            Vecd input_n(n0, n1, n2);
            Vecd geom_n = (tri.b - tri.a).cross(tri.c - tri.a);
            tri.normal = safeNormalize(input_n.norm() > TinyReal ? input_n : geom_n);
            triangles_.push_back(tri);
        }
        return true;
    }

    bool loadAsciiSTL(const std::string &filename)
    {
        std::ifstream ifs(filename);
        if (!ifs) return false;
        triangles_.clear();
        std::string line;
        Vecd current_normal = Vecd::Zero();
        std::vector<Vecd> vertices;
        vertices.reserve(3);
        while (std::getline(ifs, line))
        {
            std::stringstream ss(line);
            std::string key;
            ss >> key;
            if (key == "facet")
            {
                std::string tag; Real nx, ny, nz;
                ss >> tag >> nx >> ny >> nz;
                current_normal = safeNormalize(Vecd(nx, ny, nz));
                vertices.clear();
            }
            else if (key == "vertex")
            {
                Real x, y, z;
                ss >> x >> y >> z;
                Real x0 = x, x1 = y, x2 = z;
                Vecd vertex(x0, x1, x2);
                vertices.push_back(scale_ * vertex);
            }
            else if (key == "endfacet")
            {
                if (vertices.size() == 3)
                {
                    Triangle tri;
                    tri.a = vertices[0]; tri.b = vertices[1]; tri.c = vertices[2];
                    Vecd geom_n = (tri.b - tri.a).cross(tri.c - tri.a);
                    tri.normal = safeNormalize(current_normal.norm() > TinyReal ? current_normal : geom_n);
                    triangles_.push_back(tri);
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }
};

//==============================================================================
// STL shape wrapper
//==============================================================================

class StlClosedVolumeShape : public ComplexShape
{
public:
    explicit StlClosedVolumeShape(const std::string &shape_name, const std::string &filename, Real scale = 1.0)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(filename, translation, scale);
    }
};

//==============================================================================
// 初始压力密度
//==============================================================================

class UniformInitialPressureField
{
private:
    BaseParticles &particles_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real p_init_;

public:
    UniformInitialPressureField(FluidBody &fluid_body, Real rho_ref, Real c_ref, Real p_init)
        : particles_(fluid_body.getBaseParticles()),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_init_(p_init) {}

    void exec()
    {
        const size_t total = particles_.TotalRealParticles();
        const Real rho_init = rho_ref_ + p_init_ / (c_ref_ * c_ref_);
        for (size_t i = 0; i < total; ++i)
        {
            rho_[i] = rho_init;
            p_[i] = p_init_;
        }
    }
};

//==============================================================================
// 区域标记：输出到 VTP，ParaView 可 Threshold/Calculator 选择。
// 重要修正：IsInternalParticle 不再用 fluid.stl 的 bbox，而是用原始 fluid.stl 的真实封闭体判断。
//==============================================================================

class RegionTagging
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    int *region_tag_;
    int *control_layer_tag_;
    int *is_internal_;

    ClosedSTLVolumeIndicator &original_fluid_indicator_;
    Vecd original_min_, original_max_;
    Vecd box_min_, box_max_;
    FastPlanarSurfaceFromSTL &inlet_;
    FastPlanarSurfaceFromSTL &outlet_;
    Real inlet_outer_thickness_, inlet_inner_thickness_;
    Real outlet_outer_thickness_, outlet_inner_thickness_;
    Real front_layer_thickness_;

public:
    RegionTagging(FluidBody &fluid_body,
                  ClosedSTLVolumeIndicator &original_fluid_indicator,
                  const Vecd &original_min, const Vecd &original_max,
                  const Vecd &box_min, const Vecd &box_max,
                  FastPlanarSurfaceFromSTL &inlet, FastPlanarSurfaceFromSTL &outlet,
                  Real inlet_outer_thickness, Real inlet_inner_thickness,
                  Real outlet_outer_thickness, Real outlet_inner_thickness,
                  Real front_layer_thickness)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          original_fluid_indicator_(original_fluid_indicator),
          original_min_(original_min), original_max_(original_max),
          box_min_(box_min), box_max_(box_max),
          inlet_(inlet), outlet_(outlet),
          inlet_outer_thickness_(inlet_outer_thickness), inlet_inner_thickness_(inlet_inner_thickness),
          outlet_outer_thickness_(outlet_outer_thickness), outlet_inner_thickness_(outlet_inner_thickness),
          front_layer_thickness_(front_layer_thickness)
    {
        particles_.registerStateVariable<int>("RegionTag");
        particles_.registerStateVariable<int>("ControlLayerTag");
        particles_.registerStateVariable<int>("IsInternalParticle");
        region_tag_ = particles_.getVariableDataByName<int>("RegionTag");
        control_layer_tag_ = particles_.getVariableDataByName<int>("ControlLayerTag");
        is_internal_ = particles_.getVariableDataByName<int>("IsInternalParticle");
    }

    void exec()
    {
        const size_t total = particles_.TotalRealParticles();
        size_t internal_count = 0;
        size_t bbox_count = 0;
        size_t inlet_count = 0;
        size_t outlet_count = 0;
        size_t front_count = 0;

        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            bool in_bbox = insideBox(x, original_min_, original_max_);
            bool internal = original_fluid_indicator_.contains(x);
            is_internal_[i] = internal ? 1 : 0;
            if (in_bbox) ++bbox_count;
            if (internal) ++internal_count;

            // RegionTag 专门用于恢复“原始 fluid.stl 形状”：
            //   1 = 原始 fluid.stl 内部；4 = 扩展 box 外部流体。
            // 不再用入口/出口/前端层覆盖内部粒子，否则 Threshold RegionTag=1 会把原始形状切掉。
            int region_tag = internal ? 1 : 4;

            // ControlLayerTag 单独用于显示控制层：
            //   0 = 非控制层；2 = 入口控制层；3 = 出口自由压力层；5 = x-min 前端层。
            int layer_tag = 0;

            auto qi = inlet_.query(x);
            if (qi.inside_lateral_extent &&
                qi.signed_inward_distance >= -inlet_outer_thickness_ &&
                qi.signed_inward_distance <= inlet_inner_thickness_)
            {
                layer_tag = 2;
                ++inlet_count;
            }

            auto qo = outlet_.query(x);
            if (qo.inside_lateral_extent &&
                qo.signed_inward_distance >= -outlet_outer_thickness_ &&
                qo.signed_inward_distance <= outlet_inner_thickness_)
            {
                layer_tag = 3;
                ++outlet_count;
            }

            if (x[0] <= box_min_[0] + front_layer_thickness_)
            {
                layer_tag = 5;
                ++front_count;
            }

            region_tag_[i] = region_tag;
            control_layer_tag_[i] = layer_tag;
        }

        std::cout << "[RegionTagging] total=" << total
                  << ", inside_original_fluid=" << internal_count
                  << ", inside_original_bbox=" << bbox_count
                  << ", inlet_layer=" << inlet_count
                  << ", outlet_layer=" << outlet_count
                  << ", front_layer=" << front_count
                  << std::endl;
    }
};

//==============================================================================
// 入口质量流入控制层：入口外侧若干层 + 入口内侧少量层均强制速度。
//==============================================================================

class PlanarMassFlowInletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    FastPlanarSurfaceFromSTL &inlet_;
    Real inlet_outer_thickness_;
    Real inlet_inner_thickness_;
    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;
    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;

public:
    PlanarMassFlowInletCondition(FluidBody &fluid_body,
                                 FastPlanarSurfaceFromSTL &inlet,
                                 Real inlet_outer_thickness,
                                 Real inlet_inner_thickness,
                                 Real target_speed,
                                 Real ramp_time,
                                 Real rho_ref, Real c_ref, Real p_ref)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          inlet_(inlet), inlet_outer_thickness_(inlet_outer_thickness), inlet_inner_thickness_(inlet_inner_thickness),
          target_speed_(target_speed), ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_ref_(p_ref) {}

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_) ? 0.5 * target_speed_ * (1.0 - std::cos(Pi * t / ramp_time_)) : target_speed_;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total = particles_.TotalRealParticles();
        const Real speed = currentSpeed();
        const Real rho_target = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);
        for (size_t i = 0; i < total; ++i)
        {
            auto q = inlet_.query(pos_[i]);
            if (!q.inside_lateral_extent) continue;
            if (q.signed_inward_distance < -inlet_outer_thickness_ || q.signed_inward_distance > inlet_inner_thickness_) continue;

            vel_[i] = speed * q.inward_normal;
            // 对入口外侧 reservoir 粒子重置 p/rho；入口内侧粒子不强制重置压力，避免过强压力钉死。
            if (q.signed_inward_distance < 0.0)
            {
                p_[i] = p_ref_;
                rho_[i] = rho_target;
            }
        }
    }
};

//==============================================================================
// 出口自由压力层：采样内侧压力，然后赋给外侧支撑层，近似 dp/dn = 0。
//==============================================================================

class PlanarFreePressureOutletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    FastPlanarSurfaceFromSTL &outlet_;
    Real sample_inner_thickness_;
    Real support_outer_thickness_;
    Real backflow_damping_;
    Real fallback_pressure_;
    Real fallback_density_;
    Real sampled_pressure_;
    Real sampled_density_;
    size_t sample_count_;

public:
    PlanarFreePressureOutletCondition(FluidBody &fluid_body,
                                      FastPlanarSurfaceFromSTL &outlet,
                                      Real sample_inner_thickness,
                                      Real support_outer_thickness,
                                      Real backflow_damping,
                                      Real fallback_pressure,
                                      Real fallback_density)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          outlet_(outlet), sample_inner_thickness_(sample_inner_thickness), support_outer_thickness_(support_outer_thickness),
          backflow_damping_(backflow_damping), fallback_pressure_(fallback_pressure), fallback_density_(fallback_density),
          sampled_pressure_(fallback_pressure), sampled_density_(fallback_density), sample_count_(0) {}

    void exec(Real dt = 0.0)
    {
        (void)dt;
        sample();
        apply();
    }

    Real sampledPressure() const { return sampled_pressure_; }
    Real sampledDensity() const { return sampled_density_; }
    size_t sampleCount() const { return sample_count_; }

private:
    void sample()
    {
        const size_t total = particles_.TotalRealParticles();
        Real psum = 0.0, rsum = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < total; ++i)
        {
            auto q = outlet_.query(pos_[i]);
            if (!q.inside_lateral_extent) continue;
            if (q.signed_inward_distance >= 0.0 && q.signed_inward_distance <= sample_inner_thickness_)
            {
                psum += p_[i];
                rsum += rho_[i];
                ++count;
            }
        }
        sample_count_ = count;
        if (count > 0)
        {
            sampled_pressure_ = psum / Real(count);
            sampled_density_ = rsum / Real(count);
        }
        else
        {
            sampled_pressure_ = fallback_pressure_;
            sampled_density_ = fallback_density_;
        }
    }

    void apply()
    {
        const size_t total = particles_.TotalRealParticles();
        Vecd outward = -outlet_.inwardNormal();
        for (size_t i = 0; i < total; ++i)
        {
            auto q = outlet_.query(pos_[i]);
            if (!q.inside_lateral_extent) continue;
            // 只给出口面外侧支撑层施加零梯度压力，内侧由流动自然决定。
            if (q.signed_inward_distance < 0.0 && q.signed_inward_distance >= -support_outer_thickness_)
            {
                p_[i] = sampled_pressure_;
                rho_[i] = sampled_density_;

                // 可选弱回流阻尼。u_out < 0 表示指向域内。
                Real u_out = vel_[i].dot(outward);
                if (u_out < 0.0)
                {
                    vel_[i] -= backflow_damping_ * u_out * outward;
                }
            }
        }
    }
};


//==============================================================================
// 验证版速度安全限制器：只用于防止局部重叠/边界扰动导致声学时间步退化。
// 正式物理结果建议在边界稳定后关闭 enable_velocity_limiter。
//==============================================================================

class VelocitySafetyLimiter
{
private:
    BaseParticles &particles_;
    Vecd *vel_;
    Real max_speed_;
    size_t last_limited_;

public:
    VelocitySafetyLimiter(FluidBody &fluid_body, Real max_speed)
        : particles_(fluid_body.getBaseParticles()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          max_speed_(max_speed), last_limited_(0) {}

    void exec()
    {
        last_limited_ = 0;
        if (max_speed_ <= TinyReal) return;
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            Real speed = vel_[i].norm();
            if (speed > max_speed_)
            {
                vel_[i] *= max_speed_ / speed;
                ++last_limited_;
            }
        }
    }

    size_t lastLimited() const { return last_limited_; }
};

//==============================================================================
// 出口粒子回收到入口 reservoir：不删除、不新增，保持粒子数恒定。
// 这一步是当前验证版稳定性的关键：出口粒子在撞到 box 末端壁面前被重定位到入口外侧。
//==============================================================================

class OutletToInletParticleRecycler
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    FastPlanarSurfaceFromSTL &inlet_;
    FastPlanarSurfaceFromSTL &outlet_;
    std::vector<Vecd> inlet_slots_;
    size_t next_slot_;
    size_t last_recycled_;
    size_t total_recycled_;
    Real recycle_distance_;
    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;
    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;
    Real slot_clearance_;
    Real min_outward_speed_;
    int max_slot_trials_;
    Real recycle_start_time_;
    size_t last_skipped_occupied_;
    size_t last_skipped_speed_;

public:
    OutletToInletParticleRecycler(FluidBody &fluid_body,
                                  FastPlanarSurfaceFromSTL &inlet,
                                  FastPlanarSurfaceFromSTL &outlet,
                                  Real recycle_distance,
                                  Real dp,
                                  int inlet_slot_layers,
                                  Real slot_jitter_ratio,
                                  Real target_speed,
                                  Real ramp_time,
                                  Real rho_ref,
                                  Real c_ref,
                                  Real p_ref,
                                  Real slot_clearance,
                                  Real min_outward_speed,
                                  int max_slot_trials,
                                  Real recycle_start_time)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          inlet_(inlet), outlet_(outlet), next_slot_(0), last_recycled_(0), total_recycled_(0),
          recycle_distance_(recycle_distance), target_speed_(target_speed), ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_ref_(p_ref),
          slot_clearance_(slot_clearance), min_outward_speed_(min_outward_speed),
          max_slot_trials_(std::max(1, max_slot_trials)), recycle_start_time_(recycle_start_time),
          last_skipped_occupied_(0), last_skipped_speed_(0)
    {
        buildInletSlots(dp, inlet_slot_layers, slot_jitter_ratio);
        if (inlet_slots_.empty())
        {
            throw std::runtime_error("OutletToInletParticleRecycler: inlet reservoir slots are empty. Check inlet.stl size and dp.");
        }
        std::cout << "[Recycler] inlet reservoir slots = " << inlet_slots_.size()
                  << ", recycle_distance = " << recycle_distance_
                  << ", min_outward_speed = " << min_outward_speed_
                  << ", slot_clearance = " << slot_clearance_ << std::endl;
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_) ? 0.5 * target_speed_ * (1.0 - std::cos(Pi * t / ramp_time_)) : target_speed_;
    }

    void exec()
    {
        last_recycled_ = 0;
        last_skipped_occupied_ = 0;
        last_skipped_speed_ = 0;

        if (*physical_time_ < recycle_start_time_) return;

        const size_t total = particles_.TotalRealParticles();
        const Real speed = currentSpeed();
        const Real rho_target = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);
        const Vecd outlet_outward = -outlet_.inwardNormal();

        for (size_t i = 0; i < total; ++i)
        {
            auto q = outlet_.query(pos_[i]);
            if (!q.inside_lateral_extent) continue;

            // outlet_.inwardNormal() 指向主流体内部；d < 0 表示已经穿出出口外侧。
            if (q.signed_inward_distance < -recycle_distance_)
            {
                Real u_out = vel_[i].dot(outlet_outward);
                // 关键修正：扩展 box 初始已经有出口外侧粒子，不能只靠位置回收，
                // 必须确认该粒子确实在向出口外流动，否则会把初始出口延长区粒子误塞到入口造成重叠。
                if (u_out <= min_outward_speed_)
                {
                    ++last_skipped_speed_;
                    continue;
                }

                size_t selected_slot = 0;
                bool found_slot = findClearSlot(i, total, selected_slot);
                if (!found_slot)
                {
                    ++last_skipped_occupied_;
                    continue;
                }

                const Vecd &slot = inlet_slots_[selected_slot];
                pos_[i] = slot;
                vel_[i] = speed * inlet_.inwardNormal();
                p_[i] = p_ref_;
                rho_[i] = rho_target;

                next_slot_ = (selected_slot + 1) % inlet_slots_.size();
                ++last_recycled_;
                ++total_recycled_;
            }
        }
    }

    size_t lastRecycled() const { return last_recycled_; }
    size_t totalRecycled() const { return total_recycled_; }
    size_t slotCount() const { return inlet_slots_.size(); }
    size_t lastSkippedOccupied() const { return last_skipped_occupied_; }
    size_t lastSkippedSpeed() const { return last_skipped_speed_; }

private:
    bool findClearSlot(size_t recycled_particle, size_t total_particles, size_t &selected_slot)
    {
        if (inlet_slots_.empty()) return false;
        const size_t nslots = inlet_slots_.size();
        const int trials = std::min(max_slot_trials_, int(nslots));
        const Real clear2 = slot_clearance_ * slot_clearance_;

        for (int k = 0; k < trials; ++k)
        {
            size_t sid = (next_slot_ + size_t(k)) % nslots;
            const Vecd &slot = inlet_slots_[sid];
            bool occupied = false;
            for (size_t j = 0; j < total_particles; ++j)
            {
                if (j == recycled_particle) continue;
                if ((pos_[j] - slot).squaredNorm() < clear2)
                {
                    occupied = true;
                    break;
                }
            }
            if (!occupied)
            {
                selected_slot = sid;
                return true;
            }
        }
        return false;
    }

    void buildInletSlots(Real dp, int layers, Real jitter_ratio)
    {
        inlet_slots_.clear();
        layers = std::max(1, layers);

        Real u0 = inlet_.uMin() + 0.5 * dp;
        Real u1 = inlet_.uMax() - 0.5 * dp;
        Real v0 = inlet_.vMin() + 0.5 * dp;
        Real v1 = inlet_.vMax() - 0.5 * dp;

        for (int layer = 0; layer < layers; ++layer)
        {
            Real depth = (1.5 + Real(layer)) * dp;
            Real layer_shift_u = (layer % 2) * 0.5 * dp;
            Real layer_shift_v = ((layer / 2) % 2) * 0.5 * dp;

            for (Real u = u0 + layer_shift_u; u <= u1; u += dp)
            {
                for (Real v = v0 + layer_shift_v; v <= v1; v += dp)
                {
                    // 确定性微扰，不使用随机数，保证结果可复现。
                    Real phase = Real(17 * (layer + 1)) + Real(inlet_slots_.size() % 97);
                    Real ju = jitter_ratio * dp * std::sin(phase);
                    Real jv = jitter_ratio * dp * std::cos(Real(1.37) * phase);

                    Vecd x = inlet_.center()
                           + (u + ju) * inlet_.tangent1()
                           + (v + jv) * inlet_.tangent2()
                           - depth * inlet_.inwardNormal();
                    inlet_slots_.push_back(x);
                }
            }
        }
    }
};

//==============================================================================
// 输出辅助变量：Speed 和 AbsolutePressure。
// Pressure 在 WCSPH 中建议理解为表压/扰动压力；AbsolutePressure 仅用于后处理显示。
//==============================================================================

class DerivedOutputFields
{
private:
    BaseParticles &particles_;
    Vecd *vel_;
    Real *p_;
    Real *speed_;
    Real *absolute_pressure_;
    Real pressure_offset_;

public:
    DerivedOutputFields(FluidBody &fluid_body, Real pressure_offset)
        : particles_(fluid_body.getBaseParticles()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          pressure_offset_(pressure_offset)
    {
        particles_.registerStateVariable<Real>("Speed");
        particles_.registerStateVariable<Real>("AbsolutePressure");
        speed_ = particles_.getVariableDataByName<Real>("Speed");
        absolute_pressure_ = particles_.getVariableDataByName<Real>("AbsolutePressure");
    }

    void exec()
    {
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            speed_[i] = vel_[i].norm();
            absolute_pressure_[i] = p_[i] + pressure_offset_;
        }
    }
};

//==============================================================================
// 保证粒子仍在 box 内：作为几何壁面的补充保护。
//==============================================================================

class BoxConfinementCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Vecd bmin_, bmax_;
    Real eps_;

public:
    BoxConfinementCondition(FluidBody &fluid_body, const Vecd &bmin, const Vecd &bmax, Real eps)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          bmin_(bmin), bmax_(bmax), eps_(eps) {}

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            for (int k = 0; k < Dimensions; ++k)
            {
                if (pos_[i][k] < bmin_[k] + eps_)
                {
                    pos_[i][k] = bmin_[k] + eps_;
                    if (vel_[i][k] < 0.0) vel_[i][k] = 0.0;
                }
                if (pos_[i][k] > bmax_[k] - eps_)
                {
                    pos_[i][k] = bmax_[k] - eps_;
                    if (vel_[i][k] > 0.0) vel_[i][k] = 0.0;
                }
            }
        }
    }
};

//==============================================================================
// 简单诊断
//==============================================================================

class LayerDiagnostics
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *p_;
    FastPlanarSurfaceFromSTL &inlet_;
    FastPlanarSurfaceFromSTL &outlet_;
    Real inlet_outer_thickness_, inlet_inner_thickness_;
    Real outlet_outer_thickness_, outlet_inner_thickness_;

public:
    LayerDiagnostics(FluidBody &fluid_body,
                     FastPlanarSurfaceFromSTL &inlet, FastPlanarSurfaceFromSTL &outlet,
                     Real inlet_outer_thickness, Real inlet_inner_thickness,
                     Real outlet_outer_thickness, Real outlet_inner_thickness)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          inlet_(inlet), outlet_(outlet),
          inlet_outer_thickness_(inlet_outer_thickness), inlet_inner_thickness_(inlet_inner_thickness),
          outlet_outer_thickness_(outlet_outer_thickness), outlet_inner_thickness_(outlet_inner_thickness) {}

    void print(size_t ite, Real physical_time, const PlanarFreePressureOutletCondition &outlet_condition) const
    {
        size_t inlet_count = 0, outlet_count = 0;
        Real inlet_mean_un = 0.0, outlet_mean_p = 0.0;
        Real max_speed = 0.0;
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            max_speed = std::max(max_speed, vel_[i].norm());
            auto qi = inlet_.query(pos_[i]);
            if (qi.inside_lateral_extent && qi.signed_inward_distance >= -inlet_outer_thickness_ && qi.signed_inward_distance <= inlet_inner_thickness_)
            {
                inlet_mean_un += vel_[i].dot(qi.inward_normal);
                ++inlet_count;
            }
            auto qo = outlet_.query(pos_[i]);
            if (qo.inside_lateral_extent && qo.signed_inward_distance >= -outlet_outer_thickness_ && qo.signed_inward_distance <= outlet_inner_thickness_)
            {
                outlet_mean_p += p_[i];
                ++outlet_count;
            }
        }
        if (inlet_count > 0) inlet_mean_un /= Real(inlet_count);
        if (outlet_count > 0) outlet_mean_p /= Real(outlet_count);

        std::cout << std::fixed << std::setprecision(9)
                  << "[Diag] N=" << ite
                  << ", Time=" << physical_time
                  << ", particles=" << total
                  << ", inlet_count=" << inlet_count
                  << ", inlet_mean(v.n)=" << inlet_mean_un
                  << ", outlet_count=" << outlet_count
                  << ", outlet_mean_p=" << outlet_mean_p
                  << ", outlet_sample_p=" << outlet_condition.sampledPressure()
                  << ", outlet_sample_count=" << outlet_condition.sampleCount()
                  << ", max|v|=" << max_speed
                  << std::endl;
    }
};

//==============================================================================
// Main
//==============================================================================

int main(int ac, char *av[])
{
    using Kernel = float;
    using Index = int;

    SPH_Parameters<Kernel, Index> parameters("../input/sph_parameter.in");

    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string inlet_surface_stl = parameters.filename_input_inlet;
    const std::string outlet_surface_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin_param = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_surface_stl);
    SurfaceMesh<Kernel, Index> outlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(outlet_surface_stl);

    auto fluid_bbox = scaledBoundingBox(fluid_mesh, length_scale);
    auto inlet_bbox = scaledBoundingBox(inlet_mesh, length_scale);
    auto outlet_bbox = scaledBoundingBox(outlet_mesh, length_scale);

    Vecd original_min = fluid_bbox.first;
    Vecd original_max = fluid_bbox.second;
    Vecd original_span = original_max - original_min;
    Real global_resolution = original_span.norm() / CaseParam::reference_resolution_divisor;

    Real inlet_outer_thickness = CaseParam::inlet_extension_layers * global_resolution;
    Real inlet_inner_thickness = CaseParam::inlet_inner_control_layers * global_resolution;
    Real inlet_lateral_margin = CaseParam::inlet_lateral_margin_layers * global_resolution;
    Real outlet_outer_thickness = CaseParam::outlet_support_layers * global_resolution;
    Real outlet_inner_thickness = CaseParam::outlet_inner_sample_layers * global_resolution;
    Real outlet_recycle_distance = CaseParam::outlet_recycle_layers * global_resolution;
    Real outlet_lateral_margin = CaseParam::outlet_lateral_margin_layers * global_resolution;
    Real general_margin = std::max(margin_param, CaseParam::general_box_margin_layers * global_resolution);
    Real wall_thickness = CaseParam::wall_thickness_layers * global_resolution;

    Vecd bulk_reference = 0.5 * (original_min + original_max);
    FastPlanarSurfaceFromSTL inlet_surface(inlet_surface_stl, length_scale, bulk_reference, inlet_lateral_margin);
    FastPlanarSurfaceFromSTL outlet_surface(outlet_surface_stl, length_scale, bulk_reference, outlet_lateral_margin);

    // 按入口/出口外侧方向扩展 bbox。为了稳妥，同时加入 inlet/outlet STL 自身 bbox。
    Vecd box_min = componentMin(componentMin(fluid_bbox.first, inlet_bbox.first), outlet_bbox.first);
    Vecd box_max = componentMax(componentMax(fluid_bbox.second, inlet_bbox.second), outlet_bbox.second);

    Vecd inlet_out = -inlet_surface.inwardNormal();
    Vecd outlet_out = -outlet_surface.inwardNormal();
    Vecd inlet_ext_center = inlet_surface.center() + inlet_out * inlet_outer_thickness;
    Vecd outlet_ext_center = outlet_surface.center() + outlet_out * (outlet_outer_thickness + outlet_recycle_distance);

    box_min = componentMin(box_min, inlet_ext_center - (inlet_outer_thickness + inlet_lateral_margin) * Vecd::Ones());
    box_max = componentMax(box_max, inlet_ext_center + (inlet_outer_thickness + inlet_lateral_margin) * Vecd::Ones());
    box_min = componentMin(box_min, outlet_ext_center - (outlet_outer_thickness + outlet_recycle_distance + outlet_lateral_margin) * Vecd::Ones());
    box_max = componentMax(box_max, outlet_ext_center + (outlet_outer_thickness + outlet_recycle_distance + outlet_lateral_margin) * Vecd::Ones());

    box_min -= general_margin * Vecd::Ones();
    box_max += general_margin * Vecd::Ones();

    // x 前端面直接采用扩展包围盒 x_min。
    const Real front_x_min = box_min[0];

    const std::string generated_fluid_box_stl = "./generated_fluid_box.stl";
    const std::string generated_wall_shell_stl = "./generated_box_wall_shell.stl";
    writeBoxSTL(generated_fluid_box_stl, box_min, box_max);
    writeWallShellSTL(generated_wall_shell_stl, box_min, box_max, wall_thickness);

    Real inlet_area = inlet_surface.totalArea();
    if (inlet_area <= TinyReal)
    {
        std::cerr << "[Error] inlet area <= 0" << std::endl;
        return 1;
    }

    Real target_mass_flow_rate = CaseParam::inlet_mass_flow_rate;
    if (target_mass_flow_rate <= TinyReal)
        target_mass_flow_rate = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;
    Real inlet_mean_normal_speed = target_mass_flow_rate / (CaseParam::rho_f * inlet_area);
    Real c_f = std::max(CaseParam::sound_speed_ratio * inlet_mean_normal_speed,
                        CaseParam::minimum_sound_speed);
    Real rho_initial = CaseParam::rho_f + CaseParam::initial_pressure / (c_f * c_f);
    Real advection_reference_velocity = std::max(inlet_mean_normal_speed,
                                                 CaseParam::reference_velocity_for_dt);

    Vecd system_min = box_min - (wall_thickness + general_margin) * Vecd::Ones();
    Vecd system_max = box_max + (wall_thickness + general_margin) * Vecd::Ones();

    std::cout << std::fixed << std::setprecision(9)
              << "[Geometry] original fluid bbox min=(" << original_min[0] << ", " << original_min[1] << ", " << original_min[2] << ")\n"
              << "[Geometry] original fluid bbox max=(" << original_max[0] << ", " << original_max[1] << ", " << original_max[2] << ")\n"
              << "[Geometry] generated box min=(" << box_min[0] << ", " << box_min[1] << ", " << box_min[2] << ")\n"
              << "[Geometry] generated box max=(" << box_max[0] << ", " << box_max[1] << ", " << box_max[2] << ")\n"
              << "[Geometry] front plane x_min = " << front_x_min << "\n"
              << "[Geometry] dp = " << global_resolution << "\n"
              << "[InletPlane] area=" << inlet_area
              << ", max_planarity_error=" << inlet_surface.maxPlanarityError()
              << ", inward_normal=(" << inlet_surface.inwardNormal()[0] << ", " << inlet_surface.inwardNormal()[1] << ", " << inlet_surface.inwardNormal()[2] << ")\n"
              << "[OutletPlane] area=" << outlet_surface.totalArea()
              << ", max_planarity_error=" << outlet_surface.maxPlanarityError()
              << ", inward_normal=(" << outlet_surface.inwardNormal()[0] << ", " << outlet_surface.inwardNormal()[1] << ", " << outlet_surface.inwardNormal()[2] << ")\n"
              << "[Inlet] target_mass_flow_rate=" << target_mass_flow_rate
              << ", mean_normal_speed=" << inlet_mean_normal_speed
              << ", outer_thickness=" << inlet_outer_thickness
              << ", inner_thickness=" << inlet_inner_thickness << "\n"
              << "[Outlet] support_outer_thickness=" << outlet_outer_thickness
              << ", sample_inner_thickness=" << outlet_inner_thickness
              << ", recycle_distance=" << outlet_recycle_distance << "\n"
              << "[Fluid] rho0=" << CaseParam::rho_f
              << ", p0_gauge=" << CaseParam::initial_pressure
              << ", p_abs_offset=" << CaseParam::chamber_absolute_pressure_offset
              << ", c_f=" << c_f
              << ", rho_initial=" << rho_initial
              << ", advection_U_ref=" << advection_reference_velocity << std::endl;

    SPHSystem system(BoundingBoxd(system_min, system_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("ExpandedBoxFluidShape", generated_fluid_box_stl, 1.0);
    auto wall_shape = makeShared<StlClosedVolumeShape>("AutoBoxWallShape", generated_wall_shell_stl, 1.0);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    fluid_body.generateParticles<BaseParticles, Lattice>();

    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    InnerRelation fluid_inner(fluid_body);
    ContactRelation fluid_wall_contact(fluid_body, {&wall_body});
    ComplexRelation fluid_complex(fluid_inner, fluid_wall_contact);

    SimpleDynamics<NormalDirectionFromBodyShape> wall_normal_direction(wall_body);

    Dynamics1Level<fluid_dynamics::Integration1stHalfWithWallRiemann> pressure_relaxation(fluid_inner, fluid_wall_contact);
    Dynamics1Level<fluid_dynamics::Integration2ndHalfWithWallNoRiemann> density_relaxation(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::DensitySummationComplex> update_density_by_summation(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::ViscousForceWithWall> viscous_force(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::TransportVelocityCorrectionComplex<AllParticles>> transport_velocity_correction(fluid_inner, fluid_wall_contact);

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep> get_fluid_advection_time_step_size(fluid_body, advection_reference_velocity);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep> get_fluid_time_step_size(fluid_body);

    ParticleSorting particle_sorting(fluid_body);

    UniformInitialPressureField initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    PlanarMassFlowInletCondition inlet_condition(fluid_body, inlet_surface,
                                                 inlet_outer_thickness, inlet_inner_thickness,
                                                 inlet_mean_normal_speed, CaseParam::inlet_ramp_time,
                                                 CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    PlanarFreePressureOutletCondition outlet_condition(fluid_body, outlet_surface,
                                                       outlet_inner_thickness, outlet_outer_thickness,
                                                       0.10,
                                                       CaseParam::initial_pressure, rho_initial);

    OutletToInletParticleRecycler particle_recycler(fluid_body, inlet_surface, outlet_surface,
                                                    outlet_recycle_distance, global_resolution,
                                                    CaseParam::inlet_reservoir_slot_layers,
                                                    CaseParam::inlet_slot_jitter_ratio,
                                                    inlet_mean_normal_speed, CaseParam::inlet_ramp_time,
                                                    CaseParam::rho_f, c_f, CaseParam::initial_pressure,
                                                    CaseParam::recycle_slot_clearance_ratio * global_resolution,
                                                    CaseParam::recycle_min_outward_speed_ratio * inlet_mean_normal_speed,
                                                    CaseParam::recycle_max_slot_trials,
                                                    CaseParam::recycle_start_time);

    BoxConfinementCondition box_confinement(fluid_body, box_min, box_max,
                                            CaseParam::box_confinement_epsilon_layers * global_resolution);

    VelocitySafetyLimiter velocity_limiter(fluid_body, CaseParam::max_velocity_limit);

    DerivedOutputFields derived_output(fluid_body, CaseParam::chamber_absolute_pressure_offset);

    ClosedSTLVolumeIndicator original_fluid_indicator(fluid_stl, length_scale);

    RegionTagging region_tagger(fluid_body,
                                original_fluid_indicator,
                                original_min, original_max,
                                box_min, box_max,
                                inlet_surface, outlet_surface,
                                inlet_outer_thickness, inlet_inner_thickness,
                                outlet_outer_thickness, outlet_inner_thickness,
                                2.0 * global_resolution);

    LayerDiagnostics diagnostics(fluid_body, inlet_surface, outlet_surface,
                                 inlet_outer_thickness, inlet_inner_thickness,
                                 outlet_outer_thickness, outlet_inner_thickness);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    write_result.addToWrite<Real>(fluid_body, "Speed");
    write_result.addToWrite<Real>(fluid_body, "AbsolutePressure");
    write_result.addToWrite<int>(fluid_body, "RegionTag");
    write_result.addToWrite<int>(fluid_body, "ControlLayerTag");
    write_result.addToWrite<int>(fluid_body, "IsInternalParticle");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    initialize_pressure.exec();
    inlet_condition.exec(0.0);
    outlet_condition.exec(0.0);
    if (CaseParam::enable_box_position_clamp) box_confinement.exec(0.0);
    if (CaseParam::enable_velocity_limiter) velocity_limiter.exec();
    region_tagger.exec();
    derived_output.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    size_t output_index = 0;
    write_result.writeToFile(output_index);

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
        {
            if (CaseParam::enable_velocity_limiter) velocity_limiter.exec();

            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = std::min(dt_to_output, dt_to_end);
            Real Dt = std::min(get_fluid_advection_time_step_size.exec(), Dt_limit);
            if (!std::isfinite(Dt) || Dt <= TinyReal)
            {
                std::cerr << "[Error] Invalid Dt = " << Dt
                          << ", physical_time = " << physical_time
                          << ", Dt_limit = " << Dt_limit
                          << ", inlet_mean_normal_speed = " << inlet_mean_normal_speed
                          << ", c_f = " << c_f
                          << ", rho_initial = " << rho_initial
                          << std::endl;
                return 2;
            }

            update_density_by_summation.exec();
            inlet_condition.exec(0.0);
            outlet_condition.exec(0.0);
            viscous_force.exec();
            transport_velocity_correction.exec();
            if (CaseParam::enable_velocity_limiter) velocity_limiter.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = std::min(get_fluid_time_step_size.exec(), Dt - relaxation_time);
                if (!std::isfinite(dt) || dt <= TinyReal)
                {
                    std::cerr << "[Error] Invalid acoustic dt = " << dt
                              << ", physical_time = " << physical_time
                              << ", Dt = " << Dt
                              << ", relaxation_time = " << relaxation_time << std::endl;
                    return 3;
                }

                inlet_condition.exec(dt);
                outlet_condition.exec(dt);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);

                inlet_condition.exec(dt);
                outlet_condition.exec(dt);
                if (CaseParam::enable_box_position_clamp) box_confinement.exec(dt);
                if (CaseParam::enable_velocity_limiter) velocity_limiter.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            if (CaseParam::enable_particle_recycle) particle_recycler.exec();
            if (CaseParam::enable_box_position_clamp) box_confinement.exec(Dt);
            if (CaseParam::enable_velocity_limiter) velocity_limiter.exec();

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::sorting_interval == 0 && number_of_iterations != 0)
            {
                particle_sorting.exec();
            }

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
                diagnostics.print(number_of_iterations, physical_time, outlet_condition);
                std::cout << "[Recycler] last=" << particle_recycler.lastRecycled()
                          << ", total=" << particle_recycler.totalRecycled()
                          << ", slots=" << particle_recycler.slotCount()
                          << ", skipped_speed=" << particle_recycler.lastSkippedSpeed()
                          << ", skipped_occupied=" << particle_recycler.lastSkippedOccupied()
                          << std::endl;
                if (CaseParam::enable_velocity_limiter)
                    std::cout << "[SafetyLimiter] limited_last=" << velocity_limiter.lastLimited()
                              << ", max_velocity_limit=" << CaseParam::max_velocity_limit << std::endl;
            }

            number_of_iterations++;
        }

        region_tagger.exec();
        derived_output.exec();
        ++output_index;
        write_result.writeToFile(output_index);
    }

    return 0;
}
