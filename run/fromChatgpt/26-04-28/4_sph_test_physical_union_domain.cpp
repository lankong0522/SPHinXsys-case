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
#include <chrono>

using namespace SPH;

struct ScopedStageTimer
{
    std::string name_;
    std::chrono::high_resolution_clock::time_point t0_;
    explicit ScopedStageTimer(const std::string &name) : name_(name), t0_(std::chrono::high_resolution_clock::now())
    {
        std::cout << "[Stage-Begin] " << name_ << std::endl;
    }
    ~ScopedStageTimer()
    {
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0_).count();
        std::cout << "[Stage-End] " << name_ << " : " << sec << " s" << std::endl;
    }
};


//==============================================================================
// 说明：
// 1) 本算例仍读取 fluid.stl / inlet.stl / outlet.stl，但不再用 fluid.stl 的真实封闭几何生成流体；
//    而是根据三者的包围盒自动生成一个更大的 axis-aligned box，box 内全部生成流体粒子。
// 2) 程序自动生成一个外部 wall-shell STL，用于把流体限制在 box 内。
// 3) inlet.stl / outlet.stl 只在初始化时拟合为等效平面：后续不再逐粒子遍历三角形。
// 4) 输出 RegionTag 和 IsInternalParticle，方便在 ParaView 里筛选：
//      IsInternalParticle = 1：在由原始 fluid.stl 包围盒反推的 x 轴圆柱内；0：在扩展 box / reservoir 区域。
//      RegionTag = 1：内部主区域；2：入口质量流入控制层；3：出口自由压力层；
//                  4：外部扩展流体区；5：前端 x-min 近壁层。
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
    Real output_interval = 1.0e-3;

    // 分辨率：dp = 原始 fluid.stl 包围盒对角线 / reference_resolution_divisor。
    // 若包围盒粒子数过多，先调小到 70~90；若结果太粗，再调到 100~130。
    Real reference_resolution_divisor = 100.0;

    // 扩展层数，均以 dp 为单位。
    Real general_box_margin_layers = 3.0;
    Real inlet_extension_layers = 8.0;         // 入口外侧质量流入控制/粒子池厚度
    Real inlet_inner_control_layers = 2.0;     // 入口面内侧额外强制速度层
    Real inlet_lateral_margin_layers = 3.0;

    Real outlet_support_layers = 8.0;          // 出口外侧自由压力支撑层厚度
    Real outlet_inner_sample_layers = 3.0;     // 出口内侧压力采样层厚度
    Real outlet_lateral_margin_layers = 3.0;

    Real wall_thickness_layers = 3.0;          // 自动 box 壁面厚度
    Real box_confinement_epsilon_layers = 0.25;

    bool write_initial_output = true;
    bool compute_vorticity_for_output = false;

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
            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            Triangle tri;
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
                vertices.push_back(scale_ * Vecd(x, y, z));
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
            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            Triangle tri;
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
                vertices.push_back(scale_ * Vecd(x, y, z));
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
    Real *region_tag_;
    Real *control_layer_tag_;
    Real *is_internal_;
    Real *inside_original_bbox_;
    Real *original_cylinder_radial_ratio_;

    Vecd original_min_, original_max_;
    Vecd box_min_, box_max_;
    Vecd cylinder_center_;
    Real cylinder_radius_;
    Real cylinder_radius_with_margin_;
    Real particle_spacing_;

    FastPlanarSurfaceFromSTL &inlet_;
    FastPlanarSurfaceFromSTL &outlet_;
    Real inlet_outer_thickness_, inlet_inner_thickness_;
    Real outlet_outer_thickness_, outlet_inner_thickness_;
    Real front_layer_thickness_;

public:
    RegionTagging(FluidBody &fluid_body,
                  const Vecd &original_min, const Vecd &original_max,
                  const Vecd &box_min, const Vecd &box_max,
                  FastPlanarSurfaceFromSTL &inlet, FastPlanarSurfaceFromSTL &outlet,
                  Real inlet_outer_thickness, Real inlet_inner_thickness,
                  Real outlet_outer_thickness, Real outlet_inner_thickness,
                  Real front_layer_thickness,
                  Real particle_spacing)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          original_min_(original_min), original_max_(original_max),
          box_min_(box_min), box_max_(box_max),
          particle_spacing_(particle_spacing),
          inlet_(inlet), outlet_(outlet),
          inlet_outer_thickness_(inlet_outer_thickness), inlet_inner_thickness_(inlet_inner_thickness),
          outlet_outer_thickness_(outlet_outer_thickness), outlet_inner_thickness_(outlet_inner_thickness),
          front_layer_thickness_(front_layer_thickness)
    {
        // 当前验证模型是 x 方向圆柱：前端面取 x_min，后端沿 +x。
        // 不再用 STL 射线法判断“点是否在原始 fluid.stl 内部”，因为复杂/非流形 STL
        // 很容易把圆柱误判成 bbox。这里直接由 fluid.stl 的 bbox 反推解析圆柱：
        //   x in [xmin, xmax]
        //   (y-yc)^2 + (z-zc)^2 <= R^2
        cylinder_center_ = Real(0.5) * (original_min_ + original_max_);
        Real ry = Real(0.5) * (original_max_[1] - original_min_[1]);
        Real rz = Real(0.5) * (original_max_[2] - original_min_[2]);
        cylinder_radius_ = SMIN(ry, rz);
        cylinder_radius_with_margin_ = cylinder_radius_ + Real(0.25) * particle_spacing_;

        // ParaView 对 Real 标量的 Threshold 更稳定；筛选时仍然使用 1~1、2~2、3~3。
        particles_.registerStateVariable<Real>("RegionTag");
        particles_.registerStateVariable<Real>("ControlLayerTag");
        particles_.registerStateVariable<Real>("IsInternalParticle");
        particles_.registerStateVariable<Real>("InsideOriginalBBox");
        particles_.registerStateVariable<Real>("OriginalCylinderRadialRatio");

        region_tag_ = particles_.getVariableDataByName<Real>("RegionTag");
        control_layer_tag_ = particles_.getVariableDataByName<Real>("ControlLayerTag");
        is_internal_ = particles_.getVariableDataByName<Real>("IsInternalParticle");
        inside_original_bbox_ = particles_.getVariableDataByName<Real>("InsideOriginalBBox");
        original_cylinder_radial_ratio_ =
            particles_.getVariableDataByName<Real>("OriginalCylinderRadialRatio");

        std::cout << std::fixed << std::setprecision(9)
                  << "[OriginalCylinderTag] axis=x"
                  << ", x_min=" << original_min_[0]
                  << ", x_max=" << original_max_[0]
                  << ", center_y=" << cylinder_center_[1]
                  << ", center_z=" << cylinder_center_[2]
                  << ", radius=" << cylinder_radius_
                  << ", radius_with_margin=" << cylinder_radius_with_margin_
                  << std::endl;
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

            Real dy = x[1] - cylinder_center_[1];
            Real dz = x[2] - cylinder_center_[2];
            Real r = std::sqrt(dy * dy + dz * dz);
            original_cylinder_radial_ratio_[i] =
                cylinder_radius_ > TinyReal ? r / cylinder_radius_ : Real(0.0);

            bool internal = insideOriginalAxisXCylinder(x, r);

            inside_original_bbox_[i] = in_bbox ? Real(1.0) : Real(0.0);
            is_internal_[i] = internal ? Real(1.0) : Real(0.0);
            if (in_bbox) ++bbox_count;
            if (internal) ++internal_count;

            // RegionTag 只表达“是否属于原始圆柱主流体域”：
            //   1 = 原始圆柱内部；
            //   4 = 扩展 box 外部流体。
            // 入口、出口、前端层单独写入 ControlLayerTag，避免把圆柱主区域切碎。
            Real region_tag = internal ? Real(1.0) : Real(4.0);
            Real layer_tag = Real(0.0);

            auto qi = inlet_.query(x);
            if (qi.inside_lateral_extent &&
                qi.signed_inward_distance >= -inlet_outer_thickness_ &&
                qi.signed_inward_distance <= inlet_inner_thickness_)
            {
                layer_tag = Real(2.0);
                ++inlet_count;
            }

            auto qo = outlet_.query(x);
            if (qo.inside_lateral_extent &&
                qo.signed_inward_distance >= -outlet_outer_thickness_ &&
                qo.signed_inward_distance <= outlet_inner_thickness_)
            {
                layer_tag = Real(3.0);
                ++outlet_count;
            }

            if (x[0] <= box_min_[0] + front_layer_thickness_)
            {
                layer_tag = Real(5.0);
                ++front_count;
            }

            region_tag_[i] = region_tag;
            control_layer_tag_[i] = layer_tag;
        }

        std::cout << "[RegionTagging] total=" << total
                  << ", inside_original_cylinder=" << internal_count
                  << ", inside_original_bbox=" << bbox_count
                  << ", inlet_layer=" << inlet_count
                  << ", outlet_layer=" << outlet_count
                  << ", front_layer=" << front_count
                  << std::endl;
    }

private:
    bool insideOriginalAxisXCylinder(const Vecd &x, Real radial_distance) const
    {
        Real x_margin = Real(0.25) * particle_spacing_;
        if (x[0] < original_min_[0] - x_margin ||
            x[0] > original_max_[0] + x_margin)
            return false;
        return radial_distance <= cylinder_radius_with_margin_;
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


//==============================================================================
// 有限物理计算域版本：fluid.stl + inlet/outlet 外延棱柱，而不是整包围盒全流体。
// 这能避免“筛选看到圆柱，但实际计算是在长方体全流体里完成”的非物理耦合。
//==============================================================================

static std::array<Vecd, 8> orientedPrismVertices(const FastPlanarSurfaceFromSTL &s,
                                                  Real d_min, Real d_max)
{
    // d 为 signed_inward_distance，d<0 在入口/出口外侧，d>0 在原始流体内部侧。
    Real u0 = s.uMin();
    Real u1 = s.uMax();
    Real v0 = s.vMin();
    Real v1 = s.vMax();
    const Vecd &C = s.center();
    const Vecd &t1 = s.tangent1();
    const Vecd &t2 = s.tangent2();
    const Vecd &n = s.inwardNormal();

    std::array<Vecd, 8> p;
    p[0] = C + u0 * t1 + v0 * t2 + d_min * n;
    p[1] = C + u1 * t1 + v0 * t2 + d_min * n;
    p[2] = C + u1 * t1 + v1 * t2 + d_min * n;
    p[3] = C + u0 * t1 + v1 * t2 + d_min * n;
    p[4] = C + u0 * t1 + v0 * t2 + d_max * n;
    p[5] = C + u1 * t1 + v0 * t2 + d_max * n;
    p[6] = C + u1 * t1 + v1 * t2 + d_max * n;
    p[7] = C + u0 * t1 + v1 * t2 + d_max * n;
    return p;
}

static void addOrientedPrismTriangles(const std::array<Vecd, 8> &p, std::vector<TriOut> &tris)
{
    auto add = [&](int a, int b, int c) { tris.push_back({p[a], p[b], p[c]}); };
    // d_min face
    add(0, 2, 1); add(0, 3, 2);
    // d_max face
    add(4, 5, 6); add(4, 6, 7);
    // side faces
    add(0, 1, 5); add(0, 5, 4);
    add(1, 2, 6); add(1, 6, 5);
    add(2, 3, 7); add(2, 7, 6);
    add(3, 0, 4); add(3, 4, 7);
}

static void writeOrientedPrismSTL(const std::string &filename,
                                   const std::string &solid_name,
                                   const FastPlanarSurfaceFromSTL &surface,
                                   Real d_min, Real d_max)
{
    std::vector<TriOut> tris;
    auto p = orientedPrismVertices(surface, d_min, d_max);
    addOrientedPrismTriangles(p, tris);
    writeAsciiSTL(filename, solid_name, tris);
}

static void includeVerticesInBounds(const std::array<Vecd, 8> &p, Vecd &bmin, Vecd &bmax)
{
    for (const auto &x : p)
    {
        for (int k = 0; k < Dimensions; ++k)
        {
            bmin[k] = std::min(bmin[k], x[k]);
            bmax[k] = std::max(bmax[k], x[k]);
        }
    }
}

class PhysicalUnionFluidShape : public ComplexShape
{
public:
    PhysicalUnionFluidShape(const std::string &shape_name,
                            const std::string &fluid_stl, Real fluid_scale,
                            const std::string &inlet_buffer_stl,
                            const std::string &outlet_buffer_stl)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(fluid_stl, translation, fluid_scale);
        add<TriangleMeshShapeSTL>(inlet_buffer_stl, translation, Real(1.0));
        add<TriangleMeshShapeSTL>(outlet_buffer_stl, translation, Real(1.0));
    }
};

class PhysicalUnionWallShape : public ComplexShape
{
public:
    PhysicalUnionWallShape(const std::string &shape_name,
                           const std::string &outer_box_stl,
                           const std::string &fluid_stl, Real fluid_scale,
                           const std::string &inlet_buffer_stl,
                           const std::string &outlet_buffer_stl)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(outer_box_stl, translation, Real(1.0));
        subtract<TriangleMeshShapeSTL>(fluid_stl, translation, fluid_scale);
        subtract<TriangleMeshShapeSTL>(inlet_buffer_stl, translation, Real(1.0));
        subtract<TriangleMeshShapeSTL>(outlet_buffer_stl, translation, Real(1.0));
    }
};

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
    Real outlet_lateral_margin = CaseParam::outlet_lateral_margin_layers * global_resolution;
    Real general_margin = std::max(margin_param, CaseParam::general_box_margin_layers * global_resolution);
    Real wall_thickness = CaseParam::wall_thickness_layers * global_resolution;

    Vecd bulk_reference = 0.5 * (original_min + original_max);
    FastPlanarSurfaceFromSTL inlet_surface(inlet_surface_stl, length_scale, bulk_reference, inlet_lateral_margin);
    FastPlanarSurfaceFromSTL outlet_surface(outlet_surface_stl, length_scale, bulk_reference, outlet_lateral_margin);

    // 关键修正：不再把整个扩展 bbox 填满流体。
    // 实际流体域 = 原始 fluid.stl + 入口外延加速层 + 出口自由压力支撑层。
    // 这样被筛选出来的圆柱区域才是物理计算域的一部分，而不是在长方体全流体里被动截取出来的显示区域。
    const std::string generated_inlet_buffer_stl = "./generated_inlet_buffer_prism.stl";
    const std::string generated_outlet_buffer_stl = "./generated_outlet_buffer_prism.stl";
    const std::string generated_outer_box_stl = "./generated_outer_wall_box.stl";

    writeOrientedPrismSTL(generated_inlet_buffer_stl, "inlet_buffer_prism",
                          inlet_surface, -inlet_outer_thickness, inlet_inner_thickness);
    writeOrientedPrismSTL(generated_outlet_buffer_stl, "outlet_buffer_prism",
                          outlet_surface, -outlet_outer_thickness, outlet_inner_thickness);

    Vecd domain_min = componentMin(componentMin(fluid_bbox.first, inlet_bbox.first), outlet_bbox.first);
    Vecd domain_max = componentMax(componentMax(fluid_bbox.second, inlet_bbox.second), outlet_bbox.second);
    includeVerticesInBounds(orientedPrismVertices(inlet_surface, -inlet_outer_thickness, inlet_inner_thickness), domain_min, domain_max);
    includeVerticesInBounds(orientedPrismVertices(outlet_surface, -outlet_outer_thickness, outlet_inner_thickness), domain_min, domain_max);

    Vecd outer_min = domain_min - (wall_thickness + general_margin) * Vecd::Ones();
    Vecd outer_max = domain_max + (wall_thickness + general_margin) * Vecd::Ones();
    writeBoxSTL(generated_outer_box_stl, outer_min, outer_max);

    // 用于 RegionTag 和诊断，不再代表实际流体生成域。
    Vecd display_box_min = domain_min;
    Vecd display_box_max = domain_max;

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

    Vecd system_min = outer_min - general_margin * Vecd::Ones();
    Vecd system_max = outer_max + general_margin * Vecd::Ones();

    std::cout << std::fixed << std::setprecision(9)
              << "[Geometry] original fluid bbox min=(" << original_min[0] << ", " << original_min[1] << ", " << original_min[2] << ")\n"
              << "[Geometry] original fluid bbox max=(" << original_max[0] << ", " << original_max[1] << ", " << original_max[2] << ")\n"
              << "[Geometry] physical union domain min=(" << domain_min[0] << ", " << domain_min[1] << ", " << domain_min[2] << ")\n"
              << "[Geometry] physical union domain max=(" << domain_max[0] << ", " << domain_max[1] << ", " << domain_max[2] << ")\n"
              << "[Geometry] outer wall box min=(" << outer_min[0] << ", " << outer_min[1] << ", " << outer_min[2] << ")\n"
              << "[Geometry] outer wall box max=(" << outer_max[0] << ", " << outer_max[1] << ", " << outer_max[2] << ")\n"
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
              << ", sample_inner_thickness=" << outlet_inner_thickness << "\n"
              << "[Fluid] rho0=" << CaseParam::rho_f
              << ", p0_gauge=" << CaseParam::initial_pressure
              << ", p_abs_offset=" << CaseParam::chamber_absolute_pressure_offset
              << ", c_f=" << c_f
              << ", rho_initial=" << rho_initial
              << ", advection_U_ref=" << advection_reference_velocity << std::endl;

    SPHSystem system(BoundingBoxd(system_min, system_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<PhysicalUnionFluidShape>("PhysicalUnionFluidShape",
                                                           fluid_stl, length_scale,
                                                           generated_inlet_buffer_stl,
                                                           generated_outlet_buffer_stl);
    auto wall_shape = makeShared<PhysicalUnionWallShape>("PhysicalUnionWallShape",
                                                         generated_outer_box_stl,
                                                         fluid_stl, length_scale,
                                                         generated_inlet_buffer_stl,
                                                         generated_outlet_buffer_stl);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    {
        ScopedStageTimer timer("generate fluid particles in physical union domain");
        fluid_body.generateParticles<BaseParticles, Lattice>();
    }

    wall_body.defineMaterial<Solid>();
    {
        ScopedStageTimer timer("generate wall particles around physical union domain");
        wall_body.generateParticles<BaseParticles, Lattice>();
    }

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
    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);

    UniformInitialPressureField initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    PlanarMassFlowInletCondition inlet_condition(fluid_body, inlet_surface,
                                                 inlet_outer_thickness, inlet_inner_thickness,
                                                 inlet_mean_normal_speed, CaseParam::inlet_ramp_time,
                                                 CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    PlanarFreePressureOutletCondition outlet_condition(fluid_body, outlet_surface,
                                                       outlet_inner_thickness, outlet_outer_thickness,
                                                       0.25,
                                                       CaseParam::initial_pressure, rho_initial);

    RegionTagging region_tagger(fluid_body,
                                original_min, original_max,
                                display_box_min, display_box_max,
                                inlet_surface, outlet_surface,
                                inlet_outer_thickness, inlet_inner_thickness,
                                outlet_outer_thickness, outlet_inner_thickness,
                                2.0 * global_resolution,
                                global_resolution);

    LayerDiagnostics diagnostics(fluid_body, inlet_surface, outlet_surface,
                                 inlet_outer_thickness, inlet_inner_thickness,
                                 outlet_outer_thickness, outlet_inner_thickness);

    BodyStatesRecordingToVtp write_result(fluid_body);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    write_result.addToWrite<Real>(fluid_body, "RegionTag");
    write_result.addToWrite<Real>(fluid_body, "ControlLayerTag");
    write_result.addToWrite<Real>(fluid_body, "IsInternalParticle");
    write_result.addToWrite<Real>(fluid_body, "InsideOriginalBBox");
    write_result.addToWrite<Real>(fluid_body, "OriginalCylinderRadialRatio");

    {
        ScopedStageTimer timer("initialize system cell linked lists");
        system.initializeSystemCellLinkedLists();
    }
    {
        ScopedStageTimer timer("initialize system configurations");
        system.initializeSystemConfigurations();
    }
    {
        ScopedStageTimer timer("compute wall normal direction");
        wall_normal_direction.exec();
    }

    initialize_pressure.exec();
    inlet_condition.exec(0.0);
    outlet_condition.exec(0.0);
    {
        ScopedStageTimer timer("initial region tagging");
        region_tagger.exec();
    }

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    size_t output_index = 0;
    if (CaseParam::write_initial_output)
    {
        ScopedStageTimer timer("write initial fluid VTP");
        write_result.writeToFile(output_index);
    }

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
        {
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

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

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
            }

            number_of_iterations++;
        }

        if (CaseParam::compute_vorticity_for_output)
        {
            compute_vorticity.exec();
        }
        region_tagger.exec();
        ++output_index;
        {
            ScopedStageTimer timer("write fluid VTP");
            write_result.writeToFile(output_index);
        }
    }

    return 0;
}
