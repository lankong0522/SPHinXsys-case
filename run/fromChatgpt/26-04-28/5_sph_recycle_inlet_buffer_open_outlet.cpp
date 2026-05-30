#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace SPH;

//==============================================================================
//  三 STL 入口/出口粒子回收验证版
//------------------------------------------------------------------------------
//  输入：
//      fluid.stl   : 封闭流体域 STL，用于真实主流体域；
//      inlet.stl   : 非封闭入口表面 STL，用于生成入口外侧 buffer 和入口速度方向；
//      outlet.stl  : 非封闭出口表面 STL，用于生成出口外侧自由压力 buffer 和回收判断。
//
//  计算域：
//      fluid domain = fluid.stl + inlet 外侧 reservoir/buffer + outlet 外侧 support/recycle buffer
//      wall domain  = outer box - fluid domain
//
//  粒子策略：
//      不删除粒子，不 createRealParticleFrom；
//      出口粒子流出到 outlet recycle 区后，直接移动到入口外侧 reservoir 后部槽位；
//      回收粒子重置为入口初始压力/密度/速度，随后由入口 buffer 加速。
//
//  压力策略：
//      内部 Pressure 为表压/扰动压力；AbsolutePressure = Pressure + absolute_pressure_offset；
//      出口采用自由压力：出口内侧采样层平均压力/密度 -> 出口外侧支撑层。
//==============================================================================

namespace CaseParam
{
    // -------- 流体物性与入口控制 --------
    Real rho_f = 5.5;                         // kg/m^3
    Real mu_f = 1.2e-4;                       // Pa*s

    // 若 inlet_mass_flow_rate > 0，用质量流量反算平均法向速度；否则用 fallback_mean_normal_speed。
    Real fallback_mean_normal_speed = 1.0;    // m/s，低速验证先用 1；稳定后再逐步提高
    Real inlet_mass_flow_rate = 0.0;          // kg/s

    // WCSPH 内部建议使用表压/扰动压力，绝对压力只作为输出偏置。
    Real initial_gauge_pressure = 0.0;        // Pa
    Real absolute_pressure_offset = 5.0e6;    // Pa，仅用于输出 AbsolutePressure

    Real sound_speed_ratio = 10.0;
    Real minimum_sound_speed = 800.0;         // 低速验证时不要让 c_f 跟着 U 降到很小
    Real reference_velocity_for_dt = 10.0;

    Real inlet_ramp_time = 2.0e-3;
    Real end_time = 5.0e-2;
    Real output_interval = 1.0e-3;

    // dp = fluid.stl bbox 对角线 / reference_resolution_divisor
    Real reference_resolution_divisor = 100.0;

    // -------- 入口 buffer / 出口 buffer 尺寸，单位为 dp 层数 --------
    Real inlet_outer_buffer_layers = 8.0;     // 入口外侧 reservoir 厚度
    Real inlet_inner_control_layers = 2.0;    // 入口面内侧速度控制层
    Real inlet_lateral_margin_layers = 2.0;   // 入口横向外扩
    int inlet_slot_layers = 5;                // 回收槽位层数，位于入口外侧后部

    Real outlet_inner_sample_layers = 3.0;    // 出口内侧采样层
    Real outlet_support_layers = 6.0;         // 出口外侧自由压力支撑层
    Real outlet_recycle_extra_layers = 3.0;   // 支撑层之后的回收触发余量
    Real outlet_lateral_margin_layers = 2.0;

    Real outer_box_margin_layers = 3.0;       // 自动 wall 外包围盒额外裕量
    Real wall_thickness_layers = 3.0;

    // 回收保护：避免把出口缓冲区内静止初始粒子立刻搬到入口
    Real recycle_min_outward_speed_ratio = 0.02;
    int recycle_max_slot_trials = 300;
    Real slot_occupancy_radius_ratio = 0.65;
    Real recycled_initial_speed_factor = 0.30;

    // 稳定性保护。正式结果若不希望限速，可设为 false。
    bool enable_velocity_limiter = true;
    Real max_velocity_limit = 20.0;           // 低速验证阶段的保护值

    bool compute_vorticity_for_output = false;
    int sorting_interval = 100;
    int screen_output_interval = 20;
}

//==============================================================================
//  小工具
//==============================================================================

struct ScopedStageTimer
{
    std::string name_;
    std::chrono::high_resolution_clock::time_point t0_;
    explicit ScopedStageTimer(const std::string &name)
        : name_(name), t0_(std::chrono::high_resolution_clock::now())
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

template <class Kernel, class Index>
static inline std::pair<Vec3d, Vec3d> scaledBoundingBox(const SurfaceMesh<Kernel, Index> &mesh, Real scale)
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
        if (p[k] < bmin[k] || p[k] > bmax[k]) return false;
    return true;
}

//==============================================================================
//  STL surface loading and open-surface field
//==============================================================================

namespace geom
{
struct Triangle
{
    Vecd a, b, c;
    Vecd normal; // 已按 reference_point 统一为 inward normal
};

static inline Vecd closestPointOnTriangle(const Vecd &p, const Triangle &tri)
{
    const Vecd &a = tri.a;
    const Vecd &b = tri.b;
    const Vecd &c = tri.c;

    Vecd ab = b - a;
    Vecd ac = c - a;
    Vecd ap = p - a;

    Real d1 = ab.dot(ap);
    Real d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    Vecd bp = p - b;
    Real d3 = ab.dot(bp);
    Real d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    Real vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
    {
        Real v = d1 / (d1 - d3);
        return a + v * ab;
    }

    Vecd cp = p - c;
    Real d5 = ab.dot(cp);
    Real d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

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
    return a + ab * v + ac * w;
}

class OpenSurfaceSTL
{
public:
    struct Query
    {
        Vecd closest_point;
        Vecd inward_normal;
        Real signed_inward_distance;
        Real squared_distance;
        bool inside_lateral_extent;
    };

private:
    std::vector<Triangle> triangles_;
    Vecd center_;
    Vecd inward_normal_;
    Vecd tangent1_;
    Vecd tangent2_;
    Real u_min_, u_max_, v_min_, v_max_;
    Real area_;
    Real scale_;
    Vecd bmin_, bmax_;

public:
    OpenSurfaceSTL(const std::string &filename, Real scale, const Vecd &reference_point)
        : center_(Vecd::Zero()), inward_normal_(Vecd(1.0, 0.0, 0.0)),
          tangent1_(Vecd(0.0, 1.0, 0.0)), tangent2_(Vecd(0.0, 0.0, 1.0)),
          u_min_(0.0), u_max_(0.0), v_min_(0.0), v_max_(0.0), area_(0.0), scale_(scale)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok) ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
            throw std::runtime_error("Failed to load open surface STL: " + filename);

        orientNormals(reference_point);
        buildPlaneFrame();

        std::cout << "[OpenSurface] file=" << filename
                  << ", triangles=" << triangles_.size()
                  << ", area=" << area_
                  << ", center=(" << center_[0] << ", " << center_[1] << ", " << center_[2] << ")"
                  << ", inward_n=(" << inward_normal_[0] << ", " << inward_normal_[1] << ", " << inward_normal_[2] << ")"
                  << std::endl;
    }

    const std::vector<Triangle>& triangles() const { return triangles_; }
    const Vecd& center() const { return center_; }
    const Vecd& inwardNormal() const { return inward_normal_; }
    const Vecd& tangent1() const { return tangent1_; }
    const Vecd& tangent2() const { return tangent2_; }
    Real uMin() const { return u_min_; }
    Real uMax() const { return u_max_; }
    Real vMin() const { return v_min_; }
    Real vMax() const { return v_max_; }
    Real area() const { return area_; }

    bool insideExpandedSurfaceBox(const Vecd &p, Real margin) const
    {
        Vecd m = margin * Vecd::Ones();
        return insideBox(p, bmin_ - m, bmax_ + m);
    }

    void planeCoordinates(const Vecd &p, Real &d, Real &u, Real &v) const
    {
        Vecd r = p - center_;
        d = inward_normal_.dot(r);
        u = tangent1_.dot(r);
        v = tangent2_.dot(r);
    }

    bool insideLateralByPlane(const Vecd &p, Real lateral_margin) const
    {
        Real d = 0.0, u = 0.0, v = 0.0;
        planeCoordinates(p, d, u, v);
        return u >= u_min_ - lateral_margin && u <= u_max_ + lateral_margin &&
               v >= v_min_ - lateral_margin && v <= v_max_ + lateral_margin;
    }

    Query queryNearest(const Vecd &p) const
    {
        size_t best_id = 0;
        Vecd best_point = Vecd::Zero();
        Real best_d2 = std::numeric_limits<Real>::max();
        for (size_t i = 0; i < triangles_.size(); ++i)
        {
            Vecd cp = closestPointOnTriangle(p, triangles_[i]);
            Real d2 = (p - cp).squaredNorm();
            if (d2 < best_d2)
            {
                best_d2 = d2;
                best_id = i;
                best_point = cp;
            }
        }

        Query q;
        q.closest_point = best_point;
        q.inward_normal = triangles_[best_id].normal;
        q.squared_distance = best_d2;
        q.signed_inward_distance = q.inward_normal.dot(p - best_point);
        q.inside_lateral_extent = insideLateralByPlane(p, Real(0.0));
        return q;
    }

private:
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
            if (!ifs) return false;

            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            Triangle tri;
            tri.a = scale_ * Vecd(v10, v11, v12);
            tri.b = scale_ * Vecd(v20, v21, v22);
            tri.c = scale_ * Vecd(v30, v31, v32);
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
                std::string tag;
                Real nx = 0.0, ny = 0.0, nz = 0.0;
                ss >> tag >> nx >> ny >> nz;
                current_normal = safeNormalize(Vecd(nx, ny, nz));
                vertices.clear();
            }
            else if (key == "vertex")
            {
                Real x = 0.0, y = 0.0, z = 0.0;
                ss >> x >> y >> z;
                vertices.push_back(scale_ * Vecd(x, y, z));
            }
            else if (key == "endfacet")
            {
                if (vertices.size() == 3)
                {
                    Triangle tri;
                    tri.a = vertices[0];
                    tri.b = vertices[1];
                    tri.c = vertices[2];
                    Vecd geom_n = (tri.b - tri.a).cross(tri.c - tri.a);
                    tri.normal = safeNormalize(current_normal.norm() > TinyReal ? current_normal : geom_n);
                    triangles_.push_back(tri);
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }

    void orientNormals(const Vecd &reference_point)
    {
        for (auto &tri : triangles_)
        {
            Vecd centroid = (tri.a + tri.b + tri.c) / 3.0;
            if (tri.normal.dot(reference_point - centroid) < 0.0) tri.normal = -tri.normal;
        }
    }

    void buildPlaneFrame()
    {
        area_ = 0.0;
        center_ = Vecd::Zero();
        Vecd normal_sum = Vecd::Zero();
        bmin_ = std::numeric_limits<Real>::max() * Vecd::Ones();
        bmax_ = -std::numeric_limits<Real>::max() * Vecd::Ones();

        for (const auto &tri : triangles_)
        {
            Vecd cr = (tri.b - tri.a).cross(tri.c - tri.a);
            Real tri_area = 0.5 * cr.norm();
            Vecd tri_center = (tri.a + tri.b + tri.c) / 3.0;
            area_ += tri_area;
            center_ += tri_area * tri_center;
            normal_sum += tri_area * tri.normal;

            const Vecd verts[3] = {tri.a, tri.b, tri.c};
            for (const auto &x : verts)
            {
                bmin_ = componentMin(bmin_, x);
                bmax_ = componentMax(bmax_, x);
            }
        }
        if (area_ <= TinyReal) throw std::runtime_error("OpenSurfaceSTL area <= 0");
        center_ /= area_;
        inward_normal_ = safeNormalize(normal_sum);

        Vecd tmp = std::fabs(inward_normal_[0]) < Real(0.8) ? Vecd(1.0, 0.0, 0.0) : Vecd(0.0, 1.0, 0.0);
        tangent1_ = safeNormalize(inward_normal_.cross(tmp));
        tangent2_ = safeNormalize(inward_normal_.cross(tangent1_));

        u_min_ = v_min_ = std::numeric_limits<Real>::max();
        u_max_ = v_max_ = -std::numeric_limits<Real>::max();
        for (const auto &tri : triangles_)
        {
            const Vecd verts[3] = {tri.a, tri.b, tri.c};
            for (const auto &x : verts)
            {
                Vecd r = x - center_;
                Real u = tangent1_.dot(r);
                Real v = tangent2_.dot(r);
                u_min_ = std::min(u_min_, u);
                u_max_ = std::max(u_max_, u);
                v_min_ = std::min(v_min_, v);
                v_max_ = std::max(v_max_, v);
            }
        }
    }
};
} // namespace geom

//==============================================================================
//  生成简单 STL：入口/出口 buffer 棱柱、外包围盒
//==============================================================================

static inline Vecd pointFromLocal(const geom::OpenSurfaceSTL &s, Real u, Real v, Real d)
{
    return s.center() + u * s.tangent1() + v * s.tangent2() + d * s.inwardNormal();
}

static void writeTriangleAscii(std::ofstream &ofs, const Vecd &normal, const Vecd &a, const Vecd &b, const Vecd &c)
{
    ofs << "  facet normal " << normal[0] << " " << normal[1] << " " << normal[2] << "\n";
    ofs << "    outer loop\n";
    ofs << "      vertex " << a[0] << " " << a[1] << " " << a[2] << "\n";
    ofs << "      vertex " << b[0] << " " << b[1] << " " << b[2] << "\n";
    ofs << "      vertex " << c[0] << " " << c[1] << " " << c[2] << "\n";
    ofs << "    endloop\n";
    ofs << "  endfacet\n";
}

static void addOrientedTriangle(std::ofstream &ofs, const Vecd &target_normal, const Vecd &a, const Vecd &b, const Vecd &c)
{
    Vecd n = safeNormalize((b - a).cross(c - a), target_normal);
    if (n.dot(target_normal) < 0.0)
        writeTriangleAscii(ofs, target_normal, a, c, b);
    else
        writeTriangleAscii(ofs, target_normal, a, b, c);
}

static void addQuad(std::ofstream &ofs, const Vecd &normal, const Vecd &a, const Vecd &b, const Vecd &c, const Vecd &d)
{
    addOrientedTriangle(ofs, normal, a, b, c);
    addOrientedTriangle(ofs, normal, a, c, d);
}

static void writeOrientedSurfacePrismSTL(const std::string &filename,
                                         const geom::OpenSurfaceSTL &surface,
                                         Real d_min, Real d_max,
                                         Real lateral_margin)
{
    Real u0 = surface.uMin() - lateral_margin;
    Real u1 = surface.uMax() + lateral_margin;
    Real v0 = surface.vMin() - lateral_margin;
    Real v1 = surface.vMax() + lateral_margin;

    Vecd p000 = pointFromLocal(surface, u0, v0, d_min);
    Vecd p100 = pointFromLocal(surface, u1, v0, d_min);
    Vecd p110 = pointFromLocal(surface, u1, v1, d_min);
    Vecd p010 = pointFromLocal(surface, u0, v1, d_min);
    Vecd p001 = pointFromLocal(surface, u0, v0, d_max);
    Vecd p101 = pointFromLocal(surface, u1, v0, d_max);
    Vecd p111 = pointFromLocal(surface, u1, v1, d_max);
    Vecd p011 = pointFromLocal(surface, u0, v1, d_max);

    const Vecd &e1 = surface.tangent1();
    const Vecd &e2 = surface.tangent2();
    const Vecd &e3 = surface.inwardNormal();

    std::ofstream ofs(filename);
    if (!ofs) throw std::runtime_error("Cannot write STL: " + filename);
    ofs << "solid oriented_prism\n";
    addQuad(ofs, -e3, p000, p100, p110, p010); // d_min face
    addQuad(ofs,  e3, p001, p011, p111, p101); // d_max face
    addQuad(ofs, -e1, p000, p010, p011, p001); // u_min
    addQuad(ofs,  e1, p100, p101, p111, p110); // u_max
    addQuad(ofs, -e2, p000, p001, p101, p100); // v_min
    addQuad(ofs,  e2, p010, p110, p111, p011); // v_max
    ofs << "endsolid oriented_prism\n";
}

static void writeAxisAlignedBoxSTL(const std::string &filename, const Vecd &bmin, const Vecd &bmax)
{
    Vecd p000(bmin[0], bmin[1], bmin[2]);
    Vecd p100(bmax[0], bmin[1], bmin[2]);
    Vecd p110(bmax[0], bmax[1], bmin[2]);
    Vecd p010(bmin[0], bmax[1], bmin[2]);
    Vecd p001(bmin[0], bmin[1], bmax[2]);
    Vecd p101(bmax[0], bmin[1], bmax[2]);
    Vecd p111(bmax[0], bmax[1], bmax[2]);
    Vecd p011(bmin[0], bmax[1], bmax[2]);

    std::ofstream ofs(filename);
    if (!ofs) throw std::runtime_error("Cannot write STL: " + filename);
    ofs << "solid box\n";
    addQuad(ofs, Vecd( 0.0,  0.0, -1.0), p000, p010, p110, p100);
    addQuad(ofs, Vecd( 0.0,  0.0,  1.0), p001, p101, p111, p011);
    addQuad(ofs, Vecd(-1.0,  0.0,  0.0), p000, p001, p011, p010);
    addQuad(ofs, Vecd( 1.0,  0.0,  0.0), p100, p110, p111, p101);
    addQuad(ofs, Vecd( 0.0, -1.0,  0.0), p000, p100, p101, p001);
    addQuad(ofs, Vecd( 0.0,  1.0,  0.0), p010, p011, p111, p110);
    ofs << "endsolid box\n";
}

//==============================================================================
//  Shape definitions
//==============================================================================

class UnionFluidShape : public ComplexShape
{
public:
    UnionFluidShape(const std::string &shape_name,
                    const std::string &fluid_stl,
                    Real fluid_scale,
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

class AutoWallShape : public ComplexShape
{
public:
    AutoWallShape(const std::string &shape_name,
                  const std::string &outer_box_stl,
                  const std::string &fluid_stl,
                  Real fluid_scale,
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

//==============================================================================
//  输出变量管理
//==============================================================================

class DerivedOutputVariables
{
private:
    BaseParticles &particles_;
    Vecd *vel_;
    Real *p_;
    Real *speed_;
    Real *abs_p_;
    Real absolute_offset_;

public:
    DerivedOutputVariables(FluidBody &body, Real absolute_offset)
        : particles_(body.getBaseParticles()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          absolute_offset_(absolute_offset)
    {
        particles_.registerStateVariable<Real>("Speed");
        particles_.registerStateVariable<Real>("AbsolutePressure");
        speed_ = particles_.getVariableDataByName<Real>("Speed");
        abs_p_ = particles_.getVariableDataByName<Real>("AbsolutePressure");
    }

    void exec()
    {
        const size_t n = particles_.TotalRealParticles();
        for (size_t i = 0; i < n; ++i)
        {
            speed_[i] = vel_[i].norm();
            abs_p_[i] = p_[i] + absolute_offset_;
        }
    }
};

class ParticleRegionTagging
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Real *region_tag_;
    Real *control_tag_;
    geom::OpenSurfaceSTL &inlet_;
    geom::OpenSurfaceSTL &outlet_;
    Vecd fluid_bbox_min_;
    Vecd fluid_bbox_max_;
    Real inlet_outer_thickness_;
    Real inlet_inner_thickness_;
    Real outlet_inner_thickness_;
    Real outlet_outer_thickness_;
    Real lateral_margin_;

public:
    ParticleRegionTagging(FluidBody &body,
                          geom::OpenSurfaceSTL &inlet,
                          geom::OpenSurfaceSTL &outlet,
                          const Vecd &fluid_bbox_min,
                          const Vecd &fluid_bbox_max,
                          Real inlet_outer_thickness,
                          Real inlet_inner_thickness,
                          Real outlet_inner_thickness,
                          Real outlet_outer_thickness,
                          Real lateral_margin)
        : particles_(body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          inlet_(inlet), outlet_(outlet),
          fluid_bbox_min_(fluid_bbox_min), fluid_bbox_max_(fluid_bbox_max),
          inlet_outer_thickness_(inlet_outer_thickness), inlet_inner_thickness_(inlet_inner_thickness),
          outlet_inner_thickness_(outlet_inner_thickness), outlet_outer_thickness_(outlet_outer_thickness),
          lateral_margin_(lateral_margin)
    {
        particles_.registerStateVariable<Real>("RegionTag");
        particles_.registerStateVariable<Real>("ControlLayerTag");
        region_tag_ = particles_.getVariableDataByName<Real>("RegionTag");
        control_tag_ = particles_.getVariableDataByName<Real>("ControlLayerTag");
    }

    void exec()
    {
        const size_t n = particles_.TotalRealParticles();
        size_t inlet_count = 0, outlet_count = 0, bbox_count = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const Vecd &x = pos_[i];
            bool inside_original_bbox = insideBox(x, fluid_bbox_min_, fluid_bbox_max_);
            region_tag_[i] = inside_original_bbox ? Real(1.0) : Real(4.0);
            if (inside_original_bbox) ++bbox_count;

            control_tag_[i] = Real(0.0);
            Real d = 0.0, u = 0.0, v = 0.0;
            inlet_.planeCoordinates(x, d, u, v);
            if (inlet_.insideLateralByPlane(x, lateral_margin_) && d >= -inlet_outer_thickness_ && d <= inlet_inner_thickness_)
            {
                control_tag_[i] = Real(2.0);
                ++inlet_count;
            }

            outlet_.planeCoordinates(x, d, u, v);
            if (outlet_.insideLateralByPlane(x, lateral_margin_) && d >= -outlet_outer_thickness_ && d <= outlet_inner_thickness_)
            {
                control_tag_[i] = Real(3.0);
                ++outlet_count;
            }
        }
        std::cout << "[RegionTagging] total=" << n
                  << ", inside_original_bbox=" << bbox_count
                  << ", inlet_layer=" << inlet_count
                  << ", outlet_layer=" << outlet_count << std::endl;
    }
};

//==============================================================================
//  初始压力/密度
//==============================================================================

class UniformGaugePressureInitialization
{
private:
    BaseParticles &particles_;
    Real *rho_;
    Real *p_;
    Real rho0_;
    Real c0_;
    Real p0_;

public:
    UniformGaugePressureInitialization(FluidBody &body, Real rho0, Real c0, Real p0)
        : particles_(body.getBaseParticles()),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho0_(rho0), c0_(c0), p0_(p0) {}

    void exec()
    {
        Real rho_init = rho0_ + p0_ / (c0_ * c0_);
        const size_t n = particles_.TotalRealParticles();
        for (size_t i = 0; i < n; ++i)
        {
            rho_[i] = rho_init;
            p_[i] = p0_;
        }
    }
};

//==============================================================================
//  入口速度 / 质量流量控制
//==============================================================================

class InletBufferVelocityCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    geom::OpenSurfaceSTL &surface_;
    Real target_speed_;
    Real ramp_time_;
    Real outer_thickness_;
    Real inner_thickness_;
    Real lateral_margin_;
    Real rho0_;
    Real c0_;
    Real p0_;
    Real *physical_time_;

public:
    InletBufferVelocityCondition(FluidBody &body,
                                 geom::OpenSurfaceSTL &surface,
                                 Real target_speed,
                                 Real ramp_time,
                                 Real outer_thickness,
                                 Real inner_thickness,
                                 Real lateral_margin,
                                 Real rho0,
                                 Real c0,
                                 Real p0)
        : particles_(body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          surface_(surface), target_speed_(target_speed), ramp_time_(ramp_time),
          outer_thickness_(outer_thickness), inner_thickness_(inner_thickness), lateral_margin_(lateral_margin),
          rho0_(rho0), c0_(c0), p0_(p0),
          physical_time_(body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")) {}

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        if (t < ramp_time_)
            return 0.5 * target_speed_ * (1.0 - std::cos(Pi * t / ramp_time_));
        return target_speed_;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        Real speed = currentSpeed();
        Real rho_ref = rho0_ + p0_ / (c0_ * c0_);
        const size_t n = particles_.TotalRealParticles();
        Real bbox_margin = lateral_margin_ + outer_thickness_ + inner_thickness_;

        for (size_t i = 0; i < n; ++i)
        {
            const Vecd &x = pos_[i];
            if (!surface_.insideExpandedSurfaceBox(x, bbox_margin)) continue;
            if (!surface_.insideLateralByPlane(x, lateral_margin_)) continue;

            Real d = 0.0, u = 0.0, v = 0.0;
            surface_.planeCoordinates(x, d, u, v);
            if (d < -outer_thickness_ || d > inner_thickness_) continue;

            geom::OpenSurfaceSTL::Query q = surface_.queryNearest(x);
            vel_[i] = speed * q.inward_normal;

            // 入口外侧 reservoir 粒子作为供给池，保持参考压力/密度，减少初始压力波。
            if (d < 0.0)
            {
                p_[i] = p0_;
                rho_[i] = rho_ref;
            }
        }
    }
};

//==============================================================================
//  出口自由压力层：p/rho 零法向梯度近似
//==============================================================================

class FreePressureOutletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    geom::OpenSurfaceSTL &surface_;
    Real inner_sample_thickness_;
    Real outer_support_thickness_;
    Real lateral_margin_;
    Real rho0_;
    Real p0_;
    Real sampled_p_;
    Real sampled_rho_;
    size_t sample_count_;

public:
    FreePressureOutletCondition(FluidBody &body,
                                geom::OpenSurfaceSTL &surface,
                                Real inner_sample_thickness,
                                Real outer_support_thickness,
                                Real lateral_margin,
                                Real rho0,
                                Real p0)
        : particles_(body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          surface_(surface), inner_sample_thickness_(inner_sample_thickness),
          outer_support_thickness_(outer_support_thickness), lateral_margin_(lateral_margin),
          rho0_(rho0), p0_(p0), sampled_p_(p0), sampled_rho_(rho0), sample_count_(0) {}

    void exec(Real dt = 0.0)
    {
        (void)dt;
        Real sum_p = 0.0, sum_rho = 0.0;
        size_t cnt = 0;
        const size_t n = particles_.TotalRealParticles();
        Real bbox_margin = lateral_margin_ + outer_support_thickness_ + inner_sample_thickness_;

        for (size_t i = 0; i < n; ++i)
        {
            const Vecd &x = pos_[i];
            if (!surface_.insideExpandedSurfaceBox(x, bbox_margin)) continue;
            if (!surface_.insideLateralByPlane(x, lateral_margin_)) continue;

            Real d = 0.0, u = 0.0, v = 0.0;
            surface_.planeCoordinates(x, d, u, v);
            if (d >= 0.0 && d <= inner_sample_thickness_)
            {
                sum_p += p_[i];
                sum_rho += rho_[i];
                ++cnt;
            }
        }

        if (cnt > 0)
        {
            sampled_p_ = sum_p / Real(cnt);
            sampled_rho_ = sum_rho / Real(cnt);
            sample_count_ = cnt;
        }
        else
        {
            sampled_p_ = p0_;
            sampled_rho_ = rho0_;
            sample_count_ = 0;
        }

        for (size_t i = 0; i < n; ++i)
        {
            const Vecd &x = pos_[i];
            if (!surface_.insideExpandedSurfaceBox(x, bbox_margin)) continue;
            if (!surface_.insideLateralByPlane(x, lateral_margin_)) continue;

            Real d = 0.0, u = 0.0, v = 0.0;
            surface_.planeCoordinates(x, d, u, v);
            if (d < 0.0 && d >= -outer_support_thickness_)
            {
                p_[i] = sampled_p_;
                rho_[i] = sampled_rho_;
                // 不强制速度。只对明显反向回流作弱阻尼，避免出口支撑区反灌。
                Vecd outward = -surface_.inwardNormal();
                Real un = vel_[i].dot(outward);
                if (un < 0.0) vel_[i] -= Real(0.25) * un * outward;
            }
        }
    }

    Real sampledPressure() const { return sampled_p_; }
    Real sampledDensity() const { return sampled_rho_; }
    size_t sampleCount() const { return sample_count_; }
};

//==============================================================================
//  速度限幅器，仅用于防止调试阶段局部爆炸导致 dt -> 0
//==============================================================================

class VelocityLimiter
{
private:
    BaseParticles &particles_;
    Vecd *vel_;
    Real max_speed_;
    size_t limited_last_;

public:
    VelocityLimiter(FluidBody &body, Real max_speed)
        : particles_(body.getBaseParticles()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          max_speed_(max_speed), limited_last_(0) {}

    void exec()
    {
        limited_last_ = 0;
        const size_t n = particles_.TotalRealParticles();
        for (size_t i = 0; i < n; ++i)
        {
            Real s = vel_[i].norm();
            if (s > max_speed_ && s > TinyReal)
            {
                vel_[i] *= max_speed_ / s;
                ++limited_last_;
            }
        }
    }

    size_t limitedLast() const { return limited_last_; }
};

//==============================================================================
//  入口回收槽位生成与出口到入口回收
//==============================================================================

struct InletSlot
{
    Vecd pos;
    Vecd normal;
};

static std::vector<InletSlot> buildInletSlotsFromSurface(const geom::OpenSurfaceSTL &surface,
                                                          Real dp,
                                                          int layers,
                                                          Real deepest_fraction)
{
    std::vector<InletSlot> slots;
    std::set<std::array<long long, 3>> used;
    Real qscale = 1.0 / (Real(0.35) * dp);

    for (const auto &tri : surface.triangles())
    {
        Real e0 = (tri.b - tri.a).norm();
        Real e1 = (tri.c - tri.b).norm();
        Real e2 = (tri.a - tri.c).norm();
        Real max_e = std::max(e0, std::max(e1, e2));
        int m = std::max(1, int(std::ceil(max_e / dp)));

        for (int ia = 0; ia <= m; ++ia)
        {
            for (int ib = 0; ib <= m - ia; ++ib)
            {
                Real a = Real(ia) / Real(m);
                Real b = Real(ib) / Real(m);
                Real c = Real(1.0) - a - b;
                Vecd surf_p = a * tri.a + b * tri.b + c * tri.c;

                for (int layer = 0; layer < layers; ++layer)
                {
                    Real depth = (deepest_fraction + Real(layer)) * dp;
                    Vecd slot_pos = surf_p - depth * tri.normal;
                    std::array<long long, 3> key = {
                        static_cast<long long>(std::llround(slot_pos[0] * qscale)),
                        static_cast<long long>(std::llround(slot_pos[1] * qscale)),
                        static_cast<long long>(std::llround(slot_pos[2] * qscale))
                    };
                    if (used.insert(key).second)
                    {
                        InletSlot slot;
                        slot.pos = slot_pos;
                        slot.normal = tri.normal;
                        slots.push_back(slot);
                    }
                }
            }
        }
    }
    return slots;
}

class OutletToInletRecycler
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    geom::OpenSurfaceSTL &outlet_;
    std::vector<InletSlot> slots_;
    Real recycle_distance_;
    Real lateral_margin_;
    Real min_outward_speed_;
    Real occupancy_radius_;
    Real inlet_speed_;
    Real initial_speed_factor_;
    Real rho0_;
    Real c0_;
    Real p0_;
    size_t next_slot_;
    size_t recycled_last_;
    size_t recycled_total_;
    size_t skipped_speed_last_;
    size_t skipped_occupied_last_;
    int max_slot_trials_;

public:
    OutletToInletRecycler(FluidBody &body,
                          geom::OpenSurfaceSTL &outlet,
                          const std::vector<InletSlot> &slots,
                          Real recycle_distance,
                          Real lateral_margin,
                          Real min_outward_speed,
                          Real occupancy_radius,
                          Real inlet_speed,
                          Real initial_speed_factor,
                          Real rho0,
                          Real c0,
                          Real p0,
                          int max_slot_trials)
        : particles_(body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          outlet_(outlet), slots_(slots), recycle_distance_(recycle_distance), lateral_margin_(lateral_margin),
          min_outward_speed_(min_outward_speed), occupancy_radius_(occupancy_radius),
          inlet_speed_(inlet_speed), initial_speed_factor_(initial_speed_factor),
          rho0_(rho0), c0_(c0), p0_(p0), next_slot_(0), recycled_last_(0), recycled_total_(0),
          skipped_speed_last_(0), skipped_occupied_last_(0), max_slot_trials_(max_slot_trials)
    {
        std::cout << "[Recycler] inlet slots = " << slots_.size()
                  << ", recycle_distance = " << recycle_distance_
                  << ", min_outward_speed = " << min_outward_speed_ << std::endl;
    }

    void exec()
    {
        recycled_last_ = 0;
        skipped_speed_last_ = 0;
        skipped_occupied_last_ = 0;
        if (slots_.empty()) return;

        const size_t n = particles_.TotalRealParticles();
        Vecd outlet_outward = -outlet_.inwardNormal();
        Real rho_init = rho0_ + p0_ / (c0_ * c0_);
        Real bbox_margin = lateral_margin_ + recycle_distance_;

        for (size_t i = 0; i < n; ++i)
        {
            const Vecd &x = pos_[i];
            if (!outlet_.insideExpandedSurfaceBox(x, bbox_margin)) continue;
            if (!outlet_.insideLateralByPlane(x, lateral_margin_)) continue;

            Real d = 0.0, u = 0.0, v = 0.0;
            outlet_.planeCoordinates(x, d, u, v);
            if (d > -recycle_distance_) continue;

            Real un = vel_[i].dot(outlet_outward);
            if (un < min_outward_speed_)
            {
                ++skipped_speed_last_;
                continue;
            }

            size_t slot_id = 0;
            if (!findEmptySlot(slot_id))
            {
                ++skipped_occupied_last_;
                continue;
            }

            const InletSlot &slot = slots_[slot_id];
            pos_[i] = slot.pos;
            vel_[i] = initial_speed_factor_ * inlet_speed_ * slot.normal;
            rho_[i] = rho_init;
            p_[i] = p0_;
            ++recycled_last_;
            ++recycled_total_;
        }
    }

    size_t recycledLast() const { return recycled_last_; }
    size_t recycledTotal() const { return recycled_total_; }
    size_t skippedSpeedLast() const { return skipped_speed_last_; }
    size_t skippedOccupiedLast() const { return skipped_occupied_last_; }

private:
    bool findEmptySlot(size_t &slot_id)
    {
        const size_t nslots = slots_.size();
        const size_t nparticles = particles_.TotalRealParticles();
        Real r2 = occupancy_radius_ * occupancy_radius_;
        int trials = std::min<int>(max_slot_trials_, static_cast<int>(nslots));

        for (int t = 0; t < trials; ++t)
        {
            size_t id = (next_slot_ + size_t(t)) % nslots;
            const Vecd &candidate = slots_[id].pos;
            bool occupied = false;
            for (size_t j = 0; j < nparticles; ++j)
            {
                if ((pos_[j] - candidate).squaredNorm() < r2)
                {
                    occupied = true;
                    break;
                }
            }
            if (!occupied)
            {
                slot_id = id;
                next_slot_ = (id + 1) % nslots;
                return true;
            }
        }
        next_slot_ = (next_slot_ + size_t(trials)) % nslots;
        return false;
    }
};

//==============================================================================
//  主程序
//==============================================================================

int main(int ac, char *av[])
{
    using Kernel = float;
    using Index = int;

    SPH_Parameters<Kernel, Index> parameters("../input/sph_parameter.in");

    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string inlet_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;
    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_stl);
    SurfaceMesh<Kernel, Index> outlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(outlet_stl);

    auto fluid_bbox = scaledBoundingBox(fluid_mesh, length_scale);
    auto inlet_bbox = scaledBoundingBox(inlet_mesh, length_scale);
    auto outlet_bbox = scaledBoundingBox(outlet_mesh, length_scale);

    Vecd fluid_bmin = fluid_bbox.first;
    Vecd fluid_bmax = fluid_bbox.second;
    Vecd fluid_span = fluid_bmax - fluid_bmin;
    Real global_resolution = fluid_span.norm() / CaseParam::reference_resolution_divisor;
    Real dp = global_resolution;

    Vecd fluid_reference = 0.5 * (fluid_bmin + fluid_bmax);
    geom::OpenSurfaceSTL inlet_surface(inlet_stl, length_scale, fluid_reference);
    geom::OpenSurfaceSTL outlet_surface(outlet_stl, length_scale, fluid_reference);

    Real inlet_area = inlet_surface.area();
    Real target_mass_flow = CaseParam::inlet_mass_flow_rate;
    if (target_mass_flow <= TinyReal)
        target_mass_flow = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;
    Real inlet_mean_speed = target_mass_flow / (CaseParam::rho_f * inlet_area);
    Real c_f = std::max(CaseParam::sound_speed_ratio * inlet_mean_speed, CaseParam::minimum_sound_speed);
    Real advection_velocity = std::max(inlet_mean_speed, CaseParam::reference_velocity_for_dt);

    Real inlet_outer_thickness = CaseParam::inlet_outer_buffer_layers * dp;
    Real inlet_inner_thickness = CaseParam::inlet_inner_control_layers * dp;
    Real inlet_lateral_margin = CaseParam::inlet_lateral_margin_layers * dp;

    Real outlet_inner_thickness = CaseParam::outlet_inner_sample_layers * dp;
    Real outlet_support_thickness = CaseParam::outlet_support_layers * dp;
    Real outlet_recycle_extra = CaseParam::outlet_recycle_extra_layers * dp;
    Real outlet_total_outer_thickness = outlet_support_thickness + outlet_recycle_extra;
    Real outlet_lateral_margin = CaseParam::outlet_lateral_margin_layers * dp;
    Real recycle_distance = outlet_support_thickness + Real(0.5) * outlet_recycle_extra;

    std::string inlet_buffer_stl = "./auto_inlet_recycle_buffer.stl";
    std::string outlet_buffer_stl = "./auto_outlet_free_pressure_recycle_buffer.stl";
    std::string outer_box_stl = "./auto_outer_wall_box.stl";

    {
        ScopedStageTimer timer("write auto buffer STL files");
        writeOrientedSurfacePrismSTL(inlet_buffer_stl, inlet_surface,
                                     -inlet_outer_thickness, inlet_inner_thickness, inlet_lateral_margin);
        writeOrientedSurfacePrismSTL(outlet_buffer_stl, outlet_surface,
                                     -outlet_total_outer_thickness, outlet_inner_thickness, outlet_lateral_margin);
    }

    // 计算系统边界框和外 wall box。外 box 仅用于 wall shape，不是流体域。
    Vecd domain_min = componentMin(fluid_bmin, componentMin(inlet_bbox.first, outlet_bbox.first));
    Vecd domain_max = componentMax(fluid_bmax, componentMax(inlet_bbox.second, outlet_bbox.second));
    domain_min = componentMin(domain_min, inlet_surface.center() - (inlet_outer_thickness + inlet_lateral_margin + dp) * Vecd::Ones());
    domain_max = componentMax(domain_max, inlet_surface.center() + (inlet_outer_thickness + inlet_lateral_margin + dp) * Vecd::Ones());
    domain_min = componentMin(domain_min, outlet_surface.center() - (outlet_total_outer_thickness + outlet_lateral_margin + dp) * Vecd::Ones());
    domain_max = componentMax(domain_max, outlet_surface.center() + (outlet_total_outer_thickness + outlet_lateral_margin + dp) * Vecd::Ones());

    Vecd sys_min = domain_min - (CaseParam::outer_box_margin_layers * dp + margin) * Vecd::Ones();
    Vecd sys_max = domain_max + (CaseParam::outer_box_margin_layers * dp + margin) * Vecd::Ones();
    Vecd wall_min = sys_min + dp * Vecd::Ones();
    Vecd wall_max = sys_max - dp * Vecd::Ones();

    {
        ScopedStageTimer timer("write auto outer box STL");
        writeAxisAlignedBoxSTL(outer_box_stl, wall_min, wall_max);
    }

    std::cout << std::fixed << std::setprecision(9)
              << "[Resolution] dp = " << dp << "\n"
              << "[Inlet] area = " << inlet_area << ", target_mass_flow = " << target_mass_flow
              << ", mean_speed = " << inlet_mean_speed << "\n"
              << "[Fluid] rho0 = " << CaseParam::rho_f << ", c_f = " << c_f
              << ", mu = " << CaseParam::mu_f << "\n"
              << "[Pressure] gauge_initial = " << CaseParam::initial_gauge_pressure
              << ", absolute_offset = " << CaseParam::absolute_pressure_offset << "\n"
              << "[Buffer] inlet_outer = " << inlet_outer_thickness
              << ", outlet_support = " << outlet_support_thickness
              << ", recycle_distance = " << recycle_distance << std::endl;

    SPHSystem system(BoundingBoxd(sys_min, sys_max), dp);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<UnionFluidShape>("FluidBodyShape", fluid_stl, length_scale, inlet_buffer_stl, outlet_buffer_stl);
    auto wall_shape = makeShared<AutoWallShape>("AutoWallShape", outer_box_stl, fluid_stl, length_scale, inlet_buffer_stl, outlet_buffer_stl);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);

    {
        ScopedStageTimer timer("generate fluid particles");
        fluid_body.generateParticles<BaseParticles, Lattice>();
    }

    wall_body.defineMaterial<Solid>();
    {
        ScopedStageTimer timer("generate wall particles");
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

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep> get_fluid_advection_time_step_size(fluid_body, advection_velocity);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep> get_fluid_time_step_size(fluid_body);
    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    UniformGaugePressureInitialization initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_gauge_pressure);
    InletBufferVelocityCondition inlet_condition(fluid_body, inlet_surface, inlet_mean_speed,
                                                 CaseParam::inlet_ramp_time,
                                                 inlet_outer_thickness, inlet_inner_thickness,
                                                 inlet_lateral_margin,
                                                 CaseParam::rho_f, c_f, CaseParam::initial_gauge_pressure);
    FreePressureOutletCondition outlet_condition(fluid_body, outlet_surface,
                                                 outlet_inner_thickness, outlet_support_thickness,
                                                 outlet_lateral_margin,
                                                 CaseParam::rho_f, CaseParam::initial_gauge_pressure);

    std::vector<InletSlot> inlet_slots = buildInletSlotsFromSurface(inlet_surface, dp, CaseParam::inlet_slot_layers,
                                                                    CaseParam::inlet_outer_buffer_layers - Real(CaseParam::inlet_slot_layers) - Real(0.5));
    if (inlet_slots.empty())
    {
        std::cerr << "[Error] inlet recycle slots are empty. Check inlet.stl area and dp." << std::endl;
        return 1;
    }

    OutletToInletRecycler recycler(fluid_body, outlet_surface, inlet_slots,
                                   recycle_distance, outlet_lateral_margin,
                                   CaseParam::recycle_min_outward_speed_ratio * std::max(inlet_mean_speed, Real(1.0e-8)),
                                   CaseParam::slot_occupancy_radius_ratio * dp,
                                   inlet_mean_speed,
                                   CaseParam::recycled_initial_speed_factor,
                                   CaseParam::rho_f, c_f, CaseParam::initial_gauge_pressure,
                                   CaseParam::recycle_max_slot_trials);

    VelocityLimiter velocity_limiter(fluid_body, CaseParam::max_velocity_limit);
    DerivedOutputVariables derived_output(fluid_body, CaseParam::absolute_pressure_offset);
    ParticleRegionTagging region_tagging(fluid_body, inlet_surface, outlet_surface,
                                         fluid_bmin, fluid_bmax,
                                         inlet_outer_thickness, inlet_inner_thickness,
                                         outlet_inner_thickness, outlet_total_outer_thickness,
                                         std::max(inlet_lateral_margin, outlet_lateral_margin));

    BodyStatesRecordingToVtp write_result(fluid_body);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "AbsolutePressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    write_result.addToWrite<Real>(fluid_body, "Speed");
    write_result.addToWrite<Real>(fluid_body, "RegionTag");
    write_result.addToWrite<Real>(fluid_body, "ControlLayerTag");

    {
        ScopedStageTimer timer("initialize cell linked lists and configurations");
        system.initializeSystemCellLinkedLists();
        system.initializeSystemConfigurations();
    }
    {
        ScopedStageTimer timer("compute wall normal direction");
        wall_normal_direction.exec();
    }

    initialize_pressure.exec();
    inlet_condition.exec(0.0);
    outlet_condition.exec(0.0);
    derived_output.exec();
    region_tagging.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;
    size_t output_index = 0;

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
                          << ", Dt_limit = " << Dt_limit << std::endl;
                return 2;
            }

            update_density_by_summation.exec();
            viscous_force.exec();
            transport_velocity_correction.exec();

            inlet_condition.exec(Dt);
            outlet_condition.exec(Dt);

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

                if (CaseParam::enable_velocity_limiter)
                    velocity_limiter.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                ++inner_ite_dt;
            }

            recycler.exec();
            if (CaseParam::enable_velocity_limiter)
                velocity_limiter.exec();

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::sorting_interval == 0 && number_of_iterations != 0)
                particle_sorting.exec();

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                derived_output.exec();
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << ", outlet_sample_p=" << outlet_condition.sampledPressure()
                          << ", outlet_sample_count=" << outlet_condition.sampleCount()
                          << ", recycled_last=" << recycler.recycledLast()
                          << ", recycled_total=" << recycler.recycledTotal()
                          << ", skipped_speed=" << recycler.skippedSpeedLast()
                          << ", skipped_occupied=" << recycler.skippedOccupiedLast();
                if (CaseParam::enable_velocity_limiter)
                    std::cout << ", limited_last=" << velocity_limiter.limitedLast();
                std::cout << std::endl;
            }
            ++number_of_iterations;
        }

        if (CaseParam::compute_vorticity_for_output)
            compute_vorticity.exec();
        derived_output.exec();
        region_tagging.exec();
        ++output_index;
        write_result.writeToFile(output_index);
    }

    return 0;
}
