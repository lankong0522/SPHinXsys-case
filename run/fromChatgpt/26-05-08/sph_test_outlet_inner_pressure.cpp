#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <chrono>
#include <map>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#define _OPENMP
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace SPH;


//==============================================================================
// 轻量级运行计时器：用于判断本算例中哪一部分最耗时。
//==============================================================================
struct CodeProfiler
{
    std::map<std::string, double> elapsed_sec_;
    std::map<std::string, size_t> call_count_;
    void add(const std::string &name, double seconds) { elapsed_sec_[name] += seconds; call_count_[name] += 1; }
    double total() const { double s = 0.0; for (const auto &kv : elapsed_sec_) s += kv.second; return s; }
    void printTop(size_t top_n = 20) const
    {
        std::vector<std::pair<std::string, double>> items(elapsed_sec_.begin(), elapsed_sec_.end());
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
        const double total_sec = std::max(total(), 1.0e-30);
        std::cout << "\n[PROFILE] accumulated wall time by code section\n";
        std::cout << "[PROFILE] " << std::setw(42) << std::left << "section"
                  << std::setw(14) << std::right << "sec"
                  << std::setw(12) << "calls"
                  << std::setw(12) << "sec/call"
                  << std::setw(10) << "percent" << "\n";
        size_t n = std::min(top_n, items.size());
        for (size_t i = 0; i < n; ++i)
        {
            const auto &name = items[i].first;
            const double sec = items[i].second;
            const size_t calls = call_count_.count(name) ? call_count_.at(name) : 0;
            const double per_call = calls > 0 ? sec / double(calls) : 0.0;
            std::cout << "[PROFILE] "
                      << std::setw(42) << std::left << name
                      << std::setw(14) << std::right << std::fixed << std::setprecision(6) << sec
                      << std::setw(12) << calls
                      << std::setw(12) << std::scientific << std::setprecision(3) << per_call
                      << std::setw(9) << std::fixed << std::setprecision(2) << (100.0 * sec / total_sec) << "%\n";
        }
        std::cout << std::endl;
    }
};
static CodeProfiler g_profiler;
class ScopedCodeTimer
{
private:
    std::string name_;
    std::chrono::high_resolution_clock::time_point tic_;
public:
    explicit ScopedCodeTimer(const std::string &name) : name_(name), tic_(std::chrono::high_resolution_clock::now()) {}
    ~ScopedCodeTimer()
    {
        auto toc = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = toc - tic_;
        g_profiler.add(name_, dt.count());
    }
};
#define PROFILE_CONCAT_DETAIL(x, y) x##y
#define PROFILE_CONCAT(x, y) PROFILE_CONCAT_DETAIL(x, y)
#define PROFILE_SCOPE(name) ScopedCodeTimer PROFILE_CONCAT(_profile_scope_, __LINE__)(name)


//==============================================================================
// 说明：
// 1) 本算例仍通过 sph_parameter.in 读取 fluid.stl / inlet.stl / outlet.stl 的文件路径和 lengthScale；
//    其余燃烧室流体参数、入口速度、buffer 厚度、出口压力、计算时间均写在本文件 CaseParam 中。
// 2) 当前是固体发动机燃烧室“计算流程验证版”：
//      - fluid.stl 作为真实封闭流体域直接生成主流体粒子；
//      - inlet.stl / outlet.stl 作为不封闭曲面边界；
//      - 不再自动生成长方体流体域；只保留前端壁面薄层 solid particles。
// 3) 当前验证几何为 x 轴圆柱：侧壁入口、后端出口均使用解析判据，避免逐粒子 STL 最近点查询。
// 4) 出口外侧设置自由压力 buffer；粒子越过出口 buffer 后移动到入口最外侧 storage 区。
// 5) Pressure 作为表压/扰动压力。
// 6) ParaView 中只额外输出两个自定义分类字段：FluidDomainTag 与 ControlPartTag。
//==============================================================================

namespace CaseParam
{
    //==========================================================================
    // 固体发动机燃烧室自动参数：本文件处于“计算流程验证”阶段。
    // 物理背景按热燃气给定，但 WeaklyCompressibleFluid 中的 Pressure 仍作为表压/扰动压力使用。
    //==========================================================================

    // 典型固体发动机燃烧室热燃气参数；需要改变工况时只改这里。
    Real chamber_pressure_abs = 5.0e6;       // Pa，燃烧室绝对压力背景值
    Real chamber_temperature = 3300.0;       // K，燃气温度
    Real gas_constant = 355.0;               // J/(kg*K)，燃气等效气体常数
    Real heat_capacity_ratio = 1.20;         // gamma

    // 当前验证目标：入口法向速度给定为 1 m/s。
    // 后续若要改为真实燃面质量通量，可令 inlet_mass_flow_rate > 0。
    Real fallback_mean_normal_speed = 1.0;   // m/s
    Real inlet_mass_flow_rate = 0.0;         // kg/s；>0 时按 m_dot/(rho*A) 反算入口速度

    // 由燃烧室参数自动得到初始密度、物理声速和估计黏度。
    static inline Real gasDensity()
    {
        return chamber_pressure_abs / (gas_constant * chamber_temperature);
    }

    static inline Real physicalSoundSpeed()
    {
        return std::sqrt(heat_capacity_ratio * gas_constant * chamber_temperature);
    }

    static inline Real estimatedDynamicViscosity()
    {
        // 简化 Sutherland 估计，主要用于冷流/流程验证的量级设置。
        const Real mu_ref = 1.716e-5;  // Pa*s, air at 273.15 K
        const Real T_ref = 273.15;     // K
        const Real S = 110.4;          // K
        Real T = chamber_temperature;
        return mu_ref * std::pow(T / T_ref, Real(1.5)) * (T_ref + S) / (T + S);
    }

    Real rho_f = gasDensity();
    Real mu_f = estimatedDynamicViscosity();

    // 表压/扰动压力。不要把 5 MPa 直接写入 Pressure，否则 WCSPH EOS 会造成不合理密度偏置。
    Real initial_pressure = 0.0;                    // Pa，表压
    Real outlet_pressure = 0.0;                     // Pa，出口表压
    Real chamber_absolute_pressure_offset = chamber_pressure_abs;

    // 数值声速设置。
    // 流程验证阶段建议 false：c = max(10U, minimum_sound_speed)。出口开边界稳定性不足时应提高 minimum_sound_speed；
    // 若改为 true，将使用热燃气物理声速，时间步会非常小。
    bool use_physical_sound_speed = false;
    Real sound_speed_ratio = 10.0;
    Real minimum_sound_speed = 50.0;
    Real reference_velocity_for_dt = 5.0;

    Real inlet_ramp_time = 2.0e-2;

    // 入口外侧加速层：
    // 旧逻辑在入口外侧 buffer/storage 中直接指定完整入口速度，ParaView 中会看到一层“固定速度粒子”。
    // 新逻辑令粒子在入口外侧从较小速度按径向距离平滑加速，到达真实流体域侧壁入口面时达到目标法向速度。
    bool use_inlet_outer_acceleration_profile = true;
    Real inlet_outer_min_speed_ratio = 0.08;   // 外侧最远 storage 边界处速度 = 0.08 * 入口目标速度
    Real inlet_wall_speed_ratio = 1.00;        // 到达真实侧壁入口面时速度 = 1.00 * 入口目标速度

    // 关键修正：入口速度只在原始流体域外侧加速层中强制指定。
    // 旧版本在原始流体域内侧还保留 2dp 的入口强制速度层，
    // 因此用 FluidDomainTag=1 筛选真实流体域时，表层会出现一圈“固定速度粒子”。
    // 当前默认关闭该内侧强制层：粒子在外侧加速到入口面后，进入真实流体域便按 SPH 方程自然演化。
    bool use_inlet_inner_velocity_fix = false;
    Real inlet_inner_speed_ratio = 1.00;       // 仅当 use_inlet_inner_velocity_fix=true 时才使用

    Real end_time = 3.0e-1;
    Real output_interval = 5.0e-3;

    // 整体计算尺度约 2 m 时，80 通常能先跑通流程；太慢可降到 60，太粗再升到 100。
    Real reference_resolution_divisor = 180.0;

    // 当前流程验证工况：x 轴圆柱，侧壁入口，后端出口，前端为壁面。
    // 这里只用于确定 SPHSystem 的搜索边界和前端壁面薄层范围，
    // 主流体粒子不再由该 box 生成，而是由 fluid.stl 的真实封闭体生成。
    bool use_axis_x_cylinder_support_box = true;
    bool use_front_wall_only = true;

    // 扩展层数，均以 dp 为单位。
    Real general_box_margin_layers = 3.0;
    Real inlet_extension_layers = 2.0;       // 入口外侧状态控制 buffer：流程验证阶段先用较薄层，避免外侧约束壁面过大
    Real inlet_storage_layers = 1.0;         // 入口最外侧回收粒子存储区：回收粒子不再放到很远的外侧
    Real inlet_inner_control_layers = 0.0;   // 默认不在真实流体域内设置固定速度层
    Real inlet_lateral_margin_layers = 0.5;  // 仅用于查询/搜索余量，避免 support box 和约束壳过度放大

    Real outlet_support_layers = 8.0;        // 出口外侧自由压力 buffer
    Real outlet_inner_sample_layers = 3.0;   // 出口内侧压力采样层
    // 出口回收不再等到 buffer 之后很远才触发，否则少数粒子会先越过出口盘半径，
    // 从而避开原来的圆盘判据并在 ParaView 中形成出口外散点云。
    Real outlet_recycle_extra_layers = 0.5;  // 仅保留很薄的安全余量
    Real outlet_lateral_margin_layers = 2.0;
    Real outlet_recycle_trigger_margin_layers = 0.75; // 在压力 buffer 末端前约 0.75dp 开始回收
    Real outlet_radial_guard_layers = 0.75;  // 出口外侧 buffer 内允许的径向余量

    Real wall_thickness_layers = 2.0;
    Real box_confinement_epsilon_layers = 0.25;

    int sorting_interval = 100;
    int screen_output_interval = 20;

    // 日志控制：默认只输出少量关键运行数据，并在结束时输出耗时统计。
    bool concise_logging = true;
    bool print_profile_during_run = false;
    size_t final_profile_top_n = 20;

    // 性能优化：当前验证算例为 x 轴圆柱，侧壁入口、后端出口。
    // true 时入口/出口/回收不再逐粒子查询 STL 三角片，而采用解析圆柱/平面判据。
    bool use_fast_axis_x_side_inlet = true;
    bool use_fast_axis_x_planar_outlet = true;

    // 自动约束壁面：当前 x 轴圆柱验证算例专用。
    // 注意：约束壳半径 = 原始燃烧室半径 + 入口外侧薄层 + 回收薄层 + clearance。
    // 因此不要把 inlet_extension_layers / inlet_storage_layers 设得很大，否则 ParaView 中会看到一个明显大于流体域的外壳。
    // 出口中心区域仍保持开放，由 recycler 回收入入口。
    bool use_auto_cylindrical_confinement_wall = true;
    bool use_axis_x_position_limiter = true;

    // 关键开关：不再只在原始 fluid.stl 内生成初始流体粒子。
    // 当前 x 轴圆柱验证算例会自动生成一个“流体可达区域”的闭合 STL，
    // 其中包括：原始燃烧室、侧壁入口外侧 buffer/storage 层、出口压力 buffer 层。
    // 这样入口/出口外侧区域从 t=0 开始就是粒子连续分布，不会先经历
    // “空腔被逐渐填充”的非物理过渡，从而降低压力和密度的异常波动。
    bool use_pre_filled_reachable_fluid_region = true;

    // 输出标记修正：FluidDomainTag 和 original_domain 均值统计使用用户输入的原始 fluid.stl
    // 做闭合体内外判定，而不是继续用圆柱半径判定。
    // 该开关只影响 ParaView 输出分类和统计，不改变粒子生成、壁面、入口、出口和回收逻辑。
    bool use_input_fluid_stl_for_output_domain_tag = true;

    // SDF 输出标记优化：旧版本每次输出都对每个粒子直接调用 fluid.stl 闭合体射线判定，
    // 复杂几何下非常慢。当前改为初始化阶段预计算 fluid.stl 的截断有向距离场，
    // 后续 FluidDomainTag 只做三线性插值。
    bool use_sdf_fluid_domain_tag = true;
    Real sdf_spacing_ratio = 0.50;              // sdf_spacing = sdf_spacing_ratio * dp；验证阶段先用 1.0
    Real sdf_margin_layers = 2.0;              // SDF 在粒子填充区域外再扩展的层数
    Real sdf_spatial_bin_spacing_ratio = 2.0;  // 三角片空间桶尺寸 = 该比例 * sdf_spacing
    int sdf_distance_search_layers = 4;        // 截断距离搜索桶层数；越大越精确但预处理越慢
    Real sdf_inside_tolerance_layers = 0.0;    // phi <= tolerance * sdf_spacing 判为 fluid.stl 内部
    size_t sdf_max_grid_nodes = 30000000;      // 防止 SDF 分辨率过高导致内存爆炸

    // 入口方向修正：inlet.stl 只用于限定入口区域和到入口面的距离；
    // 速度方向和内外符号由 fluid.stl 的 SDF 给出，避免 inlet.stl 三角面朝向混乱导致局部入口速度反向。
    bool use_sdf_inlet_velocity_direction = true;
    bool use_openmp_for_inlet_condition = true;

    // 按你的要求关闭所有区域的压力/密度均值统计。Pressure/Density 仍会写入 ParaView。
    bool write_field_averages = false;

    Real confinement_wall_clearance_layers = 0.5;
    Real confinement_limiter_epsilon_layers = 0.35;
    int confinement_wall_segments = 128;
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
            tri.a = scale_ * Vecd(Real(v1[0]), Real(v1[1]), Real(v1[2]));
            tri.b = scale_ * Vecd(Real(v2[0]), Real(v2[1]), Real(v2[2]));
            tri.c = scale_ * Vecd(Real(v3[0]), Real(v3[1]), Real(v3[2]));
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
// 预计算 fluid.stl 截断有向距离场：
//   - 初始化阶段只做一次 STL 内外判定与距离场构造；
//   - 后续 ParaView 输出标记只通过三线性插值判断 FluidDomainTag；
//   - 只影响输出分类，不参与入口、出口、壁面和 SPH 主求解。
//==============================================================================
class PrecomputedFluidSDF
{
public:
    struct Triangle
    {
        Vecd a, b, c;
    };

private:
    std::vector<Triangle> triangles_;
    Vecd geom_min_, geom_max_;
    Vecd sdf_min_, sdf_max_;
    Real scale_, h_, bin_h_, inside_tol_;
    int nx_, ny_, nz_;
    int bx_, by_, bz_;
    int ry_, rz_;
    int distance_search_layers_;
    std::vector<Real> phi_;
    std::vector<std::vector<int>> tri_bins_;
    std::vector<std::vector<int>> ray_yz_bins_;

public:
    PrecomputedFluidSDF(const std::string &filename,
                        Real scale,
                        const Vecd &domain_min,
                        const Vecd &domain_max,
                        Real spacing,
                        Real margin,
                        Real bin_spacing_ratio,
                        int distance_search_layers,
                        Real inside_tolerance,
                        size_t max_grid_nodes)
        : scale_(scale), h_(spacing), bin_h_(spacing * std::max(bin_spacing_ratio, Real(1.0))),
          inside_tol_(inside_tolerance), nx_(0), ny_(0), nz_(0), bx_(0), by_(0), bz_(0),
          ry_(0), rz_(0), distance_search_layers_(std::max(1, distance_search_layers))
    {
        if (!(h_ > TinyReal)) throw std::runtime_error("SDF spacing must be positive.");
        bool ok = loadBinarySTL(filename);
        if (!ok) ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
            throw std::runtime_error("Failed to load fluid.stl for SDF: " + filename);

        computeGeometryBounds();
        sdf_min_ = domain_min - margin * Vecd::Ones();
        sdf_max_ = domain_max + margin * Vecd::Ones();
        sdf_min_ = componentMin(sdf_min_, geom_min_ - margin * Vecd::Ones());
        sdf_max_ = componentMax(sdf_max_, geom_max_ + margin * Vecd::Ones());

        nx_ = std::max(2, int(std::ceil((sdf_max_[0] - sdf_min_[0]) / h_)) + 1);
        ny_ = std::max(2, int(std::ceil((sdf_max_[1] - sdf_min_[1]) / h_)) + 1);
        nz_ = std::max(2, int(std::ceil((sdf_max_[2] - sdf_min_[2]) / h_)) + 1);
        sdf_max_[0] = sdf_min_[0] + Real(nx_ - 1) * h_;
        sdf_max_[1] = sdf_min_[1] + Real(ny_ - 1) * h_;
        sdf_max_[2] = sdf_min_[2] + Real(nz_ - 1) * h_;

        const size_t n_nodes = size_t(nx_) * size_t(ny_) * size_t(nz_);
        if (n_nodes > max_grid_nodes)
        {
            std::ostringstream oss;
            oss << "SDF grid nodes = " << n_nodes << " exceeds CaseParam::sdf_max_grid_nodes = "
                << max_grid_nodes << ". Increase sdf_spacing_ratio or sdf_max_grid_nodes.";
            throw std::runtime_error(oss.str());
        }

        buildTriangleBins();
        buildRayYZBins();
        phi_.assign(n_nodes, h_);

        if (CaseParam::concise_logging)
        {
            std::cout << std::fixed << std::setprecision(9)
                      << "[CHECK] SDF: h=" << h_
                      << ", grid=(" << nx_ << "," << ny_ << "," << nz_ << ")"
                      << ", nodes=" << n_nodes
                      << ", triangles=" << triangles_.size() << std::endl;
        }
        else
        {
            std::cout << std::fixed << std::setprecision(9)
                      << "[FluidSDF] build start: spacing=" << h_
                      << ", margin=" << margin
                      << ", grid=(" << nx_ << ", " << ny_ << ", " << nz_ << ")"
                      << ", nodes=" << n_nodes
                      << ", triangles=" << triangles_.size()
                      << ", bin_h=" << bin_h_
                      << ", search_layers=" << distance_search_layers_
                      << ", inside_tol=" << inside_tol_ << std::endl;
        }

        buildField();

        if (!CaseParam::concise_logging)
        {
            std::cout << "[FluidSDF] build done. bbox_min=(" << sdf_min_[0] << ", " << sdf_min_[1] << ", " << sdf_min_[2]
                      << "), bbox_max=(" << sdf_max_[0] << ", " << sdf_max_[1] << ", " << sdf_max_[2] << ")" << std::endl;
        }
    }

    Real signedDistance(const Vecd &p) const
    {
        if (!insideBox(p, sdf_min_, sdf_max_)) return h_;

        Real gx = (p[0] - sdf_min_[0]) / h_;
        Real gy = (p[1] - sdf_min_[1]) / h_;
        Real gz = (p[2] - sdf_min_[2]) / h_;

        int i = clampIndex(int(std::floor(gx)), 0, nx_ - 2);
        int j = clampIndex(int(std::floor(gy)), 0, ny_ - 2);
        int k = clampIndex(int(std::floor(gz)), 0, nz_ - 2);
        Real fx = clamp(gx - Real(i), Real(0.0), Real(1.0));
        Real fy = clamp(gy - Real(j), Real(0.0), Real(1.0));
        Real fz = clamp(gz - Real(k), Real(0.0), Real(1.0));

        const Real c000 = phi_[gridIndex(i,     j,     k)];
        const Real c100 = phi_[gridIndex(i + 1, j,     k)];
        const Real c010 = phi_[gridIndex(i,     j + 1, k)];
        const Real c110 = phi_[gridIndex(i + 1, j + 1, k)];
        const Real c001 = phi_[gridIndex(i,     j,     k + 1)];
        const Real c101 = phi_[gridIndex(i + 1, j,     k + 1)];
        const Real c011 = phi_[gridIndex(i,     j + 1, k + 1)];
        const Real c111 = phi_[gridIndex(i + 1, j + 1, k + 1)];

        const Real c00 = c000 * (Real(1.0) - fx) + c100 * fx;
        const Real c10 = c010 * (Real(1.0) - fx) + c110 * fx;
        const Real c01 = c001 * (Real(1.0) - fx) + c101 * fx;
        const Real c11 = c011 * (Real(1.0) - fx) + c111 * fx;
        const Real c0 = c00 * (Real(1.0) - fy) + c10 * fy;
        const Real c1 = c01 * (Real(1.0) - fy) + c11 * fy;
        return c0 * (Real(1.0) - fz) + c1 * fz;
    }

    bool contains(const Vecd &p) const
    {
        return signedDistance(p) <= inside_tol_;
    }

    Real spacing() const { return h_; }
    Real insideTolerance() const { return inside_tol_; }

    Vecd gradient(const Vecd &p) const
    {
        const Real eps = std::max(h_, TinyReal);
        Vecd ex = Vecd::Zero(); ex[0] = eps;
        Vecd ey = Vecd::Zero(); ey[1] = eps;
        Vecd ez = Vecd::Zero(); ez[2] = eps;
        Vecd g = Vecd::Zero();
        g[0] = (signedDistance(p + ex) - signedDistance(p - ex)) / (Real(2.0) * eps);
        g[1] = (signedDistance(p + ey) - signedDistance(p - ey)) / (Real(2.0) * eps);
        g[2] = (signedDistance(p + ez) - signedDistance(p - ez)) / (Real(2.0) * eps);
        return g;
    }

    Vecd inwardNormalByGradient(const Vecd &p, const Vecd &fallback) const
    {
        Vecd g = gradient(p);
        if (!std::isfinite(g[0]) || !std::isfinite(g[1]) || !std::isfinite(g[2]) || g.squaredNorm() <= TinyReal)
        {
            return safeNormalize(fallback, Vecd(1.0, 0.0, 0.0));
        }
        // 约定 phi < 0 为 fluid.stl 内部，SDF 梯度 grad(phi) 指向外侧，入口速度进入流体域应取 -grad(phi)。
        return safeNormalize(-g, safeNormalize(fallback, Vecd(1.0, 0.0, 0.0)));
    }

private:
    static Real clamp(Real x, Real a, Real b)
    {
        return std::max(a, std::min(b, x));
    }

    static int clampIndex(int x, int a, int b)
    {
        return std::max(a, std::min(b, x));
    }

    size_t gridIndex(int i, int j, int k) const
    {
        return (size_t(k) * size_t(ny_) + size_t(j)) * size_t(nx_) + size_t(i);
    }

    size_t binIndex(int i, int j, int k) const
    {
        return (size_t(k) * size_t(by_) + size_t(j)) * size_t(bx_) + size_t(i);
    }

    size_t rayBinIndex(int j, int k) const
    {
        return size_t(k) * size_t(ry_) + size_t(j);
    }

    void computeGeometryBounds()
    {
        geom_min_ = std::numeric_limits<Real>::max() * Vecd::Ones();
        geom_max_ = -std::numeric_limits<Real>::max() * Vecd::Ones();
        for (const auto &tri : triangles_)
        {
            const Vecd verts[3] = {tri.a, tri.b, tri.c};
            for (const auto &x : verts)
            {
                for (int k = 0; k < Dimensions; ++k)
                {
                    geom_min_[k] = std::min(geom_min_[k], x[k]);
                    geom_max_[k] = std::max(geom_max_[k], x[k]);
                }
            }
        }
        const Real eps = std::max((geom_max_ - geom_min_).norm(), Real(1.0)) * Real(1.0e-9);
        geom_min_ -= eps * Vecd::Ones();
        geom_max_ += eps * Vecd::Ones();
    }

    void buildTriangleBins()
    {
        bx_ = std::max(1, int(std::ceil((sdf_max_[0] - sdf_min_[0]) / bin_h_)) + 1);
        by_ = std::max(1, int(std::ceil((sdf_max_[1] - sdf_min_[1]) / bin_h_)) + 1);
        bz_ = std::max(1, int(std::ceil((sdf_max_[2] - sdf_min_[2]) / bin_h_)) + 1);
        tri_bins_.clear();
        tri_bins_.resize(size_t(bx_) * size_t(by_) * size_t(bz_));

        for (size_t id = 0; id < triangles_.size(); ++id)
        {
            Vecd mn = componentMin(componentMin(triangles_[id].a, triangles_[id].b), triangles_[id].c) - h_ * Vecd::Ones();
            Vecd mx = componentMax(componentMax(triangles_[id].a, triangles_[id].b), triangles_[id].c) + h_ * Vecd::Ones();
            int i0 = clampIndex(int(std::floor((mn[0] - sdf_min_[0]) / bin_h_)), 0, bx_ - 1);
            int i1 = clampIndex(int(std::floor((mx[0] - sdf_min_[0]) / bin_h_)), 0, bx_ - 1);
            int j0 = clampIndex(int(std::floor((mn[1] - sdf_min_[1]) / bin_h_)), 0, by_ - 1);
            int j1 = clampIndex(int(std::floor((mx[1] - sdf_min_[1]) / bin_h_)), 0, by_ - 1);
            int k0 = clampIndex(int(std::floor((mn[2] - sdf_min_[2]) / bin_h_)), 0, bz_ - 1);
            int k1 = clampIndex(int(std::floor((mx[2] - sdf_min_[2]) / bin_h_)), 0, bz_ - 1);
            for (int k = k0; k <= k1; ++k)
                for (int j = j0; j <= j1; ++j)
                    for (int i = i0; i <= i1; ++i)
                        tri_bins_[binIndex(i, j, k)].push_back(int(id));
        }
    }

    void buildRayYZBins()
    {
        ry_ = std::max(1, int(std::ceil((geom_max_[1] - geom_min_[1]) / bin_h_)) + 1);
        rz_ = std::max(1, int(std::ceil((geom_max_[2] - geom_min_[2]) / bin_h_)) + 1);
        ray_yz_bins_.clear();
        ray_yz_bins_.resize(size_t(ry_) * size_t(rz_));
        for (size_t id = 0; id < triangles_.size(); ++id)
        {
            Real y0 = std::min({triangles_[id].a[1], triangles_[id].b[1], triangles_[id].c[1]}) - h_;
            Real y1 = std::max({triangles_[id].a[1], triangles_[id].b[1], triangles_[id].c[1]}) + h_;
            Real z0 = std::min({triangles_[id].a[2], triangles_[id].b[2], triangles_[id].c[2]}) - h_;
            Real z1 = std::max({triangles_[id].a[2], triangles_[id].b[2], triangles_[id].c[2]}) + h_;
            int j0 = clampIndex(int(std::floor((y0 - geom_min_[1]) / bin_h_)), 0, ry_ - 1);
            int j1 = clampIndex(int(std::floor((y1 - geom_min_[1]) / bin_h_)), 0, ry_ - 1);
            int k0 = clampIndex(int(std::floor((z0 - geom_min_[2]) / bin_h_)), 0, rz_ - 1);
            int k1 = clampIndex(int(std::floor((z1 - geom_min_[2]) / bin_h_)), 0, rz_ - 1);
            for (int k = k0; k <= k1; ++k)
                for (int j = j0; j <= j1; ++j)
                    ray_yz_bins_[rayBinIndex(j, k)].push_back(int(id));
        }
    }

    void buildField()
    {
        const size_t n_nodes = phi_.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
        for (long long idx_ll = 0; idx_ll < static_cast<long long>(n_nodes); ++idx_ll)
        {
            const size_t idx = static_cast<size_t>(idx_ll);
            int i = int(idx % size_t(nx_));
            int j = int((idx / size_t(nx_)) % size_t(ny_));
            int k = int(idx / (size_t(nx_) * size_t(ny_)));
            Vecd p;
            p[0] = sdf_min_[0] + Real(i) * h_;
            p[1] = sdf_min_[1] + Real(j) * h_;
            p[2] = sdf_min_[2] + Real(k) * h_;

            const bool inside = insideByRayX(p);
            const Real d = nearestDistanceTruncated(p);
            phi_[idx] = inside ? -d : d;
        }
    }

    bool insideByRayX(const Vecd &p) const
    {
        if (!insideBox(p, geom_min_, geom_max_)) return false;
        int j = clampIndex(int(std::floor((p[1] - geom_min_[1]) / bin_h_)), 0, ry_ - 1);
        int k = clampIndex(int(std::floor((p[2] - geom_min_[2]) / bin_h_)), 0, rz_ - 1);
        const auto &candidates = ray_yz_bins_[rayBinIndex(j, k)];
        if (candidates.empty()) return false;

        std::vector<Real> ts;
        ts.reserve(32);
        Real dir0 = Real(1.0), dir1 = Real(0.0), dir2 = Real(0.0);
        const Vecd dir(dir0, dir1, dir2);
        for (int id : candidates)
        {
            Real t = 0.0;
            if (rayTriangleIntersection(p, dir, triangles_[size_t(id)], t)) ts.push_back(t);
        }
        if (ts.empty()) return false;
        std::sort(ts.begin(), ts.end());
        const Real merge_tol = std::max(h_ * Real(1.0e-4), Real(1.0e-12));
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

    Real nearestDistanceTruncated(const Vecd &p) const
    {
        int ci = clampIndex(int(std::floor((p[0] - sdf_min_[0]) / bin_h_)), 0, bx_ - 1);
        int cj = clampIndex(int(std::floor((p[1] - sdf_min_[1]) / bin_h_)), 0, by_ - 1);
        int ck = clampIndex(int(std::floor((p[2] - sdf_min_[2]) / bin_h_)), 0, bz_ - 1);
        Real best2 = std::numeric_limits<Real>::max();
        bool found = false;
        for (int ring = 0; ring <= distance_search_layers_; ++ring)
        {
            int i0 = clampIndex(ci - ring, 0, bx_ - 1);
            int i1 = clampIndex(ci + ring, 0, bx_ - 1);
            int j0 = clampIndex(cj - ring, 0, by_ - 1);
            int j1 = clampIndex(cj + ring, 0, by_ - 1);
            int k0 = clampIndex(ck - ring, 0, bz_ - 1);
            int k1 = clampIndex(ck + ring, 0, bz_ - 1);
            for (int k = k0; k <= k1; ++k)
                for (int j = j0; j <= j1; ++j)
                    for (int i = i0; i <= i1; ++i)
                    {
                        if (ring > 0 && std::abs(i - ci) < ring && std::abs(j - cj) < ring && std::abs(k - ck) < ring)
                            continue;
                        const auto &bin = tri_bins_[binIndex(i, j, k)];
                        for (int id : bin)
                        {
                            Real d2 = pointTriangleDistanceSquared(p, triangles_[size_t(id)]);
                            if (d2 < best2)
                            {
                                best2 = d2;
                                found = true;
                            }
                        }
                    }
            if (found && std::sqrt(best2) <= Real(ring + 1) * bin_h_) break;
        }
        if (!found) return Real(distance_search_layers_ + 1) * bin_h_;
        return std::min(std::sqrt(best2), Real(distance_search_layers_ + 1) * bin_h_);
    }

    static Real pointTriangleDistanceSquared(const Vecd &p, const Triangle &tri)
    {
        const Vecd ab = tri.b - tri.a;
        const Vecd ac = tri.c - tri.a;
        const Vecd ap = p - tri.a;
        Real d1 = ab.dot(ap);
        Real d2 = ac.dot(ap);
        if (d1 <= Real(0.0) && d2 <= Real(0.0)) return (p - tri.a).squaredNorm();

        const Vecd bp = p - tri.b;
        Real d3 = ab.dot(bp);
        Real d4 = ac.dot(bp);
        if (d3 >= Real(0.0) && d4 <= d3) return (p - tri.b).squaredNorm();

        Real vc = d1 * d4 - d3 * d2;
        if (vc <= Real(0.0) && d1 >= Real(0.0) && d3 <= Real(0.0))
        {
            Real v = d1 / (d1 - d3);
            Vecd q = tri.a + v * ab;
            return (p - q).squaredNorm();
        }

        const Vecd cp = p - tri.c;
        Real d5 = ab.dot(cp);
        Real d6 = ac.dot(cp);
        if (d6 >= Real(0.0) && d5 <= d6) return (p - tri.c).squaredNorm();

        Real vb = d5 * d2 - d1 * d6;
        if (vb <= Real(0.0) && d2 >= Real(0.0) && d6 <= Real(0.0))
        {
            Real w = d2 / (d2 - d6);
            Vecd q = tri.a + w * ac;
            return (p - q).squaredNorm();
        }

        Real va = d3 * d6 - d5 * d4;
        if (va <= Real(0.0) && (d4 - d3) >= Real(0.0) && (d5 - d6) >= Real(0.0))
        {
            Real w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            Vecd q = tri.b + w * (tri.c - tri.b);
            return (p - q).squaredNorm();
        }

        Real denom = Real(1.0) / (va + vb + vc);
        Real v = vb * denom;
        Real w = vc * denom;
        Vecd q = tri.a + ab * v + ac * w;
        return (p - q).squaredNorm();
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
            Triangle tri;
            Real v10 = v1[0], v11 = v1[1], v12 = v1[2];
            Real v20 = v2[0], v21 = v2[1], v22 = v2[2];
            Real v30 = v3[0], v31 = v3[1], v32 = v3[2];
            tri.a = scale_ * Vecd(v10, v11, v12);
            tri.b = scale_ * Vecd(v20, v21, v22);
            tri.c = scale_ * Vecd(v30, v31, v32);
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
                if (vertices.size() == 3) triangles_.push_back({vertices[0], vertices[1], vertices[2]});
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }
};

//==============================================================================
// 写 ASCII STL slab，用于自动生成前端壁面薄层；不再生成长方体流体域。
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


// 生成圆柱前端壁面薄层，而不是矩形 slab。
// 当前验证算例为 x 轴圆柱：front_x 为燃烧室前端壁面位置，薄层位于 [front_x-thickness, front_x]。
// 这样 ParaView 中 solid wall 不再显示为方形板，fluid-wall contact 也不再包含圆柱外角部无效壁面粒子。
static void writeFrontWallDiskSTL(const std::string &filename,
                                  Real front_x,
                                  const Vecd &original_min,
                                  const Vecd &original_max,
                                  Real thickness,
                                  Real radial_padding,
                                  int segments = 96)
{
    std::vector<TriOut> tris;
    segments = std::max(segments, 24);

    const Real x0 = front_x - thickness;
    const Real x1 = front_x;
    const Real cy = Real(0.5) * (original_min[1] + original_max[1]);
    const Real cz = Real(0.5) * (original_min[2] + original_max[2]);
    const Real ry = Real(0.5) * (original_max[1] - original_min[1]);
    const Real rz = Real(0.5) * (original_max[2] - original_min[2]);
    const Real radius = SMIN(ry, rz) + radial_padding;

    Vecd c0(x0, cy, cz);
    Vecd c1(x1, cy, cz);

    for (int i = 0; i < segments; ++i)
    {
        const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
        const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);

        Vecd p00(x0, cy + radius * std::cos(a0), cz + radius * std::sin(a0));
        Vecd p01(x0, cy + radius * std::cos(a1), cz + radius * std::sin(a1));
        Vecd p10(x1, cy + radius * std::cos(a0), cz + radius * std::sin(a0));
        Vecd p11(x1, cy + radius * std::cos(a1), cz + radius * std::sin(a1));

        // 圆柱侧壁
        tris.push_back({p00, p01, p11});
        tris.push_back({p00, p11, p10});

        // x0 端盖，外法向约为 -x
        tris.push_back({c0, p01, p00});

        // x1 端盖，外法向约为 +x
        tris.push_back({c1, p10, p11});
    }

    writeAsciiSTL(filename, "front_wall_disk_slab", tris);
}

// 生成当前 x 轴圆柱验证算例的“预填充流体可达区域”。
// 该闭合体不是壁面，而是用于 FluidBody 初始布粒：
//   1) x_front <= x <= x_outlet: 半径为 side_fill_radius，覆盖原始燃烧室 + 侧壁入口 buffer/storage；
//   2) x_outlet <= x <= x_back: 半径为 outlet_fill_radius，覆盖出口压力 buffer；
//   3) 若两个半径不同，在 x_outlet 处自动添加环形台阶面，使 STL 保持闭合。
// 这避免了入口/出口外侧区域初始为空，后续靠主流体先填充而引入密度亏空和压力异常。
static void writeAxisXReachableFluidRegionSTL(const std::string &filename,
                                              Real x_front,
                                              Real x_outlet,
                                              Real x_back,
                                              Real cy,
                                              Real cz,
                                              Real side_fill_radius,
                                              Real outlet_fill_radius,
                                              int segments = 128)
{
    std::vector<TriOut> tris;
    segments = std::max(segments, 32);

    const Real eps = Real(1.0e-12);
    x_back = std::max(x_back, x_outlet + eps);
    side_fill_radius = std::max(side_fill_radius, eps);
    outlet_fill_radius = std::max(outlet_fill_radius, eps);

    auto point = [&](Real x, Real r, Real a) -> Vecd
    {
        return Vecd(x, cy + r * std::cos(a), cz + r * std::sin(a));
    };

    auto addOuterCylinder = [&](Real xa, Real xb, Real r)
    {
        if (xb <= xa + eps || r <= eps) return;
        for (int i = 0; i < segments; ++i)
        {
            const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
            const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);
            Vecd p00 = point(xa, r, a0);
            Vecd p01 = point(xa, r, a1);
            Vecd p10 = point(xb, r, a0);
            Vecd p11 = point(xb, r, a1);
            // 外圆柱面，外法向径向向外。
            tris.push_back({p00, p11, p10});
            tris.push_back({p00, p01, p11});
        }
    };

    auto addDiskCap = [&](Real x, Real r, bool normal_positive_x)
    {
        if (r <= eps) return;
        Vecd c(x, cy, cz);
        for (int i = 0; i < segments; ++i)
        {
            const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
            const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);
            Vecd p0 = point(x, r, a0);
            Vecd p1 = point(x, r, a1);
            if (normal_positive_x)
                tris.push_back({c, p0, p1});
            else
                tris.push_back({c, p1, p0});
        }
    };

    auto addAnnularStep = [&](Real x, Real r_left, Real r_right)
    {
        if (std::fabs(r_left - r_right) <= eps) return;
        const Real ri = std::min(r_left, r_right);
        const Real ro = std::max(r_left, r_right);
        const bool normal_positive_x = (r_left > r_right); // 缩径台阶：外法向 +x；扩径台阶：外法向 -x。

        for (int i = 0; i < segments; ++i)
        {
            const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
            const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);
            Vecd i0 = point(x, ri, a0);
            Vecd i1 = point(x, ri, a1);
            Vecd o0 = point(x, ro, a0);
            Vecd o1 = point(x, ro, a1);
            if (normal_positive_x)
            {
                tris.push_back({i0, o0, o1});
                tris.push_back({i0, o1, i1});
            }
            else
            {
                tris.push_back({i0, o1, o0});
                tris.push_back({i0, i1, o1});
            }
        }
    };

    addOuterCylinder(x_front, x_outlet, side_fill_radius);
    addOuterCylinder(x_outlet, x_back, outlet_fill_radius);
    addDiskCap(x_front, side_fill_radius, false);  // 前端外法向 -x
    addDiskCap(x_back, outlet_fill_radius, true);  // 出口 buffer 末端外法向 +x
    addAnnularStep(x_outlet, side_fill_radius, outlet_fill_radius);

    writeAsciiSTL(filename, "axis_x_reachable_fluid_region", tris);
}

// 生成“前端圆盘 + 外侧圆柱约束壳”的自动壁面。
// 当前验证算例几何：x 轴圆柱，侧壁为入口，后端为出口。
// 该壁面只在入口 storage 外侧形成一层圆柱外壳，不堵住 x_max 的中心出口区域。
static void writeAxisXCylindricalConfinementWallSTL(const std::string &filename,
                                                    Real x_front,
                                                    Real x_back,
                                                    Real cy,
                                                    Real cz,
                                                    Real chamber_radius,
                                                    Real confinement_inner_radius,
                                                    Real thickness,
                                                    int segments = 128)
{
    (void)chamber_radius;
    std::vector<TriOut> tris;
    segments = std::max(segments, 32);

    const Real xs = x_front - thickness;
    const Real xe = x_back;
    const Real r_front = confinement_inner_radius;
    const Real r0 = confinement_inner_radius;
    const Real r1 = confinement_inner_radius + thickness;

    // 1) 前端圆盘实体壁面，半径扩展到 confinement_inner_radius，防止外侧 storage 区域从前端漏出。
    Vecd cf0(xs, cy, cz);
    Vecd cf1(x_front, cy, cz);
    for (int i = 0; i < segments; ++i)
    {
        const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
        const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);
        Vecd p00(xs, cy + r_front * std::cos(a0), cz + r_front * std::sin(a0));
        Vecd p01(xs, cy + r_front * std::cos(a1), cz + r_front * std::sin(a1));
        Vecd p10(x_front, cy + r_front * std::cos(a0), cz + r_front * std::sin(a0));
        Vecd p11(x_front, cy + r_front * std::cos(a1), cz + r_front * std::sin(a1));
        tris.push_back({p00, p01, p11});
        tris.push_back({p00, p11, p10});
        tris.push_back({cf0, p01, p00});
        tris.push_back({cf1, p10, p11});
    }

    // 2) 入口外侧圆柱约束壳：r in [r0, r1]，x in [x_front-thickness, x_back]。
    // 壳体为封闭薄壁体，因此可用于 StlClosedVolumeShape 生成 solid wall particles。
    for (int i = 0; i < segments; ++i)
    {
        const Real a0 = Real(2.0) * Pi * Real(i) / Real(segments);
        const Real a1 = Real(2.0) * Pi * Real(i + 1) / Real(segments);

        Vecd i_s0(xs, cy + r0 * std::cos(a0), cz + r0 * std::sin(a0));
        Vecd i_s1(xs, cy + r0 * std::cos(a1), cz + r0 * std::sin(a1));
        Vecd i_e0(xe, cy + r0 * std::cos(a0), cz + r0 * std::sin(a0));
        Vecd i_e1(xe, cy + r0 * std::cos(a1), cz + r0 * std::sin(a1));

        Vecd o_s0(xs, cy + r1 * std::cos(a0), cz + r1 * std::sin(a0));
        Vecd o_s1(xs, cy + r1 * std::cos(a1), cz + r1 * std::sin(a1));
        Vecd o_e0(xe, cy + r1 * std::cos(a0), cz + r1 * std::sin(a0));
        Vecd o_e1(xe, cy + r1 * std::cos(a1), cz + r1 * std::sin(a1));

        // 内圆柱面：solid 的外法向指向流体一侧，即径向向内。
        tris.push_back({i_s0, i_e0, i_e1});
        tris.push_back({i_s0, i_e1, i_s1});

        // 外圆柱面：径向向外。
        tris.push_back({o_s0, o_s1, o_e1});
        tris.push_back({o_s0, o_e1, o_e0});

        // x = xs 端部 annular cap，外法向约 -x。
        tris.push_back({i_s0, o_s1, o_s0});
        tris.push_back({i_s0, i_s1, o_s1});

        // x = xe 端部 annular cap，中心出口不封堵，只封闭壳体本身。
        tris.push_back({i_e0, o_e0, o_e1});
        tris.push_back({i_e0, o_e1, i_e1});
    }

    writeAsciiSTL(filename, "axis_x_cylindrical_confinement_wall", tris);
}

// 只生成前端壁面薄层，而不是生成完整长方体外壳。
// 对当前验证算例：圆柱轴线沿 x，前端 x = original_min[0] 为壁面；
// 侧壁为入口，后端为出口，因此无需在侧面和出口外生成大量壁面粒子。
static void writeFrontWallSlabSTL(const std::string &filename,
                                  Real front_x,
                                  const Vecd &original_min,
                                  const Vecd &original_max,
                                  Real thickness,
                                  Real lateral_padding)
{
    std::vector<TriOut> tris;
    Vecd bmin(front_x - thickness,
              original_min[1] - lateral_padding,
              original_min[2] - lateral_padding);
    Vecd bmax(front_x,
              original_max[1] + lateral_padding,
              original_max[2] + lateral_padding);
    addBoxTriangles(bmin, bmax, tris);
    writeAsciiSTL(filename, "front_wall_slab", tris);
}

//==============================================================================
// 曲面 STL 入口/出口查询：
// 1) 对每个三角片按 fluid_bulk_reference 自动统一“指向流体域内部”的法向；
// 2) query(position) 返回最近三角片、最近点、局部内法向、有符号内向距离；
// 3) 支持入口回收粒子按面积在入口曲面上确定性采样。
//==============================================================================

class CurvedSurfaceFromSTL
{
public:
    struct Triangle
    {
        Vecd a, b, c;
        Vecd inward_normal;
        Vecd centroid;
        Vecd bmin, bmax;
        Real area;
        Real cumulative_area;
    };

    struct Query
    {
        Real signed_inward_distance;
        Real distance_to_surface;
        bool inside_lateral_extent;
        Vecd inward_normal;
        Vecd closest_point;
        size_t triangle_index;
    };

    struct SamplePoint
    {
        Vecd point;
        Vecd inward_normal;
    };

private:
    std::vector<Triangle> triangles_;
    Vecd reference_point_;
    Real scale_;
    Real max_query_distance_;
    Vecd center_;
    Vecd mean_inward_normal_;
    Real area_;
    Vecd bmin_, bmax_;
    Real cell_size_;
    Vecd grid_min_, grid_max_;
    std::array<int, 3> grid_dims_;
    std::vector<std::vector<size_t>> cell_triangle_indices_;

public:
    CurvedSurfaceFromSTL(const std::string &filename,
                         Real scale,
                         const Vecd &reference_point,
                         Real max_query_distance)
        : reference_point_(reference_point),
          scale_(scale),
          max_query_distance_(max_query_distance),
          center_(Vecd::Zero()),
          mean_inward_normal_(Vecd(1.0, 0.0, 0.0)),
          area_(0.0),
          cell_size_(1.0),
          grid_dims_{{1, 1, 1}}
    {
        bool ok = loadBinarySTL(filename);
        if (!ok) ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty()) throw std::runtime_error("Failed to load curved STL surface: " + filename);
        buildGeometry();
    }

    Query query(const Vecd &position) const
    {
        Query q;
        q.signed_inward_distance = mean_inward_normal_.dot(position - center_);
        q.distance_to_surface = std::abs(q.signed_inward_distance);
        q.inside_lateral_extent = false;
        q.inward_normal = mean_inward_normal_;
        q.closest_point = center_;
        q.triangle_index = 0;

        // 一级筛选：粒子远离入口/出口曲面的扩展包围盒时，直接返回。
        // 这一步可避免绝大部分主流体粒子每个时间步遍历 STL 三角片。
        if (!insideBox(position, bmin_, bmax_))
            return q;

        int ix = static_cast<int>(std::floor((position[0] - grid_min_[0]) / cell_size_));
        int iy = static_cast<int>(std::floor((position[1] - grid_min_[1]) / cell_size_));
        int iz = static_cast<int>(std::floor((position[2] - grid_min_[2]) / cell_size_));
        if (ix < 0 || iy < 0 || iz < 0 ||
            ix >= grid_dims_[0] || iy >= grid_dims_[1] || iz >= grid_dims_[2])
            return q;

        size_t cid = cellIndex(ix, iy, iz);
        if (cid >= cell_triangle_indices_.size() || cell_triangle_indices_[cid].empty())
            return q;

        Real best_d2 = std::numeric_limits<Real>::max();
        const auto &candidates = cell_triangle_indices_[cid];
        for (size_t local = 0; local < candidates.size(); ++local)
        {
            size_t k = candidates[local];
            const auto &tri = triangles_[k];
            Vecd cp = closestPointOnTriangle(position, tri.a, tri.b, tri.c);
            Real d2 = (position - cp).squaredNorm();
            if (d2 < best_d2)
            {
                best_d2 = d2;
                q.closest_point = cp;
                q.inward_normal = tri.inward_normal;
                q.triangle_index = k;
            }
        }

        if (best_d2 == std::numeric_limits<Real>::max()) return q;

        q.distance_to_surface = std::sqrt(std::max(best_d2, Real(0.0)));
        q.signed_inward_distance = q.inward_normal.dot(position - q.closest_point);
        q.inside_lateral_extent = q.distance_to_surface <= max_query_distance_;
        return q;
    }

    SamplePoint samplePointByIndex(size_t particle_index, size_t recycle_count) const
    {
        Real r_area = unitHash(particle_index, recycle_count, 17);
        Real target = r_area * area_;
        auto it = std::lower_bound(triangles_.begin(), triangles_.end(), target,
                                   [](const Triangle &tri, Real value)
                                   { return tri.cumulative_area < value; });
        if (it == triangles_.end()) it = std::prev(triangles_.end());
        const Triangle &tri = *it;

        Real r1 = unitHash(particle_index, recycle_count, 29);
        Real r2 = unitHash(particle_index, recycle_count, 43);
        Real sr1 = std::sqrt(r1);
        Real w0 = Real(1.0) - sr1;
        Real w1 = sr1 * (Real(1.0) - r2);
        Real w2 = sr1 * r2;

        SamplePoint sp;
        sp.point = w0 * tri.a + w1 * tri.b + w2 * tri.c;
        sp.inward_normal = tri.inward_normal;
        return sp;
    }

    const Vecd &center() const { return center_; }
    const Vecd &inwardNormal() const { return mean_inward_normal_; }
    Real totalArea() const { return area_; }
    Real maxPlanarityError() const { return 0.0; }
    size_t triangleCount() const { return triangles_.size(); }
    Real maxQueryDistance() const { return max_query_distance_; }
    const Vecd &bboxMin() const { return bmin_; }
    const Vecd &bboxMax() const { return bmax_; }

private:
    void buildGeometry()
    {
        area_ = 0.0;
        center_ = Vecd::Zero();
        mean_inward_normal_ = Vecd::Zero();
        bmin_ = std::numeric_limits<Real>::max() * Vecd::Ones();
        bmax_ = -std::numeric_limits<Real>::max() * Vecd::Ones();

        for (auto &tri : triangles_)
        {
            Vecd geom = (tri.b - tri.a).cross(tri.c - tri.a);
            tri.area = Real(0.5) * geom.norm();
            tri.centroid = (tri.a + tri.b + tri.c) / Real(3.0);
            tri.bmin = componentMin(componentMin(tri.a, tri.b), tri.c);
            tri.bmax = componentMax(componentMax(tri.a, tri.b), tri.c);
            if (tri.area <= TinyReal) continue;

            Vecd n = safeNormalize(geom, Vecd(1.0, 0.0, 0.0));
            if (n.dot(reference_point_ - tri.centroid) < Real(0.0)) n = -n;
            tri.inward_normal = n;

            area_ += tri.area;
            center_ += tri.area * tri.centroid;
            mean_inward_normal_ += tri.area * tri.inward_normal;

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

        if (area_ <= TinyReal) throw std::runtime_error("Curved STL surface area is zero.");
        center_ /= area_;
        mean_inward_normal_ = safeNormalize(mean_inward_normal_, Vecd(1.0, 0.0, 0.0));

        Real eps = max_query_distance_ + Real(1.0e-8) * std::max((bmax_ - bmin_).norm(), Real(1.0));
        bmin_ -= eps * Vecd::Ones();
        bmax_ += eps * Vecd::Ones();

        Real accumulated = 0.0;
        for (auto &tri : triangles_)
        {
            accumulated += tri.area;
            tri.cumulative_area = accumulated;
        }
        if (!triangles_.empty()) triangles_.back().cumulative_area = area_;

        buildAccelerationGrid();
    }

    void buildAccelerationGrid()
    {
        grid_min_ = bmin_;
        grid_max_ = bmax_;
        Real diag = std::max((grid_max_ - grid_min_).norm(), Real(1.0e-8));
        cell_size_ = std::max(max_query_distance_, diag / Real(64.0));
        cell_size_ = std::max(cell_size_, Real(1.0e-8));

        for (int k = 0; k < 3; ++k)
        {
            grid_dims_[k] = std::max(1, static_cast<int>(std::ceil((grid_max_[k] - grid_min_[k]) / cell_size_)));
            grid_dims_[k] = std::min(grid_dims_[k], 256);
        }

        cell_size_ = std::max({(grid_max_[0] - grid_min_[0]) / Real(grid_dims_[0]),
                               (grid_max_[1] - grid_min_[1]) / Real(grid_dims_[1]),
                               (grid_max_[2] - grid_min_[2]) / Real(grid_dims_[2]),
                               Real(1.0e-8)});

        size_t ncell = static_cast<size_t>(grid_dims_[0]) *
                       static_cast<size_t>(grid_dims_[1]) *
                       static_cast<size_t>(grid_dims_[2]);
        cell_triangle_indices_.clear();
        cell_triangle_indices_.resize(ncell);

        for (size_t ti = 0; ti < triangles_.size(); ++ti)
        {
            const Triangle &tri = triangles_[ti];
            Vecd tbmin = tri.bmin - max_query_distance_ * Vecd::Ones();
            Vecd tbmax = tri.bmax + max_query_distance_ * Vecd::Ones();
            int i0 = clampCellIndex(0, static_cast<int>(std::floor((tbmin[0] - grid_min_[0]) / cell_size_)));
            int j0 = clampCellIndex(1, static_cast<int>(std::floor((tbmin[1] - grid_min_[1]) / cell_size_)));
            int k0 = clampCellIndex(2, static_cast<int>(std::floor((tbmin[2] - grid_min_[2]) / cell_size_)));
            int i1 = clampCellIndex(0, static_cast<int>(std::floor((tbmax[0] - grid_min_[0]) / cell_size_)));
            int j1 = clampCellIndex(1, static_cast<int>(std::floor((tbmax[1] - grid_min_[1]) / cell_size_)));
            int k1 = clampCellIndex(2, static_cast<int>(std::floor((tbmax[2] - grid_min_[2]) / cell_size_)));

            for (int i = i0; i <= i1; ++i)
                for (int j = j0; j <= j1; ++j)
                    for (int k = k0; k <= k1; ++k)
                        cell_triangle_indices_[cellIndex(i, j, k)].push_back(ti);
        }

        size_t filled = 0, refs = 0;
        for (const auto &v : cell_triangle_indices_)
        {
            if (!v.empty()) ++filled;
            refs += v.size();
        }
        if (!CaseParam::concise_logging)
        {
            std::cout << "[CurvedSurfaceAccel] cells=(" << grid_dims_[0] << ", "
                      << grid_dims_[1] << ", " << grid_dims_[2] << ")"
                      << ", cell_size=" << cell_size_
                      << ", filled_cells=" << filled
                      << ", triangle_refs=" << refs << std::endl;
        }
    }

    int clampCellIndex(int axis, int value) const
    {
        return std::max(0, std::min(grid_dims_[axis] - 1, value));
    }

    size_t cellIndex(int i, int j, int k) const
    {
        return (static_cast<size_t>(i) * static_cast<size_t>(grid_dims_[1])
                + static_cast<size_t>(j)) * static_cast<size_t>(grid_dims_[2])
                + static_cast<size_t>(k);
    }

    static Vecd closestPointOnTriangle(const Vecd &p, const Vecd &a, const Vecd &b, const Vecd &c)
    {
        // Ericson, Real-Time Collision Detection, closest point on triangle.
        Vecd ab = b - a;
        Vecd ac = c - a;
        Vecd ap = p - a;
        Real d1 = ab.dot(ap);
        Real d2 = ac.dot(ap);
        if (d1 <= Real(0.0) && d2 <= Real(0.0)) return a;

        Vecd bp = p - b;
        Real d3 = ab.dot(bp);
        Real d4 = ac.dot(bp);
        if (d3 >= Real(0.0) && d4 <= d3) return b;

        Real vc = d1 * d4 - d3 * d2;
        if (vc <= Real(0.0) && d1 >= Real(0.0) && d3 <= Real(0.0))
        {
            Real v = d1 / (d1 - d3);
            return a + v * ab;
        }

        Vecd cp = p - c;
        Real d5 = ab.dot(cp);
        Real d6 = ac.dot(cp);
        if (d6 >= Real(0.0) && d5 <= d6) return c;

        Real vb = d5 * d2 - d1 * d6;
        if (vb <= Real(0.0) && d2 >= Real(0.0) && d6 <= Real(0.0))
        {
            Real w = d2 / (d2 - d6);
            return a + w * ac;
        }

        Real va = d3 * d6 - d5 * d4;
        if (va <= Real(0.0) && (d4 - d3) >= Real(0.0) && (d5 - d6) >= Real(0.0))
        {
            Real w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return b + w * (c - b);
        }

        Real denom = Real(1.0) / (va + vb + vc);
        Real v = vb * denom;
        Real w = vc * denom;
        return a + ab * v + ac * w;
    }

    static uint64_t splitmix64(uint64_t x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static Real unitHash(size_t i, size_t j, uint64_t salt)
    {
        uint64_t x = static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
        x ^= static_cast<uint64_t>(j + 1) * 0xbf58476d1ce4e5b9ULL;
        x ^= salt * 0x94d049bb133111ebULL;
        uint64_t h = splitmix64(x);
        return Real((h >> 11) * (1.0 / 9007199254740992.0));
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
            tri.a = scale_ * Vecd(Real(v1[0]), Real(v1[1]), Real(v1[2]));
            tri.b = scale_ * Vecd(Real(v2[0]), Real(v2[1]), Real(v2[2]));
            tri.c = scale_ * Vecd(Real(v3[0]), Real(v3[1]), Real(v3[2]));
            tri.inward_normal = Vecd::Zero();
            tri.centroid = Vecd::Zero();
            tri.area = 0.0;
            tri.cumulative_area = 0.0;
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
                    Triangle tri;
                    tri.a = vertices[0];
                    tri.b = vertices[1];
                    tri.c = vertices[2];
                    tri.inward_normal = Vecd::Zero();
                    tri.centroid = Vecd::Zero();
                    tri.area = 0.0;
                    tri.cumulative_area = 0.0;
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
// 全场压力/密度统计：默认统计所有真实流体粒子，同时区分原始燃烧室内和扩展 buffer 区。
//==============================================================================

class FluidFieldAverages
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Real *rho_;
    Real *p_;
    Vecd original_min_, original_max_, center_;
    Real radius_, dp_;
    const ClosedSTLVolumeIndicator *original_fluid_indicator_;

    struct Stats
    {
        size_t count = 0;
        Real p_sum = Real(0.0), rho_sum = Real(0.0);
        Real p_min = std::numeric_limits<Real>::max();
        Real p_max = -std::numeric_limits<Real>::max();
        Real rho_min = std::numeric_limits<Real>::max();
        Real rho_max = -std::numeric_limits<Real>::max();

        void add(Real p, Real rho)
        {
            ++count;
            p_sum += p;
            rho_sum += rho;
            p_min = std::min(p_min, p);
            p_max = std::max(p_max, p);
            rho_min = std::min(rho_min, rho);
            rho_max = std::max(rho_max, rho);
        }
    };

public:
    FluidFieldAverages(FluidBody &fluid_body,
                       const Vecd &original_min,
                       const Vecd &original_max,
                       Real particle_spacing,
                       const ClosedSTLVolumeIndicator *original_fluid_indicator = nullptr)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          original_min_(original_min), original_max_(original_max), dp_(particle_spacing),
          original_fluid_indicator_(original_fluid_indicator)
    {
        center_ = Real(0.5) * (original_min_ + original_max_);
        const Real ry = Real(0.5) * (original_max_[1] - original_min_[1]);
        const Real rz = Real(0.5) * (original_max_[2] - original_min_[2]);
        radius_ = SMIN(ry, rz);
        std::cout << "[FieldMean] original_domain indicator = "
                  << (original_fluid_indicator_ ? "input fluid.stl closed volume" : "legacy axis-x cylinder")
                  << std::endl;
    }

    void exec(const std::string &label, bool print_detail = true)
    {
        const size_t total = particles_.TotalRealParticles();
        const Real x_margin = Real(0.25) * dp_;
        const Real r_margin = Real(0.25) * dp_;
        Stats all, original, buffer;

        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            bool inside_original = false;
            if (original_fluid_indicator_)
            {
                inside_original = original_fluid_indicator_->contains(x);
            }
            else
            {
                const Real dy = x[1] - center_[1];
                const Real dz = x[2] - center_[2];
                const Real r = std::sqrt(dy * dy + dz * dz);
                inside_original =
                    (x[0] >= original_min_[0] - x_margin) &&
                    (x[0] <= original_max_[0] + x_margin) &&
                    (r <= radius_ + r_margin);
            }

            all.add(p_[i], rho_[i]);
            if (inside_original) original.add(p_[i], rho_[i]);
            else buffer.add(p_[i], rho_[i]);
        }

        auto printOne = [&](const char *name, const Stats &st)
        {
            if (st.count == 0)
            {
                std::cout << "[FieldMean] " << label << " " << name << ": count=0" << std::endl;
                return;
            }
            std::cout << std::fixed << std::setprecision(9)
                      << "[FieldMean] " << label << " " << name
                      << ": count=" << st.count
                      << ", p_mean=" << st.p_sum / Real(st.count)
                      << ", rho_mean=" << st.rho_sum / Real(st.count);
            if (print_detail)
            {
                std::cout << ", p_min=" << st.p_min
                          << ", p_max=" << st.p_max
                          << ", rho_min=" << st.rho_min
                          << ", rho_max=" << st.rho_max;
            }
            std::cout << std::endl;
        };

        printOne("all", all);
        printOne("original_domain", original);
        printOne("extended_buffer", buffer);
    }
};

//==============================================================================
// 极简粒子标记：只输出两个字段
//   FluidDomainTag  : 1=原始燃烧室流体域内，0=原始燃烧室流体域外
//   ControlPartTag  : 0=普通流体区，1=入口内侧控制层，2=入口外侧 buffer，
//                     3=入口 storage/recycle 层，4=出口内侧采样层，
//                     5=出口外侧压力 buffer，6=前端壁面附近层，9=外部非控制区
//==============================================================================

class MinimalTwoFieldTagging
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Real *fluid_domain_tag_;
    Real *control_part_tag_;

    Vecd original_min_, original_max_, center_;
    Real radius_, radius_with_margin_, dp_;
    const PrecomputedFluidSDF *original_fluid_sdf_;
    CurvedSurfaceFromSTL *inlet_surface_;
    CurvedSurfaceFromSTL *outlet_surface_;
    Real inlet_outer_thickness_, inlet_storage_thickness_, inlet_inner_thickness_;
    Real outlet_outer_thickness_, outlet_inner_thickness_;
    Real front_layer_thickness_;

public:
    MinimalTwoFieldTagging(FluidBody &fluid_body,
                           const Vecd &original_min, const Vecd &original_max,
                           Real particle_spacing,
                           Real inlet_outer_thickness,
                           Real inlet_storage_thickness,
                           Real inlet_inner_thickness,
                           Real outlet_outer_thickness,
                           Real outlet_inner_thickness,
                           Real front_layer_thickness,
                           const PrecomputedFluidSDF *original_fluid_sdf = nullptr,
                           CurvedSurfaceFromSTL *inlet_surface = nullptr,
                           CurvedSurfaceFromSTL *outlet_surface = nullptr)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          original_min_(original_min), original_max_(original_max),
          dp_(particle_spacing),
          original_fluid_sdf_(original_fluid_sdf),
          inlet_surface_(inlet_surface),
          outlet_surface_(outlet_surface),
          inlet_outer_thickness_(inlet_outer_thickness),
          inlet_storage_thickness_(inlet_storage_thickness),
          inlet_inner_thickness_(inlet_inner_thickness),
          outlet_outer_thickness_(outlet_outer_thickness),
          outlet_inner_thickness_(outlet_inner_thickness),
          front_layer_thickness_(front_layer_thickness)
    {
        center_ = Real(0.5) * (original_min_ + original_max_);
        const Real ry = Real(0.5) * (original_max_[1] - original_min_[1]);
        const Real rz = Real(0.5) * (original_max_[2] - original_min_[2]);
        radius_ = SMIN(ry, rz);
        // FluidDomainTag 只用于 ParaView 区分“原始真实流体域”和外侧控制层。
        // 这里不再使用 0.25dp 的较大径向余量，否则少量外侧加速层粒子会被误归入 FluidDomainTag=1。
        radius_with_margin_ = radius_ + Real(0.03) * dp_;

        particles_.registerStateVariable<Real>("FluidDomainTag");
        particles_.registerStateVariable<Real>("ControlPartTag");
        fluid_domain_tag_ = particles_.getVariableDataByName<Real>("FluidDomainTag");
        control_part_tag_ = particles_.getVariableDataByName<Real>("ControlPartTag");

        if (!CaseParam::concise_logging)
        {
            std::cout << std::fixed << std::setprecision(9)
                      << "[MinimalTags] enabled: FluidDomainTag + ControlPartTag only. "
                      << "FluidDomainTag indicator="
                      << (original_fluid_sdf_ ? "precomputed fluid.stl SDF" : "legacy axis-x cylinder")
                      << ", control-tags=" << ((inlet_surface_ && outlet_surface_) ? "inlet/outlet STL" : "legacy axis-x cylinder")
                      << ", axis=x radius=" << radius_
                      << ", radius_with_margin=" << radius_with_margin_ << std::endl;
        }
    }

    Real signedDistanceToInlet(const Vecd &x, const CurvedSurfaceFromSTL::Query &q) const
    {
        if (original_fluid_sdf_)
        {
            const Real phi = original_fluid_sdf_->signedDistance(x);
            const bool inside_fluid = phi <= original_fluid_sdf_->insideTolerance();
            return inside_fluid ? q.distance_to_surface : -q.distance_to_surface;
        }
        return q.signed_inward_distance;
    }

    void exec(bool print_summary = false)
    {
        const size_t total = particles_.TotalRealParticles();
        size_t n_inside = 0, n_outside = 0;
        size_t n_main = 0, n_inlet_inner = 0, n_inlet_outer = 0, n_storage = 0;
        size_t n_outlet_inner = 0, n_outlet_outer = 0, n_front = 0, n_external_uncontrolled = 0;

        const Real x_margin = Real(0.25) * dp_;
        const bool use_stl_control_tags = (inlet_surface_ != nullptr) && (outlet_surface_ != nullptr);

        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            const Real dy = x[1] - center_[1];
            const Real dz = x[2] - center_[2];
            const Real r = std::sqrt(dy * dy + dz * dz);
            const Real side_signed_distance = radius_ - r;
            const Real outlet_signed_distance_x = original_max_[0] - x[0];
            const Real front_signed_distance = x[0] - original_min_[0];

            bool inside_original = false;
            if (original_fluid_sdf_)
            {
                inside_original = original_fluid_sdf_->contains(x);
            }
            else
            {
                inside_original =
                    (x[0] >= original_min_[0] - x_margin) &&
                    (x[0] <= original_max_[0] + x_margin) &&
                    (r <= radius_with_margin_);
            }

            fluid_domain_tag_[i] = inside_original ? Real(1.0) : Real(0.0);
            if (inside_original) ++n_inside; else ++n_outside;

            Real tag = Real(0.0);
            bool tagged = false;

            if (front_signed_distance >= Real(0.0) &&
                front_signed_distance <= front_layer_thickness_ &&
                (inside_original || !use_stl_control_tags))
            {
                tag = Real(6.0);
                ++n_front;
                tagged = true;
            }

            if (!tagged && use_stl_control_tags)
            {
                auto oq = outlet_surface_->query(x);
                if (oq.inside_lateral_extent)
                {
                    const Real d_out = oq.signed_inward_distance;
                    if (d_out >= Real(0.0) && d_out <= outlet_inner_thickness_)
                    {
                        tag = Real(4.0);
                        ++n_outlet_inner;
                        tagged = true;
                    }
                    else if (d_out < Real(0.0) && d_out >= -outlet_outer_thickness_)
                    {
                        tag = Real(5.0);
                        ++n_outlet_outer;
                        tagged = true;
                    }
                }
            }
            else if (!tagged)
            {
                const bool near_outlet_radial_extent = (r <= radius_ + inlet_outer_thickness_ + inlet_storage_thickness_ + dp_);
                if (near_outlet_radial_extent &&
                    outlet_signed_distance_x >= Real(0.0) &&
                    outlet_signed_distance_x <= outlet_inner_thickness_)
                {
                    tag = Real(4.0);
                    ++n_outlet_inner;
                    tagged = true;
                }
                else if (near_outlet_radial_extent &&
                         outlet_signed_distance_x < Real(0.0) &&
                         outlet_signed_distance_x >= -outlet_outer_thickness_)
                {
                    tag = Real(5.0);
                    ++n_outlet_outer;
                    tagged = true;
                }
            }

            if (!tagged && use_stl_control_tags)
            {
                auto iq = inlet_surface_->query(x);
                if (iq.inside_lateral_extent)
                {
                    const Real d_in = signedDistanceToInlet(x, iq);
                    if (d_in >= Real(0.0) && d_in <= inlet_inner_thickness_)
                    {
                        tag = Real(1.0);
                        ++n_inlet_inner;
                        tagged = true;
                    }
                    else if (d_in < Real(0.0) && d_in >= -inlet_outer_thickness_)
                    {
                        tag = Real(2.0);
                        ++n_inlet_outer;
                        tagged = true;
                    }
                    else if (d_in < -inlet_outer_thickness_ &&
                             d_in >= -(inlet_outer_thickness_ + inlet_storage_thickness_))
                    {
                        tag = Real(3.0);
                        ++n_storage;
                        tagged = true;
                    }
                }
            }
            else if (!tagged)
            {
                const bool near_cylindrical_side_x =
                    (x[0] >= original_min_[0] - x_margin) && (x[0] <= original_max_[0] + x_margin);
                if (near_cylindrical_side_x &&
                    side_signed_distance >= Real(0.0) &&
                    side_signed_distance <= inlet_inner_thickness_)
                {
                    tag = Real(1.0);
                    ++n_inlet_inner;
                    tagged = true;
                }
                else if (near_cylindrical_side_x &&
                         side_signed_distance < Real(0.0) &&
                         side_signed_distance >= -inlet_outer_thickness_)
                {
                    tag = Real(2.0);
                    ++n_inlet_outer;
                    tagged = true;
                }
                else if (near_cylindrical_side_x &&
                         side_signed_distance < -inlet_outer_thickness_ &&
                         side_signed_distance >= -(inlet_outer_thickness_ + inlet_storage_thickness_))
                {
                    tag = Real(3.0);
                    ++n_storage;
                    tagged = true;
                }
            }

            if (!tagged)
            {
                if (!inside_original)
                {
                    tag = Real(9.0);
                    ++n_external_uncontrolled;
                }
                else
                {
                    tag = Real(0.0);
                    ++n_main;
                }
            }

            control_part_tag_[i] = tag;
        }

        if (print_summary)
        {
            std::cout << "[CHECK] tags: total=" << total
                      << ", inside=" << n_inside
                      << ", outside=" << n_outside
                      << ", main=" << n_main
                      << ", inlet_accel=" << n_inlet_outer
                      << ", inlet_storage=" << n_storage
                      << ", outlet_buffer=" << n_outlet_outer
                      << ", uncontrolled=" << n_external_uncontrolled
                      << std::endl;
        }
    }
};

//==============================================================================
// 入口质量流入控制层：只在入口外侧 inlet_outer_thickness_ 内平滑加速；
 // 更外侧 inlet_storage_thickness_ 仅作为出口回收粒子的临时存放层。
//==============================================================================
// 出口自由压力层：采样内侧压力，然后赋给外侧支撑层，近似 dp/dn = 0。
//==============================================================================
// 出口粒子回收：粒子越过出口压力 buffer 后，移动到入口最外侧 storage 区。
//==============================================================================
// STL 曲面入口：仅替换入口速度逻辑；外侧壁面、预填充圆柱、出口和回收均保持原版。
//==============================================================================
class STLSurfaceOuterAccelerationInletCondition
{
private:
    BaseParticles &particles_; Vecd *pos_; Vecd *vel_; Real *rho_; Real *p_;
    CurvedSurfaceFromSTL &inlet_;
    Real inlet_outer_thickness_, inlet_storage_thickness_, inlet_inner_thickness_;
    Real target_speed_, ramp_time_; Real *physical_time_; Real rho_ref_, c_ref_, p_ref_;
    bool use_outer_acceleration_profile_, use_inner_velocity_fix_;
    Real outer_min_speed_ratio_, wall_speed_ratio_, inner_speed_ratio_;
    Vecd query_box_min_, query_box_max_;
    const PrecomputedFluidSDF *fluid_sdf_;
    bool use_sdf_inlet_velocity_direction_;
    bool use_openmp_;
public:
    STLSurfaceOuterAccelerationInletCondition(FluidBody &fluid_body, CurvedSurfaceFromSTL &inlet_surface,
                                    Real inlet_outer_thickness, Real inlet_storage_thickness, Real inlet_inner_thickness,
                                    Real target_speed, Real ramp_time, Real rho_ref, Real c_ref, Real p_ref,
                                    bool use_outer_acceleration_profile, bool use_inner_velocity_fix,
                                    Real outer_min_speed_ratio, Real wall_speed_ratio, Real inner_speed_ratio,
                                    const PrecomputedFluidSDF *fluid_sdf,
                                    bool use_sdf_inlet_velocity_direction,
                                    bool use_openmp)
        : particles_(fluid_body.getBaseParticles()), pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")), rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")), inlet_(inlet_surface),
          inlet_outer_thickness_(inlet_outer_thickness), inlet_storage_thickness_(inlet_storage_thickness),
          inlet_inner_thickness_(inlet_inner_thickness), target_speed_(target_speed), ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_ref_(p_ref),
          use_outer_acceleration_profile_(use_outer_acceleration_profile), use_inner_velocity_fix_(use_inner_velocity_fix),
          outer_min_speed_ratio_(std::max(Real(0.0), std::min(Real(1.0), outer_min_speed_ratio))),
          wall_speed_ratio_(std::max(Real(0.0), wall_speed_ratio)), inner_speed_ratio_(std::max(Real(0.0), inner_speed_ratio)),
          query_box_min_(inlet_surface.bboxMin()), query_box_max_(inlet_surface.bboxMax()),
          fluid_sdf_(fluid_sdf),
          use_sdf_inlet_velocity_direction_(use_sdf_inlet_velocity_direction && fluid_sdf != nullptr),
          use_openmp_(use_openmp)
    {
        if (!CaseParam::concise_logging)
        {
            std::cout << "[STLInlet] STL surface inlet enabled: triangles=" << inlet_.triangleCount()
                      << ", area=" << inlet_.totalArea() << ", outer_accel=" << inlet_outer_thickness_
                      << ", storage=" << inlet_storage_thickness_ << ", inner=" << inlet_inner_thickness_
                      << ", inner_velocity_fix=" << (use_inner_velocity_fix_ ? "ON" : "OFF")
                      << ", acceleration_profile=" << (use_outer_acceleration_profile_ ? "ON" : "OFF")
                      << ", inlet_direction=" << (use_sdf_inlet_velocity_direction_ ? "fluid_sdf_gradient" : "inlet_stl_normal")
                      << ", openmp=" << (use_openmp_ ? "ON" : "OFF")
                      << ", fast_bbox_prefilter=ON" << std::endl;
        }
    }
    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_) ? Real(0.5) * target_speed_ * (Real(1.0) - std::cos(Pi * t / ramp_time_)) : target_speed_;
    }
    Real velocityRatioBySignedDistance(Real d) const
    {
        if (!use_outer_acceleration_profile_) return (d < Real(0.0)) ? wall_speed_ratio_ : inner_speed_ratio_;
        if (d >= Real(0.0)) return inner_speed_ratio_;
        const Real total_outer = std::max(inlet_outer_thickness_, TinyReal);
        Real xi = (d + total_outer) / total_outer;
        xi = std::max(Real(0.0), std::min(Real(1.0), xi));
        const Real smooth = Real(0.5) * (Real(1.0) - std::cos(Pi * xi));
        return outer_min_speed_ratio_ + (wall_speed_ratio_ - outer_min_speed_ratio_) * smooth;
    }
    bool needInnerAcousticUpdate() const
    {
        // 入口外侧 buffer 是真实参与 SPH 相互作用的粒子层。
        // 若只在对流步开始时赋速，随后多个声学子步中的压力松弛会再次改变其速度，
        // VTP 输出时可能看到远大于目标入口速度的非物理速度峰值。
        // 因此入口外侧加速层也需要在每个声学子步前后重新约束。
        return true;
    }
    Real signedDistanceToInletBySDF(const Vecd &x, const CurvedSurfaceFromSTL::Query &q) const
    {
        if (!use_sdf_inlet_velocity_direction_) return q.signed_inward_distance;
        // q.distance_to_surface 仍由 inlet.stl 给出，用于限定入口层厚度；
        // 其符号不再由 inlet.stl 法向决定，而由 fluid.stl SDF 的内外关系决定。
        const Real phi = fluid_sdf_->signedDistance(x);
        const bool inside_fluid = phi <= fluid_sdf_->insideTolerance();
        return inside_fluid ? q.distance_to_surface : -q.distance_to_surface;
    }

    Vecd inletInwardNormalBySDF(const Vecd &x, const CurvedSurfaceFromSTL::Query &q) const
    {
        if (!use_sdf_inlet_velocity_direction_) return q.inward_normal;
        return fluid_sdf_->inwardNormalByGradient(x, q.inward_normal);
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total = particles_.TotalRealParticles();
        const Real speed = currentSpeed();
        const Real rho_target = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);
        // 只在入口面外侧 inlet_outer_thickness_ 范围内强制加速；
        // 更外侧的 inlet_storage_thickness_ 仅作为出口回收后的临时存放区，不再被入口条件强制赋速。
        const Real total_outer = inlet_outer_thickness_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_openmp_)
#endif
        for (long long ii = 0; ii < static_cast<long long>(total); ++ii)
        {
            const size_t i = static_cast<size_t>(ii);
            const Vecd &x = pos_[i];
            if (!insideBox(x, query_box_min_, query_box_max_)) continue;
            auto q = inlet_.query(x);
            if (!q.inside_lateral_extent) continue;
            const Real d = signedDistanceToInletBySDF(x, q);
            const bool in_outer = (d < Real(0.0)) && (d >= -total_outer);
            const bool in_inner = use_inner_velocity_fix_ && (d >= Real(0.0)) && (d <= inlet_inner_thickness_);
            if (!in_outer && !in_inner) continue;
            const Vecd inward_normal = inletInwardNormalBySDF(x, q);
            vel_[i] = (speed * velocityRatioBySignedDistance(d)) * inward_normal;
            if (d < Real(0.0)) { p_[i] = p_ref_; rho_[i] = rho_target; }
        }
    }
};

//==============================================================================
// 快速解析入口：当前验证算例专用，x 轴圆柱侧壁入口。
// 目的：避免 inlet_condition 每次对所有粒子做 inlet.stl 最近三角片查询。
// 几何约定：
//   - 圆柱轴线沿 x；
//   - 侧壁入口，局部内法向为径向向内；
//   - signed_inward_distance = R - r，内部为正，外部为负。
//==============================================================================

class AxisXCylindricalSideInletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Vecd original_min_, original_max_;
    Real cy_, cz_, radius_;
    Real x_min_, x_max_;
    Real x_margin_;
    Real inlet_outer_thickness_;   // 入口外侧加速 buffer 厚度
    Real inlet_storage_thickness_; // 入口最外侧 recycle/storage 厚度
    Real inlet_inner_thickness_;   // 真实流体域内入口控制厚度
    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;
    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;
    bool use_outer_acceleration_profile_;
    bool use_inner_velocity_fix_;
    Real outer_min_speed_ratio_;
    Real wall_speed_ratio_;
    Real inner_speed_ratio_;

public:
    AxisXCylindricalSideInletCondition(FluidBody &fluid_body,
                                       const Vecd &original_min,
                                       const Vecd &original_max,
                                       Real particle_spacing,
                                       Real inlet_outer_thickness,
                                       Real inlet_storage_thickness,
                                       Real inlet_inner_thickness,
                                       Real target_speed,
                                       Real ramp_time,
                                       Real rho_ref, Real c_ref, Real p_ref,
                                       bool use_outer_acceleration_profile,
                                       bool use_inner_velocity_fix,
                                       Real outer_min_speed_ratio,
                                       Real wall_speed_ratio,
                                       Real inner_speed_ratio)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          original_min_(original_min), original_max_(original_max),
          inlet_outer_thickness_(inlet_outer_thickness),
          inlet_storage_thickness_(inlet_storage_thickness),
          inlet_inner_thickness_(inlet_inner_thickness),
          target_speed_(target_speed), ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_ref_(p_ref),
          use_outer_acceleration_profile_(use_outer_acceleration_profile),
          use_inner_velocity_fix_(use_inner_velocity_fix),
          outer_min_speed_ratio_(std::max(Real(0.0), std::min(Real(1.0), outer_min_speed_ratio))),
          wall_speed_ratio_(std::max(Real(0.0), wall_speed_ratio)),
          inner_speed_ratio_(std::max(Real(0.0), inner_speed_ratio))
    {
        cy_ = Real(0.5) * (original_min_[1] + original_max_[1]);
        cz_ = Real(0.5) * (original_min_[2] + original_max_[2]);
        Real ry = Real(0.5) * (original_max_[1] - original_min_[1]);
        Real rz = Real(0.5) * (original_max_[2] - original_min_[2]);
        radius_ = SMIN(ry, rz);
        x_min_ = original_min_[0];
        x_max_ = original_max_[0];
        x_margin_ = Real(0.50) * particle_spacing;

        if (!CaseParam::concise_logging)
        {
            std::cout << "[FastInlet] using analytic x-axis cylindrical side inlet: "
                  << "x_range=[" << x_min_ << ", " << x_max_ << "], "
                  << "center_yz=(" << cy_ << ", " << cz_ << "), radius=" << radius_
                  << ", outer_accel=" << inlet_outer_thickness_
                  << ", storage=" << inlet_storage_thickness_
                  << ", inner=" << inlet_inner_thickness_
                  << ", inner_velocity_fix=" << (use_inner_velocity_fix_ ? "ON" : "OFF")
                  << ", acceleration_profile=" << (use_outer_acceleration_profile_ ? "ON" : "OFF")
                  << ", outer_min_ratio=" << outer_min_speed_ratio_
                  << ", wall_ratio=" << wall_speed_ratio_
                  << ", inner_ratio=" << inner_speed_ratio_ << std::endl;
        }
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_) ? Real(0.5) * target_speed_ * (Real(1.0) - std::cos(Pi * t / ramp_time_)) : target_speed_;
    }

    Real velocityRatioBySignedDistance(Real signed_inward_distance) const
    {
        if (!use_outer_acceleration_profile_)
        {
            return (signed_inward_distance < Real(0.0)) ? wall_speed_ratio_ : inner_speed_ratio_;
        }

        if (signed_inward_distance >= Real(0.0))
        {
            // 只有显式打开 use_inlet_inner_velocity_fix 时，才在真实流体域内侧强制速度。
            // 默认关闭，避免 ParaView 中 FluidDomainTag=1 的表层出现固定速度环。
            return inner_speed_ratio_;
        }

        // 入口外侧：从 storage 最外侧到真实侧壁入口面做半余弦平滑加速。
        // signed_inward_distance = R - r: 外侧为负；最外侧约为 -(outer + storage)，入口面为 0。
        const Real total_outer_thickness = std::max(inlet_outer_thickness_ + inlet_storage_thickness_, TinyReal);
        Real xi = (signed_inward_distance + total_outer_thickness) / total_outer_thickness;
        xi = std::max(Real(0.0), std::min(Real(1.0), xi));
        const Real smooth = Real(0.5) * (Real(1.0) - std::cos(Pi * xi));
        return outer_min_speed_ratio_ + (wall_speed_ratio_ - outer_min_speed_ratio_) * smooth;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total = particles_.TotalRealParticles();
        const Real speed = currentSpeed();
        const Real rho_target = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);
        const Real total_outer_thickness = inlet_outer_thickness_ + inlet_storage_thickness_;

        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            if (x[0] < x_min_ - x_margin_ || x[0] > x_max_ + x_margin_) continue;

            Real dy = x[1] - cy_;
            Real dz = x[2] - cz_;
            Real r2 = dy * dy + dz * dz;
            if (r2 <= TinyReal) continue;
            Real r = std::sqrt(r2);
            Real signed_inward_distance = radius_ - r;

            const bool in_outer_acceleration_layer =
                (signed_inward_distance < Real(0.0)) &&
                (signed_inward_distance >= -total_outer_thickness);
            const bool in_inner_fixed_layer =
                use_inner_velocity_fix_ &&
                (signed_inward_distance >= Real(0.0)) &&
                (signed_inward_distance <= inlet_inner_thickness_);

            // 默认只控制原始流体域外侧的入口加速层；真实流体域内粒子不再被硬指定速度。
            if (!in_outer_acceleration_layer && !in_inner_fixed_layer) continue;

            Real ny = -dy / r;
            Real nz = -dz / r;
            Real n0 = Real(0.0), n1 = ny, n2 = nz;
            Vecd inward_normal(n0, n1, n2);

            const Real local_speed = speed * velocityRatioBySignedDistance(signed_inward_distance);
            vel_[i] = local_speed * inward_normal;

            if (signed_inward_distance < Real(0.0))
            {
                // 外侧加速层仍作为状态支撑层，避免进入真实流体域前密度/压力为空洞。
                p_[i] = p_ref_;
                rho_[i] = rho_target;
            }
        }
    }
};

//==============================================================================
// 快速解析出口：当前验证算例专用，x = x_max 的圆形平面出口。
// signed_inward_distance = x_max - x，内部为正，出口外侧为负。
//==============================================================================

class AxisXPlanarPressureOutletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real x_outlet_, cy_, cz_, radius_with_margin_;
    Real sample_inner_thickness_;
    Real support_outer_thickness_;
    Real backflow_damping_;
    Real fallback_pressure_;
    Real fallback_density_;
    Real sampled_pressure_;
    Real sampled_density_;
    size_t sample_count_;

public:
    AxisXPlanarPressureOutletCondition(FluidBody &fluid_body,
                                       const Vecd &original_min,
                                       const Vecd &original_max,
                                       Real particle_spacing,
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
          sample_inner_thickness_(sample_inner_thickness),
          support_outer_thickness_(support_outer_thickness),
          backflow_damping_(backflow_damping),
          fallback_pressure_(fallback_pressure),
          fallback_density_(fallback_density),
          sampled_pressure_(fallback_pressure),
          sampled_density_(fallback_density), sample_count_(0)
    {
        x_outlet_ = original_max[0];
        cy_ = Real(0.5) * (original_min[1] + original_max[1]);
        cz_ = Real(0.5) * (original_min[2] + original_max[2]);
        Real ry = Real(0.5) * (original_max[1] - original_min[1]);
        Real rz = Real(0.5) * (original_max[2] - original_min[2]);
        // 出口控制半径略放宽到约 4dp：
        // 旧版本只控制 R+1.25dp 内的粒子，而外侧圆柱约束壳允许到 R+约3.5dp，
        // 因此位于环形间隙内的出口粒子可能避开 pressure outlet 条件。
        radius_with_margin_ = SMIN(ry, rz) + Real(4.0) * particle_spacing;

        if (!CaseParam::concise_logging)
        {
            std::cout << "[FastOutlet] using analytic x-max planar circular outlet: "
                  << "x_outlet=" << x_outlet_
                  << ", center_yz=(" << cy_ << ", " << cz_ << ")"
                  << ", radius_with_margin=" << radius_with_margin_ << std::endl;
        }
    }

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
    bool insideOutletDisk(const Vecd &x) const
    {
        Real dy = x[1] - cy_;
        Real dz = x[2] - cz_;
        return dy * dy + dz * dz <= radius_with_margin_ * radius_with_margin_;
    }

    void sample()
    {
        const size_t total = particles_.TotalRealParticles();
        Real psum = Real(0.0), rsum = Real(0.0);
        size_t count = 0;
        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            if (!insideOutletDisk(x)) continue;
            Real signed_inward_distance = x_outlet_ - x[0];
            if (signed_inward_distance >= Real(0.0) && signed_inward_distance <= sample_inner_thickness_)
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
        Real o0 = Real(1.0), o1 = Real(0.0), o2 = Real(0.0);
        Vecd outward(o0, o1, o2);
        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            if (!insideOutletDisk(x)) continue;
            Real signed_inward_distance = x_outlet_ - x[0];
            if (signed_inward_distance < Real(0.0) && signed_inward_distance >= -support_outer_thickness_)
            {
                p_[i] = sampled_pressure_;
                rho_[i] = sampled_density_;

                Real u_out = vel_[i].dot(outward);
                if (u_out < Real(0.0)) vel_[i] -= backflow_damping_ * u_out * outward;
            }
        }
    }
};

//==============================================================================
// STL 曲面固定压力出口：
// 1) outlet.stl 只定义真实出口截面，不再用整个 fluid.stl 的 bbox 半径近似出口；
// 2) 出口外侧 buffer 直接赋固定表压和由 EOS 对应的固定密度；
// 3) 不再从出口内侧采样密度再复制到外侧，避免内侧核截断/稀疏导致的低密度被持续传播。
//==============================================================================
class STLSurfaceFixedPressureOutletCondition
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    CurvedSurfaceFromSTL &outlet_;
    Real support_outer_thickness_;
    Real inner_relax_thickness_;
    Real backflow_damping_;
    Real fixed_pressure_;
    Real fixed_density_;
    size_t controlled_count_;

public:
    STLSurfaceFixedPressureOutletCondition(FluidBody &fluid_body,
                                           CurvedSurfaceFromSTL &outlet_surface,
                                           Real support_outer_thickness,
                                           Real inner_relax_thickness,
                                           Real backflow_damping,
                                           Real fixed_pressure,
                                           Real rho_ref,
                                           Real c_ref)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          outlet_(outlet_surface),
          support_outer_thickness_(support_outer_thickness),
          inner_relax_thickness_(std::max(inner_relax_thickness, Real(0.0))),
          backflow_damping_(backflow_damping),
          fixed_pressure_(fixed_pressure),
          fixed_density_(rho_ref + fixed_pressure / (c_ref * c_ref)),
          controlled_count_(0)
    {
        if (!CaseParam::concise_logging)
        {
            std::cout << "[STLOutlet] fixed-pressure outlet enabled: triangles=" << outlet_.triangleCount()
                      << ", area=" << outlet_.totalArea()
                      << ", outer_thickness=" << support_outer_thickness_
                      << ", inner_relax_thickness=" << inner_relax_thickness_
                      << ", p_fixed=" << fixed_pressure_
                      << ", rho_fixed=" << fixed_density_ << std::endl;
        }
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        controlled_count_ = 0;
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            const Vecd &x = pos_[i];
            auto q = outlet_.query(x);
            if (!q.inside_lateral_extent) continue;

            const Real d = q.signed_inward_distance;
            const bool in_outer_pressure_buffer =
                (d < Real(0.0)) && (d >= -support_outer_thickness_);
            const bool in_optional_inner_relax =
                (inner_relax_thickness_ > TinyReal) &&
                (d >= Real(0.0)) && (d <= inner_relax_thickness_);
            if (!in_outer_pressure_buffer && !in_optional_inner_relax) continue;

            p_[i] = fixed_pressure_;
            rho_[i] = fixed_density_;

            // inward_normal 指向流体域内部；出口外法向为 -inward_normal。
            Vecd outward = -q.inward_normal;
            Real un = vel_[i].dot(outward);
            if (un < Real(0.0))
                vel_[i] -= backflow_damping_ * un * outward;

            ++controlled_count_;
        }
    }

    Real sampledPressure() const { return fixed_pressure_; }
    Real sampledDensity() const { return fixed_density_; }
    size_t sampleCount() const { return controlled_count_; }
};


//==============================================================================
// 快速解析出口回收：只用 x = x_max 平面判据判断是否越过出口，再回收到 inlet.stl 采样点。
// 采样入口仍复用 CurvedSurfaceFromSTL::samplePointByIndex，只有真正回收的粒子才调用，代价很小。
//==============================================================================

class AxisXOutletToInletParticleRecycler
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *recycle_tag_;
    CurvedSurfaceFromSTL &inlet_;
    Real x_outlet_, cy_, cz_, radius_core_, radius_with_margin_;
    Real particle_spacing_;
    Real outlet_recycle_distance_;
    Real inlet_storage_distance_;
    Real inlet_storage_band_;
    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;
    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;
    Real inlet_total_outer_thickness_;
    bool use_outer_acceleration_profile_;
    Real outer_min_speed_ratio_;
    Real wall_speed_ratio_;
    const PrecomputedFluidSDF *fluid_sdf_;
    bool use_sdf_inlet_velocity_direction_;
    size_t recycled_total_;
    size_t recycled_last_exec_;

public:
    AxisXOutletToInletParticleRecycler(FluidBody &fluid_body,
                                       CurvedSurfaceFromSTL &inlet,
                                       const Vecd &original_min,
                                       const Vecd &original_max,
                                       Real particle_spacing,
                                       Real outlet_recycle_distance,
                                       Real inlet_storage_distance,
                                       Real inlet_storage_band,
                                       Real target_speed,
                                       Real ramp_time,
                                       Real rho_ref, Real c_ref, Real p_ref,
                                       Real inlet_total_outer_thickness,
                                       bool use_outer_acceleration_profile,
                                       Real outer_min_speed_ratio,
                                       Real wall_speed_ratio,
                                       const PrecomputedFluidSDF *fluid_sdf = nullptr,
                                       bool use_sdf_inlet_velocity_direction = false)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          inlet_(inlet), particle_spacing_(particle_spacing),
          outlet_recycle_distance_(outlet_recycle_distance),
          inlet_storage_distance_(inlet_storage_distance), inlet_storage_band_(inlet_storage_band),
          target_speed_(target_speed), ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          rho_ref_(rho_ref), c_ref_(c_ref), p_ref_(p_ref),
          inlet_total_outer_thickness_(std::max(inlet_total_outer_thickness, TinyReal)),
          use_outer_acceleration_profile_(use_outer_acceleration_profile),
          outer_min_speed_ratio_(std::max(Real(0.0), std::min(Real(1.0), outer_min_speed_ratio))),
          wall_speed_ratio_(std::max(Real(0.0), wall_speed_ratio)),
          fluid_sdf_(fluid_sdf),
          use_sdf_inlet_velocity_direction_(use_sdf_inlet_velocity_direction && fluid_sdf != nullptr),
          recycled_total_(0), recycled_last_exec_(0)
    {
        x_outlet_ = original_max[0];
        cy_ = Real(0.5) * (original_min[1] + original_max[1]);
        cz_ = Real(0.5) * (original_min[2] + original_max[2]);
        Real ry = Real(0.5) * (original_max[1] - original_min[1]);
        Real rz = Real(0.5) * (original_max[2] - original_min[2]);
        radius_core_ = SMIN(ry, rz);
        // 与压力出口一致，回收判据覆盖出口外侧可能出现的环形间隙。
        radius_with_margin_ = radius_core_ + Real(4.0) * particle_spacing_;

        if (!CaseParam::concise_logging)
        {
            std::cout << "[FastRecycle] outlet recycle guard: x_outlet=" << x_outlet_
                  << ", recycle_distance=" << outlet_recycle_distance_
                  << ", radius_core=" << radius_core_
                  << ", radius_with_margin=" << radius_with_margin_
                  << ", inlet_total_outer_thickness=" << inlet_total_outer_thickness_
                  << ", recycled_initial_speed_ratio=" << velocityRatioByStorageOffset(inlet_storage_distance_)
                  << ", inlet_direction=" << (use_sdf_inlet_velocity_direction_ ? "fluid_sdf_gradient" : "inlet_stl_normal")
                  << std::endl;
        }

        particles_.registerStateVariable<Real>("RecycleTag");
        recycle_tag_ = particles_.getVariableDataByName<Real>("RecycleTag");
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i) recycle_tag_[i] = Real(0.0);
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_) ? Real(0.5) * target_speed_ * (Real(1.0) - std::cos(Pi * t / ramp_time_)) : target_speed_;
    }

    Real velocityRatioByStorageOffset(Real storage_offset) const
    {
        if (!use_outer_acceleration_profile_) return wall_speed_ratio_;
        // storage_offset 是从入口面沿外法向推出的距离；越靠外速度越小，越靠近入口面速度越接近目标值。
        Real xi = (inlet_total_outer_thickness_ - storage_offset) / inlet_total_outer_thickness_;
        xi = std::max(Real(0.0), std::min(Real(1.0), xi));
        const Real smooth = Real(0.5) * (Real(1.0) - std::cos(Pi * xi));
        return outer_min_speed_ratio_ + (wall_speed_ratio_ - outer_min_speed_ratio_) * smooth;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        recycled_last_exec_ = 0;
        const size_t total = particles_.TotalRealParticles();
        const Real speed = currentSpeed();
        const Real rho_target = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);

        for (size_t i = 0; i < total; ++i)
        {
            recycle_tag_[i] = Real(0.0);
            const Vecd &x = pos_[i];
            Real dy = x[1] - cy_;
            Real dz = x[2] - cz_;
            Real r2 = dy * dy + dz * dz;
            Real signed_inward_distance = x_outlet_ - x[0];

            // 关键修正：
            // 1) 只要粒子已经越过出口回收截面，就必须回收，不再要求它仍在出口圆盘半径内。
            //    旧逻辑先判断 r <= radius_with_margin_，少数粒子一旦在出口外侧产生径向漂移，
            //    就会避开回收条件并继续向计算域外飞散。
            // 2) 若粒子刚离开出口面但已经跑到出口控制半径外，也立即回收，
            //    防止其进入外侧圆柱约束壳与出口圆盘之间的环形间隙。
            const bool passed_recycle_plane = signed_inward_distance < -outlet_recycle_distance_;
            const bool escaped_lateral_after_outlet =
                signed_inward_distance < -Real(0.5) * particle_spacing_ &&
                r2 > radius_with_margin_ * radius_with_margin_;

            if (passed_recycle_plane || escaped_lateral_after_outlet)
            {
                auto sp = inlet_.samplePointByIndex(i, recycled_total_ + recycled_last_exec_);
                Real r = deterministicUnit(i, recycled_total_ + recycled_last_exec_);
                Real storage_offset = inlet_storage_distance_ + (r - Real(0.5)) * inlet_storage_band_;
                storage_offset = std::max(storage_offset, Real(0.25) * inlet_storage_distance_);

                const Vecd inward_normal = inletInwardNormalForRecycle(sp.point, sp.inward_normal);
                pos_[i] = sp.point - storage_offset * inward_normal;
                vel_[i] = (speed * velocityRatioByStorageOffset(storage_offset)) * inward_normal;
                p_[i] = p_ref_;
                rho_[i] = rho_target;
                recycle_tag_[i] = Real(1.0);
                ++recycled_last_exec_;
            }
        }
        recycled_total_ += recycled_last_exec_;
    }

    size_t recycledLastExec() const { return recycled_last_exec_; }
    size_t recycledTotal() const { return recycled_total_; }

private:
    Vecd inletInwardNormalForRecycle(const Vecd &surface_point, const Vecd &fallback) const
    {
        if (!use_sdf_inlet_velocity_direction_) return fallback;
        return fluid_sdf_->inwardNormalByGradient(surface_point, fallback);
    }

    static uint64_t splitmix64(uint64_t x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static Real deterministicUnit(size_t i, size_t j)
    {
        uint64_t x = static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
        x ^= static_cast<uint64_t>(j + 1) * 0xbf58476d1ce4e5b9ULL;
        uint64_t h = splitmix64(x);
        return Real((h >> 11) * (1.0 / 9007199254740992.0));
    }
};

//==============================================================================
// x 轴圆柱验证算例的解析位置保护器。
// 作用：作为 solid wall 的安全补充，防止少数粒子由于数值扰动穿过入口外侧约束壳。
// 注意：它只限制径向外扩和前端 x_min 外泄，不限制出口中心区域，避免破坏出口回收逻辑。
//==============================================================================

class AxisXCylindricalPositionLimiter
{
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *tag_;
    Real x_front_;
    Real x_back_for_radial_limit_;
    Real x_outlet_;
    Real cy_, cz_;
    Real r_limit_;
    Real outlet_r_limit_;
    Real eps_;
    size_t corrected_last_exec_;
    size_t corrected_total_;

public:
    AxisXCylindricalPositionLimiter(FluidBody &fluid_body,
                                    Real x_front,
                                    Real x_back_for_radial_limit,
                                    Real x_outlet,
                                    Real cy,
                                    Real cz,
                                    Real r_limit,
                                    Real outlet_r_limit,
                                    Real eps)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          x_front_(x_front), x_back_for_radial_limit_(x_back_for_radial_limit), x_outlet_(x_outlet),
          cy_(cy), cz_(cz), r_limit_(r_limit), outlet_r_limit_(outlet_r_limit), eps_(eps),
          corrected_last_exec_(0), corrected_total_(0)
    {
        particles_.registerStateVariable<Real>("ConfinementTag");
        tag_ = particles_.getVariableDataByName<Real>("ConfinementTag");
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i) tag_[i] = Real(0.0);

        if (!CaseParam::concise_logging)
        {
            std::cout << "[AxisLimiter] enabled: x_front=" << x_front_
                  << ", x_back_for_radial_limit=" << x_back_for_radial_limit_
                  << ", x_outlet=" << x_outlet_
                  << ", center_yz=(" << cy_ << ", " << cz_ << ")"
                  << ", r_limit=" << r_limit_
                  << ", outlet_r_limit=" << outlet_r_limit_
                  << ", eps=" << eps_ << std::endl;
        }
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        corrected_last_exec_ = 0;
        const size_t total = particles_.TotalRealParticles();
        const Real r_allowed = std::max(r_limit_ - eps_, Real(0.0));
        const Real x_allowed = x_front_ + eps_;

        for (size_t i = 0; i < total; ++i)
        {
            tag_[i] = Real(0.0);
            bool corrected = false;

            // 前端壁面保护：防止粒子穿过 x_min 前端。
            if (pos_[i][0] < x_allowed)
            {
                pos_[i][0] = x_allowed;
                if (vel_[i][0] < Real(0.0)) vel_[i][0] = Real(0.0);
                corrected = true;
            }

            // 径向保护：
            // - 管内/入口 storage 区仍使用较大的圆柱约束半径；
            // - 一旦进入出口外侧 buffer，改用接近真实出口半径的较小半径，
            //   避免粒子从出口盘边缘进入外侧约束壳的环形间隙后飞散。
            if (pos_[i][0] <= x_back_for_radial_limit_)
            {
                Real local_r_allowed = r_allowed;
                if (pos_[i][0] > x_outlet_)
                    local_r_allowed = std::max(outlet_r_limit_ - eps_, Real(0.0));

                Real dy = pos_[i][1] - cy_;
                Real dz = pos_[i][2] - cz_;
                Real r2 = dy * dy + dz * dz;
                if (r2 > local_r_allowed * local_r_allowed && r2 > TinyReal)
                {
                    Real r = std::sqrt(r2);
                    Real ey = dy / r;
                    Real ez = dz / r;
                    pos_[i][1] = cy_ + local_r_allowed * ey;
                    pos_[i][2] = cz_ + local_r_allowed * ez;

                    Real ur = vel_[i][1] * ey + vel_[i][2] * ez;
                    if (ur > Real(0.0))
                    {
                        vel_[i][1] -= ur * ey;
                        vel_[i][2] -= ur * ez;
                    }
                    corrected = true;
                }
            }

            if (corrected)
            {
                tag_[i] = Real(1.0);
                ++corrected_last_exec_;
            }
        }
        corrected_total_ += corrected_last_exec_;
    }

    size_t correctedLastExec() const { return corrected_last_exec_; }
    size_t correctedTotal() const { return corrected_total_; }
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
    Real inlet_storage_thickness = CaseParam::inlet_storage_layers * global_resolution;
    Real inlet_inner_thickness = CaseParam::inlet_inner_control_layers * global_resolution;
    Real inlet_lateral_margin = CaseParam::inlet_lateral_margin_layers * global_resolution;
    Real outlet_outer_thickness = CaseParam::outlet_support_layers * global_resolution;
    Real outlet_inner_thickness = CaseParam::outlet_inner_sample_layers * global_resolution;
    Real outlet_recycle_extra_thickness = CaseParam::outlet_recycle_extra_layers * global_resolution;
    Real outlet_lateral_margin = CaseParam::outlet_lateral_margin_layers * global_resolution;
    Real general_margin = std::max(margin_param, CaseParam::general_box_margin_layers * global_resolution);
    Real wall_thickness = CaseParam::wall_thickness_layers * global_resolution;

    Real inlet_query_radius = inlet_outer_thickness + inlet_storage_thickness + inlet_inner_thickness + inlet_lateral_margin;
    Real outlet_query_radius = outlet_outer_thickness + outlet_inner_thickness + outlet_recycle_extra_thickness + outlet_lateral_margin;

    Vecd bulk_reference = 0.5 * (original_min + original_max);
    CurvedSurfaceFromSTL inlet_surface(inlet_surface_stl, length_scale, bulk_reference, inlet_query_radius);
    CurvedSurfaceFromSTL outlet_surface(outlet_surface_stl, length_scale, bulk_reference, outlet_query_radius);

    // 根据原始流体域、入口曲面、出口曲面及其外侧 buffer 自动扩展计算 box。
    // 关键修改：当前圆柱验证算例不再把 inlet/outlet 的外扩距离无差别加到 x/y/z 三个方向，
    // 以免生成过长、过宽的长方体流体池。侧壁入口主要扩展 y/z，出口只扩展 +x，前端只留壁面薄层。
    Real inlet_total_extension = inlet_outer_thickness + inlet_storage_thickness + inlet_lateral_margin;
    Real outlet_total_extension = outlet_outer_thickness + outlet_recycle_extra_thickness + outlet_lateral_margin;

    Vecd box_min, box_max;
    if (CaseParam::use_axis_x_cylinder_support_box)
    {
        box_min = original_min;
        box_max = original_max;
        box_min[0] = original_min[0] - Real(0.5) * wall_thickness - general_margin;
        box_max[0] = original_max[0] + outlet_total_extension + general_margin;
        box_min[1] = original_min[1] - inlet_total_extension - general_margin;
        box_max[1] = original_max[1] + inlet_total_extension + general_margin;
        box_min[2] = original_min[2] - inlet_total_extension - general_margin;
        box_max[2] = original_max[2] + inlet_total_extension + general_margin;
    }
    else
    {
        box_min = componentMin(componentMin(fluid_bbox.first, inlet_bbox.first), outlet_bbox.first);
        box_max = componentMax(componentMax(fluid_bbox.second, inlet_bbox.second), outlet_bbox.second);
        box_min = componentMin(box_min, inlet_bbox.first - inlet_total_extension * Vecd::Ones());
        box_max = componentMax(box_max, inlet_bbox.second + inlet_total_extension * Vecd::Ones());
        box_min = componentMin(box_min, outlet_bbox.first - outlet_total_extension * Vecd::Ones());
        box_max = componentMax(box_max, outlet_bbox.second + outlet_total_extension * Vecd::Ones());
        box_min -= general_margin * Vecd::Ones();
        box_max += general_margin * Vecd::Ones();
    }

    // 当前验证工况的真实前端壁面取原始流体域 x_min，而不是扩展 box 的 x_min。
    const Real front_wall_x = original_min[0];

    // 自动约束壁面参数：圆柱外壳只比原始流体域略大，用于防止粒子径向扩散。
    // 之前版本把 inlet_outer_thickness + inlet_storage_thickness 设得过大，导致白色壁面远大于红色流体域。
    // 当前版本已经把入口外侧/存储层改薄，生成的是紧凑外壳。
    const Real chamber_cy = Real(0.5) * (original_min[1] + original_max[1]);
    const Real chamber_cz = Real(0.5) * (original_min[2] + original_max[2]);
    const Real chamber_ry = Real(0.5) * (original_max[1] - original_min[1]);
    const Real chamber_rz = Real(0.5) * (original_max[2] - original_min[2]);
    const Real chamber_radius = SMIN(chamber_ry, chamber_rz);
    // 出口压力层和出口 buffer 使用 outlet.stl 的局部半径，而不是 fluid.stl 的整体 bbox 半径。
    // 对带扩张段/收缩段的燃烧室，整体 bbox 半径会把非出口区域误纳入出口压力控制区。
    const Real outlet_patch_cy = Real(0.5) * (outlet_bbox.first[1] + outlet_bbox.second[1]);
    const Real outlet_patch_cz = Real(0.5) * (outlet_bbox.first[2] + outlet_bbox.second[2]);
    (void)outlet_patch_cy;
    (void)outlet_patch_cz;
    const Real outlet_patch_ry = Real(0.5) * (outlet_bbox.second[1] - outlet_bbox.first[1]);
    const Real outlet_patch_rz = Real(0.5) * (outlet_bbox.second[2] - outlet_bbox.first[2]);
    const Real outlet_patch_radius = std::max(SMIN(outlet_patch_ry, outlet_patch_rz), Real(0.5) * global_resolution);
    const Real confinement_wall_radius =
        chamber_radius + inlet_outer_thickness + inlet_storage_thickness
        + CaseParam::confinement_wall_clearance_layers * global_resolution;
    // 回收截面放在出口压力 buffer 末端附近，而不是再向外拖很长一段。
    // 该值也用于决定出口 buffer 预填充区域的下游端位置，避免初始化时出现空腔。
    Real outlet_recycle_distance =
        std::max(Real(2.0) * global_resolution,
                 outlet_outer_thickness - CaseParam::outlet_recycle_trigger_margin_layers * global_resolution
                 + outlet_recycle_extra_thickness);

    const Real confinement_wall_back_x = original_max[0] + outlet_total_extension;

    const std::string generated_wall_stl = "./generated_auto_confinement_wall.stl";
    if (CaseParam::use_auto_cylindrical_confinement_wall)
    {
        writeAxisXCylindricalConfinementWallSTL(generated_wall_stl,
                                                front_wall_x,
                                                confinement_wall_back_x,
                                                chamber_cy, chamber_cz,
                                                chamber_radius,
                                                confinement_wall_radius,
                                                wall_thickness,
                                                CaseParam::confinement_wall_segments);
    }
    else
    {
        writeFrontWallDiskSTL(generated_wall_stl, front_wall_x,
                              original_min, original_max,
                              wall_thickness,
                              Real(1.5) * global_resolution,
                              96);
    }

    const std::string generated_fluid_stl = "./generated_pre_filled_reachable_fluid.stl";
    const Real prefill_side_radius = chamber_radius + inlet_outer_thickness + inlet_storage_thickness;
    const Real prefill_outlet_radius = outlet_patch_radius + CaseParam::outlet_radial_guard_layers * global_resolution;
    const Real prefill_outlet_back_x = original_max[0] + std::max(Real(1.0) * global_resolution,
                                                                  outlet_recycle_distance - Real(0.25) * global_resolution);
    if (CaseParam::use_pre_filled_reachable_fluid_region)
    {
        writeAxisXReachableFluidRegionSTL(generated_fluid_stl,
                                          front_wall_x,
                                          original_max[0],
                                          prefill_outlet_back_x,
                                          chamber_cy, chamber_cz,
                                          prefill_side_radius,
                                          prefill_outlet_radius,
                                          CaseParam::confinement_wall_segments);
    }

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
    Real physical_c_f = CaseParam::physicalSoundSpeed();
    Real c_f = CaseParam::use_physical_sound_speed
                   ? physical_c_f
                   : std::max(CaseParam::sound_speed_ratio * inlet_mean_normal_speed,
                              CaseParam::minimum_sound_speed);
    Real rho_initial = CaseParam::rho_f + CaseParam::initial_pressure / (c_f * c_f);
    Real advection_reference_velocity = std::max(inlet_mean_normal_speed,
                                                 CaseParam::reference_velocity_for_dt);

    Vecd system_min = box_min - (wall_thickness + general_margin) * Vecd::Ones();
    Vecd system_max = box_max + (wall_thickness + general_margin) * Vecd::Ones();

    if (CaseParam::concise_logging)
    {
        std::cout << std::fixed << std::setprecision(9)
                  << "[CHECK] dp=" << global_resolution
                  << ", generator="
                  << (CaseParam::use_pre_filled_reachable_fluid_region ? generated_fluid_stl : fluid_stl) << "\n"
                  << "[CHECK] inlet: area=" << inlet_area
                  << ", speed=" << inlet_mean_normal_speed
                  << ", accel_thickness=" << inlet_outer_thickness
                  << ", storage_thickness=" << inlet_storage_thickness
                  << ", direction=" << (CaseParam::use_sdf_inlet_velocity_direction ? "fluid_sdf_gradient" : "inlet_stl_normal") << "\n"
                  << "[CHECK] outlet: buffer=" << outlet_outer_thickness
                  << ", sample=" << outlet_inner_thickness
                  << ", recycle_distance=" << outlet_recycle_distance << "\n"
                  << "[CHECK] fluid: rho0=" << CaseParam::rho_f
                  << ", mu=" << CaseParam::mu_f
                  << ", c=" << c_f
                  << ", end_time=" << CaseParam::end_time << std::endl;
    }
    else
    {
        std::cout << std::fixed << std::setprecision(9)
              << "[Geometry] original fluid bbox min=(" << original_min[0] << ", " << original_min[1] << ", " << original_min[2] << ")\n"
              << "[Geometry] original fluid bbox max=(" << original_max[0] << ", " << original_max[1] << ", " << original_max[2] << ")\n"
              << "[Geometry] support/search box min=(" << box_min[0] << ", " << box_min[1] << ", " << box_min[2] << ")\n"
              << "[Geometry] support/search box max=(" << box_max[0] << ", " << box_max[1] << ", " << box_max[2] << ")\n"
              << "[Geometry] fluid particle generator = "
              << (CaseParam::use_pre_filled_reachable_fluid_region ? generated_fluid_stl : fluid_stl) << "\n"
              << "[Geometry] pre-filled reachable fluid region = "
              << (CaseParam::use_pre_filled_reachable_fluid_region ? "ON" : "OFF")
              << ", side_radius=" << prefill_side_radius
              << ", outlet_radius=" << prefill_outlet_radius
              << ", outlet_back_x=" << prefill_outlet_back_x << "\n"
              << "[Geometry] front wall x = " << front_wall_x << "\n"
              << "[Geometry] auto confinement wall = " << (CaseParam::use_auto_cylindrical_confinement_wall ? "ON" : "OFF")
              << ", chamber_radius=" << chamber_radius
              << ", wall_inner_radius=" << confinement_wall_radius
              << ", wall_outer_radius=" << confinement_wall_radius + wall_thickness
              << ", radial_gap=" << confinement_wall_radius - chamber_radius
              << ", x_back=" << confinement_wall_back_x << "\n"
              << "[Geometry] dp = " << global_resolution << "\n"
              << "[InletSurface] triangles=" << inlet_surface.triangleCount()
              << ", area=" << inlet_area
              << ", mean_inward_normal=(" << inlet_surface.inwardNormal()[0] << ", " << inlet_surface.inwardNormal()[1] << ", " << inlet_surface.inwardNormal()[2] << ")\n"
              << "[OutletSurface] triangles=" << outlet_surface.triangleCount()
              << ", area=" << outlet_surface.totalArea()
              << ", mean_inward_normal=(" << outlet_surface.inwardNormal()[0] << ", " << outlet_surface.inwardNormal()[1] << ", " << outlet_surface.inwardNormal()[2] << ")\n"
              << "[GeometryMode] inlet_condition=STL_SURFACE_ONLY, confinement_wall=ORIGINAL_AXIS_X_CYLINDER, prefill_region=ORIGINAL_AXIS_X_CYLINDER\n"
              << "[OutputTag] FluidDomainTag will be classified by precomputed fluid.stl SDF; ControlPartTag remains legacy cylinder-based for inlet/outlet control visualization\n"
              << "[InletDirection] inlet.stl only defines the inlet patch and distance; velocity direction/sign use fluid.stl SDF when enabled = "
              << (CaseParam::use_sdf_inlet_velocity_direction ? "ON" : "OFF") << "\n"
              << "[InletPerf] inlet.stl condition is applied in the outer/advection step; acoustic-substep inlet updates are "
              << (CaseParam::use_inlet_inner_velocity_fix ? "ON because inner_velocity_fix=ON" : "OFF because inner_velocity_fix=OFF") << "\n"
              << "[Inlet] target_mass_flow_rate=" << target_mass_flow_rate
              << ", mean_normal_speed=" << inlet_mean_normal_speed
              << ", outer_thickness=" << inlet_outer_thickness
              << ", storage_thickness=" << inlet_storage_thickness
              << ", inner_thickness=" << inlet_inner_thickness
              << ", inner_velocity_fix=" << (CaseParam::use_inlet_inner_velocity_fix ? "ON" : "OFF")
              << ", outer_acceleration_profile=" << (CaseParam::use_inlet_outer_acceleration_profile ? "ON" : "OFF")
              << ", outer_min_speed_ratio=" << CaseParam::inlet_outer_min_speed_ratio
              << ", wall_speed_ratio=" << CaseParam::inlet_wall_speed_ratio
              << ", inner_speed_ratio=" << CaseParam::inlet_inner_speed_ratio << "\n"
              << "[Outlet] support_outer_thickness=" << outlet_outer_thickness
              << ", sample_inner_thickness=" << outlet_inner_thickness
              << ", recycle_extra_thickness=" << outlet_recycle_extra_thickness << "\n"
              << "[SolidRocketAutoParam] Pc_abs=" << CaseParam::chamber_pressure_abs
              << ", T_c=" << CaseParam::chamber_temperature
              << ", R_gas=" << CaseParam::gas_constant
              << ", gamma=" << CaseParam::heat_capacity_ratio
              << ", physical_sound_speed=" << physical_c_f << "\n"
              << "[Fluid] rho0=" << CaseParam::rho_f
              << ", mu=" << CaseParam::mu_f
              << ", p0_gauge=" << CaseParam::initial_pressure
              << ", p_abs_offset=" << CaseParam::chamber_absolute_pressure_offset
              << ", numerical_c_f=" << c_f
              << ", rho_initial=" << rho_initial
              << ", advection_U_ref=" << advection_reference_velocity << std::endl;
    }

    SPHSystem system(BoundingBoxd(system_min, system_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    std::unique_ptr<PrecomputedFluidSDF> original_fluid_sdf;
    const PrecomputedFluidSDF *original_fluid_sdf_ptr = nullptr;
    if ((CaseParam::use_input_fluid_stl_for_output_domain_tag && CaseParam::use_sdf_fluid_domain_tag) ||
        CaseParam::use_sdf_inlet_velocity_direction)
    {
        const Real sdf_spacing = std::max(CaseParam::sdf_spacing_ratio * global_resolution, TinyReal);
        const Real sdf_margin = CaseParam::sdf_margin_layers * global_resolution;
        const Real sdf_inside_tol = CaseParam::sdf_inside_tolerance_layers * sdf_spacing;
        PROFILE_SCOPE("init: build_fluid_sdf");
        original_fluid_sdf = std::make_unique<PrecomputedFluidSDF>(
            fluid_stl, length_scale,
            box_min, box_max,
            sdf_spacing, sdf_margin,
            CaseParam::sdf_spatial_bin_spacing_ratio,
            CaseParam::sdf_distance_search_layers,
            sdf_inside_tol,
            CaseParam::sdf_max_grid_nodes);
        original_fluid_sdf_ptr = original_fluid_sdf.get();
    }
    if (!CaseParam::concise_logging)
    {
        std::cout << "[OutputTag] FluidDomainTag=1 uses "
                  << (original_fluid_sdf_ptr ? "precomputed fluid.stl SDF" : "legacy axis-x cylinder")
                  << "; field averages are " << (CaseParam::write_field_averages ? "ON" : "OFF")
                  << "; boundary conditions and auto wall remain unchanged." << std::endl;
    }

    auto fluid_shape = CaseParam::use_pre_filled_reachable_fluid_region
                           ? makeShared<StlClosedVolumeShape>("PreFilledReachableFluidShape", generated_fluid_stl, 1.0)
                           : makeShared<StlClosedVolumeShape>("RealFluidDomainShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("AutoConfinementWallShape", generated_wall_stl, 1.0);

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
    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);

    UniformInitialPressureField initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    // 入口改为基于 inlet.stl 的复杂曲面入口；
    // 外侧壁面仍使用原版生成的 x 轴圆柱 AutoConfinementWallShape。
    // 出口压力条件、出口回收、位置限制器也保持 sph_test_outer_accel_only_v2.cpp 原逻辑。
    STLSurfaceOuterAccelerationInletCondition inlet_condition(fluid_body, inlet_surface,
                                                              inlet_outer_thickness, inlet_storage_thickness, inlet_inner_thickness,
                                                              inlet_mean_normal_speed, CaseParam::inlet_ramp_time,
                                                              CaseParam::rho_f, c_f, CaseParam::initial_pressure,
                                                              CaseParam::use_inlet_outer_acceleration_profile,
                                                              CaseParam::use_inlet_inner_velocity_fix,
                                                              CaseParam::inlet_outer_min_speed_ratio,
                                                              CaseParam::inlet_wall_speed_ratio,
                                                              CaseParam::inlet_inner_speed_ratio,
                                                              original_fluid_sdf_ptr,
                                                              CaseParam::use_sdf_inlet_velocity_direction,
                                                              CaseParam::use_openmp_for_inlet_condition);

    STLSurfaceFixedPressureOutletCondition outlet_condition(fluid_body,
                                                            outlet_surface,
                                                            outlet_outer_thickness,
                                                            outlet_inner_thickness,
                                                            0.25,
                                                            CaseParam::outlet_pressure,
                                                            CaseParam::rho_f, c_f);

    // 这样既保留足够的压力支撑层，又不会在出口外形成长距离散点云。
    Real inlet_storage_distance = inlet_outer_thickness + Real(0.5) * inlet_storage_thickness;
    Real inlet_storage_band = inlet_storage_thickness;
    AxisXOutletToInletParticleRecycler particle_recycler(fluid_body, inlet_surface,
                                                         original_min, original_max,
                                                         global_resolution,
                                                         outlet_recycle_distance,
                                                         inlet_storage_distance,
                                                         inlet_storage_band,
                                                         inlet_mean_normal_speed,
                                                         CaseParam::inlet_ramp_time,
                                                         CaseParam::rho_f, c_f, CaseParam::initial_pressure,
                                                         inlet_outer_thickness + inlet_storage_thickness,
                                                         CaseParam::use_inlet_outer_acceleration_profile,
                                                         CaseParam::inlet_outer_min_speed_ratio,
                                                         CaseParam::inlet_wall_speed_ratio,
                                                         original_fluid_sdf_ptr,
                                                         CaseParam::use_sdf_inlet_velocity_direction);

    const Real outlet_guard_radius = outlet_patch_radius + CaseParam::outlet_radial_guard_layers * global_resolution;
    AxisXCylindricalPositionLimiter position_limiter(fluid_body,
                                                     front_wall_x,
                                                     confinement_wall_back_x,
                                                     original_max[0],
                                                     chamber_cy, chamber_cz,
                                                     confinement_wall_radius,
                                                     outlet_guard_radius,
                                                     CaseParam::confinement_limiter_epsilon_layers * global_resolution);

    MinimalTwoFieldTagging minimal_tagger(fluid_body,
                                          original_min, original_max,
                                          global_resolution,
                                          inlet_outer_thickness, inlet_storage_thickness, inlet_inner_thickness,
                                          outlet_outer_thickness, outlet_inner_thickness,
                                          2.0 * global_resolution,
                                          original_fluid_sdf_ptr,
                                          &inlet_surface, &outlet_surface);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    // 只输出两个自定义分类字段，避免 ParaView 中字段过多。
    write_result.addToWrite<Real>(fluid_body, "FluidDomainTag");
    write_result.addToWrite<Real>(fluid_body, "ControlPartTag");

    { PROFILE_SCOPE("init: initializeSystemCellLinkedLists"); system.initializeSystemCellLinkedLists(); }
    { PROFILE_SCOPE("init: initializeSystemConfigurations"); system.initializeSystemConfigurations(); }
    { PROFILE_SCOPE("init: wall_normal_direction"); wall_normal_direction.exec(); }

    { PROFILE_SCOPE("init: initialize_pressure"); initialize_pressure.exec(); }
    { PROFILE_SCOPE("init: inlet_condition"); inlet_condition.exec(0.0); }
    { PROFILE_SCOPE("init: outlet_condition"); outlet_condition.exec(0.0); }
    { PROFILE_SCOPE("init: particle_recycler"); particle_recycler.exec(0.0); }
    if (CaseParam::use_axis_x_position_limiter)
    {
        PROFILE_SCOPE("init: position_limiter");
        position_limiter.exec(0.0);
    }
    { PROFILE_SCOPE("init/output: minimal_tagger"); minimal_tagger.exec(true); }

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    size_t output_index = 0;
    { PROFILE_SCOPE("output: write_result"); write_result.writeToFile(output_index); }

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = std::min(dt_to_output, dt_to_end);
            Real Dt;
            { PROFILE_SCOPE("step: get_advection_time_step"); Dt = std::min(get_fluid_advection_time_step_size.exec(), Dt_limit); }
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

            { PROFILE_SCOPE("step: update_density_by_summation"); update_density_by_summation.exec(); }
            { PROFILE_SCOPE("boundary: inlet_condition_outer"); inlet_condition.exec(0.0); }
            { PROFILE_SCOPE("boundary: outlet_condition_outer"); outlet_condition.exec(0.0); }
            { PROFILE_SCOPE("step: viscous_force"); viscous_force.exec(); }
            { PROFILE_SCOPE("step: transport_velocity_correction"); transport_velocity_correction.exec(); }

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt;
                { PROFILE_SCOPE("inner: get_acoustic_time_step"); dt = std::min(get_fluid_time_step_size.exec(), Dt - relaxation_time); }
                if (!std::isfinite(dt) || dt <= TinyReal)
                {
                    std::cerr << "[Error] Invalid acoustic dt = " << dt
                              << ", physical_time = " << physical_time
                              << ", Dt = " << Dt
                              << ", relaxation_time = " << relaxation_time << std::endl;
                    return 3;
                }

                if (inlet_condition.needInnerAcousticUpdate())
                {
                    PROFILE_SCOPE("boundary: inlet_condition_inner_pre");
                    inlet_condition.exec(dt);
                }
                { PROFILE_SCOPE("boundary: outlet_condition_inner_pre"); outlet_condition.exec(dt); }

                { PROFILE_SCOPE("inner: pressure_relaxation"); pressure_relaxation.exec(dt); }
                { PROFILE_SCOPE("inner: density_relaxation"); density_relaxation.exec(dt); }

                if (inlet_condition.needInnerAcousticUpdate())
                {
                    PROFILE_SCOPE("boundary: inlet_condition_inner_post");
                    inlet_condition.exec(dt);
                }
                { PROFILE_SCOPE("boundary: outlet_condition_inner_post"); outlet_condition.exec(dt); }
                { PROFILE_SCOPE("boundary: particle_recycler_inner"); particle_recycler.exec(dt); }
                if (CaseParam::use_axis_x_position_limiter)
                {
                    PROFILE_SCOPE("boundary: position_limiter_inner");
                    position_limiter.exec(dt);
                }

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            { PROFILE_SCOPE("boundary: particle_recycler_outer"); particle_recycler.exec(Dt); }
            if (CaseParam::use_axis_x_position_limiter)
            {
                PROFILE_SCOPE("boundary: position_limiter_outer");
                position_limiter.exec(Dt);
            }

            { PROFILE_SCOPE("config: fluid_updateCellLinkedList"); fluid_body.updateCellLinkedList(); }
            { PROFILE_SCOPE("config: wall_updateCellLinkedList"); wall_body.updateCellLinkedList(); }
            { PROFILE_SCOPE("config: fluid_complex_updateConfiguration"); fluid_complex.updateConfiguration(); }

            if (number_of_iterations % CaseParam::sorting_interval == 0 && number_of_iterations != 0)
            {
                { PROFILE_SCOPE("config: particle_sorting"); particle_sorting.exec(); }
            }

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "[RUN] N=" << number_of_iterations
                          << ", t=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner=" << inner_ite_dt
                          << ", particles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << ", recycle=" << particle_recycler.recycledLastExec() << "/" << particle_recycler.recycledTotal()
                          << ", outlet_fixed=" << outlet_condition.sampleCount()
                          << ", limiter=" << position_limiter.correctedLastExec() << "/" << position_limiter.correctedTotal()
                          << std::endl;
                if (CaseParam::print_profile_during_run)
                {
                    g_profiler.printTop(12);
                }
            }

            number_of_iterations++;
        }

        { PROFILE_SCOPE("output: compute_vorticity"); compute_vorticity.exec(); }
        { PROFILE_SCOPE("output: minimal_tagger"); minimal_tagger.exec(false); }
        ++output_index;
        { PROFILE_SCOPE("output: write_result"); write_result.writeToFile(output_index); }
    }

    std::cout << "\n[PROFILE] final summary" << std::endl;
    g_profiler.printTop(CaseParam::final_profile_top_n);

    return 0;
}
