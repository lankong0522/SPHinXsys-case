//现在的结果为26-04-06 中15的代码，后面验证其后面的结果
#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <algorithm>

using namespace SPH;

namespace CaseParam {
    // 固体火箭发动机燃烧室热燃气量级参数。
    // 注意：这里的 rho_f 是流体物理密度，不是粒子数量密度。为了“算得动”，本代码通过初始流体粒子稀疏化减少流体粒子数量。
    Real rho_f = 5.5;                         // kg/m^3，高温燃气量级
    Real fallback_mean_normal_speed = 100.0;  // m/s，入口面局部法向平均速度
    Real inlet_mass_flow_rate = 0.0;          // kg/s；置 0 时由 rho*U*A 自动换算

    // 当前程序采用绝对压力型初始化：rho = rho0 + p/c^2。
    // 因此 outlet_pressure 建议与 initial_pressure 同量级，不建议一个为 5MPa、另一个为 0。
    Real initial_pressure = 5.0e6;            // Pa
    Real outlet_pressure  = 5.0e6;            // Pa

    // 为提高效率，先用较低人工声速比。若压力波动过大，再升到 12~15。
    Real sound_speed_ratio = 10.0;            // c = 10U，计算速度明显快于 15~20U
    Real mu_f = 1.2e-4;                       // Pa*s，高温燃气动力黏度量级
    Real inlet_ramp_time = 1.0e-3;            // s，入口在 1 ms 内达到设定速度

    // 2 m 量级燃烧室、100 m/s 主流，流经时间约 0.02 s。先算短时验证，稳定后再加长。
    Real end_time = 2.0e-2;                   // s
    Real output_interval = 2.0e-3;            // s，减少 VTP I/O
    Real reference_resolution_divisor = 120.0;// 保持壁面粒子密度不变：仍按全局分辨率生成壁面

    // 流体粒子稀疏化：保持壁面粒子数量密度不变，仅把初始流体粒子按棋盘模式减少。
    // thinning_stride=1 表示关闭；=2 大约保留一半流体粒子；=3 大约保留三分之一。
    bool enable_initial_fluid_thinning = true;
    int fluid_thinning_stride = 2;
    Real thinning_preserve_open_boundary_layers = 8.0; // 保留入口/出口附近若干 dp，避免开边界失效

    // 入口/出口缓冲层。缓冲层略减薄，降低每步需要检查的粒子数量。
    Real inlet_buffer_thickness_ratio = 3.0;
    Real outlet_pressure_buffer_thickness_ratio = 4.0;
    Real outlet_min_density_ratio = 0.20;
    bool outlet_suppress_backflow = true;

    // 出口删除：粒子越过 outlet.stl 外侧 delete_offset 后删除。
    Real outlet_delete_offset_ratio = 3.0;

    // 为了速度，默认关闭入口补粒子。若需要严格质量流量守恒，将 enable_inlet_injection 改为 true。
    // 打开后建议 injector_exec_interval >= 5，避免每个大步都做 O(N^2) 占用检查。
    bool enable_inlet_injection = false;
    int injector_exec_interval = 10;
    Real injector_back_shift_factor = 1.0;
    Real injector_occupancy_factor = 0.45;
    Real injector_min_speed_ratio = 0.02;
    int injector_max_passes = 1;

    // 边界条件施加与输出诊断。降低频率可以显著减少 STL 查询和 I/O。
    int boundary_condition_substep_interval = 2; // 每隔几个声学子步施加一次自定义入口/出口条件；若不稳改为 1
    int sorting_interval = 200;
    int screen_output_interval = 100;
    bool output_vorticity = false;             // 当前并未写出 vorticity，默认不计算
}
class StlClosedVolumeShape : public ComplexShape {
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

namespace stl_surface {
struct Triangle {
    Vecd a, b, c;
    Vecd normal;
};

inline Vecd safeNormalize(const Vecd &v, const Vecd &fallback = Vecd(1.0, 0.0, 0.0))
{
    Real n = v.norm();
    return (n > TinyReal) ? v / n : fallback;
}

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
    return a + ab * v + ac * w;
}

class SurfaceFieldFromSTL {
public:
    struct Query {
        size_t tri_id;
        Vecd closest_point;
        Vecd inward_normal;
        Real squared_distance;
        Real signed_inward_distance; // >0: 在曲面内侧；<0: 在曲面外侧
    };

private:
    StdVec<Triangle> triangles_;
    Vecd reference_point_;
    Real scale_;
    Vecd bbox_lower_;
    Vecd bbox_upper_;

public:
    SurfaceFieldFromSTL(const std::string &filename, Real scale, const Vecd &reference_point)
        : reference_point_(reference_point), scale_(scale)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok)
            ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
        {
            throw std::runtime_error("Failed to load STL surface from: " + filename);
        }
        updateBoundingBox();
    }

    Query query(const Vecd &position) const
    {
        size_t best_id = 0;
        Vecd best_point = Vecd::Zero();
        Real best_d2 = std::numeric_limits<Real>::max();

        for (size_t i = 0; i < triangles_.size(); ++i)
        {
            Vecd cp = closestPointOnTriangle(position, triangles_[i]);
            Real d2 = (cp - position).squaredNorm();
            if (d2 < best_d2)
            {
                best_d2 = d2;
                best_id = i;
                best_point = cp;
            }
        }

        Vecd n = triangles_[best_id].normal;
        // 自动统一法线朝向流体主体。
        if (n.dot(reference_point_ - best_point) < 0.0)
            n = -n;
        n = safeNormalize(n);

        Query q;
        q.tri_id = best_id;
        q.closest_point = best_point;
        q.inward_normal = n;
        q.squared_distance = best_d2;
        q.signed_inward_distance = n.dot(position - best_point);
        return q;
    }

    Vecd directionToBulk(const Vecd &position) const { return query(position).inward_normal; }

    bool insideExpandedBoundingBox(const Vecd &position, Real padding) const
    {
        for (int d = 0; d < Dimensions; ++d)
        {
            if (position[d] < bbox_lower_[d] - padding || position[d] > bbox_upper_[d] + padding)
                return false;
        }
        return true;
    }

    const Vecd &bboxLower() const { return bbox_lower_; }
    const Vecd &bboxUpper() const { return bbox_upper_; }

    Real totalArea() const
    {
        Real area = 0.0;
        for (const auto &tri : triangles_)
        {
            area += 0.5 * ((tri.b - tri.a).cross(tri.c - tri.a)).norm();
        }
        return area;
    }

private:
    void updateBoundingBox()
    {
        bbox_lower_ = Vecd::Constant(std::numeric_limits<Real>::max());
        bbox_upper_ = Vecd::Constant(-std::numeric_limits<Real>::max());
        for (const auto &tri : triangles_)
        {
            for (int d = 0; d < Dimensions; ++d)
            {
                bbox_lower_[d] = SMIN(bbox_lower_[d], SMIN(tri.a[d], SMIN(tri.b[d], tri.c[d])));
                bbox_upper_[d] = SMAX(bbox_upper_[d], SMAX(tri.a[d], SMAX(tri.b[d], tri.c[d])));
            }
        }
    }

    bool loadBinarySTL(const std::string &filename)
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

            Triangle tri;
            tri.a = scale_ * Vecd(Real(v1[0]), Real(v1[1]), Real(v1[2]));
            tri.b = scale_ * Vecd(Real(v2[0]), Real(v2[1]), Real(v2[2]));
            tri.c = scale_ * Vecd(Real(v3[0]), Real(v3[1]), Real(v3[2]));
            Vecd input_n{Real(n[0]), Real(n[1]), Real(n[2])};
            Vecd geom_n = (tri.b - tri.a).cross(tri.c - tri.a);
            tri.normal = safeNormalize(input_n.norm() > TinyReal ? input_n : geom_n);
            triangles_.push_back(tri);
        }
        return true;
    }

    bool loadAsciiSTL(const std::string &filename)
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
};
} // namespace stl_surface

class SurfaceInwardBufferRegion {
private:
    stl_surface::SurfaceFieldFromSTL &surface_;
    Real thickness_;

public:
    SurfaceInwardBufferRegion(stl_surface::SurfaceFieldFromSTL &surface, Real thickness)
        : surface_(surface), thickness_(thickness) {}

    bool contains(const Vecd &position) const
    {
        if (!surface_.insideExpandedBoundingBox(position, thickness_))
            return false;
        auto q = surface_.query(position);
        return q.signed_inward_distance >= 0.0 && q.signed_inward_distance <= thickness_;
    }

    bool tryQueryContains(const Vecd &position, stl_surface::SurfaceFieldFromSTL::Query &q) const
    {
        if (!surface_.insideExpandedBoundingBox(position, thickness_))
            return false;
        q = surface_.query(position);
        return q.signed_inward_distance >= 0.0 && q.signed_inward_distance <= thickness_;
    }

    bool nearSurfaceBox(const Vecd &position, Real extra_padding = 0.0) const
    {
        return surface_.insideExpandedBoundingBox(position, thickness_ + extra_padding);
    }

    Real thickness() const { return thickness_; }
};
class LocalSurfaceFlowRateInletVelocityCondition {
private:
    BaseParticles &particles_;
    SurfaceInwardBufferRegion &buffer_region_;
    stl_surface::SurfaceFieldFromSTL &surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real target_mean_normal_speed_;
    Real ramp_time_;
    Real *physical_time_;

public:
    LocalSurfaceFlowRateInletVelocityCondition(FluidBody &fluid_body,
                                               SurfaceInwardBufferRegion &buffer_region,
                                               stl_surface::SurfaceFieldFromSTL &surface,
                                               Real target_mean_normal_speed,
                                               Real ramp_time)
        : particles_(fluid_body.getBaseParticles()),
          buffer_region_(buffer_region),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          target_mean_normal_speed_(target_mean_normal_speed),
          ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")) {}

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_)
                   ? 0.5 * target_mean_normal_speed_ * (1.0 - std::cos(Pi * t / ramp_time_))
                   : target_mean_normal_speed_;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const Real speed = currentSpeed();
        const size_t total_particles = particles_.TotalRealParticles();
        stl_surface::SurfaceFieldFromSTL::Query q;
        for (size_t i = 0; i < total_particles; ++i)
        {
            if (!buffer_region_.tryQueryContains(pos_[i], q))
                continue;
            vel_[i] = speed * q.inward_normal;
        }
    }
};

class SurfaceThinLayerInjectorByLocalNormal {
private:
    FluidBody &fluid_body_;
    SurfaceInwardBufferRegion &buffer_region_;
    BaseParticles &particles_;
    stl_surface::SurfaceFieldFromSTL &surface_;

    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *Vol_;

    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;
    Real back_shift_factor_;
    Real occupancy_factor_;
    Real min_speed_ratio_;
    Real ref_rho_;
    Real ref_p_;
    size_t target_inlet_particles_;
    int max_passes_;

public:
    SurfaceThinLayerInjectorByLocalNormal(FluidBody &fluid_body,
                                          SurfaceInwardBufferRegion &buffer_region,
                                          stl_surface::SurfaceFieldFromSTL &surface,
                                          Real inlet_speed,
                                          Real ramp_time,
                                          Real back_shift_factor,
                                          Real occupancy_factor,
                                          Real min_speed_ratio,
                                          Real ref_rho,
                                          Real ref_p,
                                          Real c_ref,
                                          int max_passes)
        : fluid_body_(fluid_body),
          buffer_region_(buffer_region),
          particles_(fluid_body.getBaseParticles()),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          Vol_(particles_.VolumetricMeasures()),
          target_speed_(inlet_speed),
          ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          back_shift_factor_(back_shift_factor),
          occupancy_factor_(occupancy_factor),
          min_speed_ratio_(min_speed_ratio),
          ref_rho_(ref_rho),
          ref_p_(ref_p),
          target_inlet_particles_(0),
          max_passes_(max_passes)
    {
        (void)c_ref;
        const size_t initial_total = particles_.TotalRealParticles();
        for (size_t i = 0; i < initial_total; ++i)
            if (buffer_region_.contains(pos_[i]))
                ++target_inlet_particles_;
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_)
                   ? 0.5 * target_speed_ * (1.0 - std::cos(Pi * t / ramp_time_))
                   : target_speed_;
    }

    void exec()
    {
        Real speed = currentSpeed();
        if (speed < min_speed_ratio_ * target_speed_)
            return;

        for (int pass = 0; pass < max_passes_; ++pass)
        {
            const size_t total_now = particles_.TotalRealParticles();
            size_t current_inlet_particles = 0;
            for (size_t i = 0; i < total_now; ++i)
                if (buffer_region_.contains(pos_[i]))
                    ++current_inlet_particles;
            if (current_inlet_particles >= target_inlet_particles_)
                break;

            StdVec<size_t> seed_indices;
            StdVec<Vecd> spawn_positions;
            StdVec<Vecd> spawn_velocities;
            seed_indices.reserve(512);
            spawn_positions.reserve(512);
            spawn_velocities.reserve(512);

            for (size_t i = 0; i < total_now; ++i)
            {
                if (!buffer_region_.contains(pos_[i]))
                    continue;

                Vecd local_dir = surface_.directionToBulk(pos_[i]);
                Vecd target_vel = speed * local_dir;
                vel_[i] = target_vel;

                Real dp = std::pow(Vol_[i], 1.0 / Real(Dimensions));
                Vecd candidate = pos_[i] - local_dir * (back_shift_factor_ * dp);

                if (!buffer_region_.contains(candidate))
                    continue;
                if (occupiedByExistingParticle(candidate, occupancy_factor_ * dp, total_now))
                    continue;
                if (occupiedByPendingSpawn(candidate, occupancy_factor_ * dp, spawn_positions))
                    continue;

                seed_indices.push_back(i);
                spawn_positions.push_back(candidate);
                spawn_velocities.push_back(target_vel);
            }

            if (seed_indices.empty())
                break;

            size_t max_needed = target_inlet_particles_ - current_inlet_particles;
            size_t injections = std::min(max_needed, seed_indices.size());

            for (size_t k = 0; k < injections; ++k)
            {
                particles_.checkEnoughReserve();
                size_t seed = seed_indices[k];
                size_t new_index = particles_.createRealParticleFrom(seed);
                pos_[new_index] = spawn_positions[k];
                vel_[new_index] = spawn_velocities[k];
                rho_[new_index] = ref_rho_;
                p_[new_index] = ref_p_;
            }
        }
    }

private:
    bool occupiedByExistingParticle(const Vecd &candidate, Real tol, size_t total_particles) const
    {
        Real tol2 = tol * tol;
        for (size_t j = 0; j < total_particles; ++j)
            if ((pos_[j] - candidate).squaredNorm() < tol2)
                return true;
        return false;
    }

    bool occupiedByPendingSpawn(const Vecd &candidate, Real tol, const StdVec<Vecd> &pending_positions) const
    {
        Real tol2 = tol * tol;
        for (const auto &x : pending_positions)
            if ((x - candidate).squaredNorm() < tol2)
                return true;
        return false;
    }
};

class UniformInitialPressureField {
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
          rho_ref_(rho_ref),
          c_ref_(c_ref),
          p_init_(p_init) {}

    void exec()
    {
        const size_t total_particles = particles_.TotalRealParticles();
        const Real rho_init = rho_ref_ + p_init_ / (c_ref_ * c_ref_);
        for (size_t i = 0; i < total_particles; ++i)
        {
            rho_[i] = rho_init;
            p_[i] = p_init_;
        }
    }
};

class OutletFixedPressureBufferCondition {
private:
    BaseParticles &particles_;
    SurfaceInwardBufferRegion &buffer_region_;
    stl_surface::SurfaceFieldFromSTL &surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real target_pressure_;
    Real min_density_ratio_;
    bool suppress_backflow_;

public:
    OutletFixedPressureBufferCondition(FluidBody &fluid_body,
                                       SurfaceInwardBufferRegion &buffer_region,
                                       stl_surface::SurfaceFieldFromSTL &surface,
                                       Real rho_ref,
                                       Real c_ref,
                                       Real target_pressure,
                                       Real min_density_ratio,
                                       bool suppress_backflow)
        : particles_(fluid_body.getBaseParticles()),
          buffer_region_(buffer_region),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_ref_(rho_ref),
          c_ref_(c_ref),
          target_pressure_(target_pressure),
          min_density_ratio_(min_density_ratio),
          suppress_backflow_(suppress_backflow) {}

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total_particles = particles_.TotalRealParticles();
        Real rho_target = rho_ref_ + target_pressure_ / (c_ref_ * c_ref_);
        rho_target = SMAX(rho_target, min_density_ratio_ * rho_ref_);

        stl_surface::SurfaceFieldFromSTL::Query q;
        for (size_t i = 0; i < total_particles; ++i)
        {
            if (!buffer_region_.tryQueryContains(pos_[i], q))
                continue;

            // 强制定压：把出口缓冲层拉回目标压力和状态方程密度。
            p_[i] = target_pressure_;
            rho_[i] = rho_target;

            if (suppress_backflow_)
            {
                Vecd outward_dir = -q.inward_normal;
                Real outward_speed = vel_[i].dot(outward_dir);
                if (outward_speed < 0.0)
                    vel_[i] -= outward_speed * outward_dir;
            }
        }
    }
};

class SurfaceSignedDistanceOutflowDeletion {
private:
    BaseParticles &particles_;
    stl_surface::SurfaceFieldFromSTL &outlet_surface_;
    Vecd *pos_;
    Real delete_distance_;
    size_t last_deleted_count_;

public:
    SurfaceSignedDistanceOutflowDeletion(FluidBody &fluid_body,
                                         stl_surface::SurfaceFieldFromSTL &outlet_surface,
                                         Real delete_distance)
        : particles_(fluid_body.getBaseParticles()),
          outlet_surface_(outlet_surface),
          pos_(particles_.ParticlePositions()),
          delete_distance_(delete_distance),
          last_deleted_count_(0) {}

    void exec()
    {
        last_deleted_count_ = 0;
        size_t i = 0;
        while (i < particles_.TotalRealParticles())
        {
            // 先用 outlet.stl 包围盒粗筛，绝大多数内部粒子不做昂贵的最近三角面搜索。
            if (!outlet_surface_.insideExpandedBoundingBox(pos_[i], Real(2.0) * delete_distance_))
            {
                ++i;
                continue;
            }

            const Real signed_inward_distance = outlet_surface_.query(pos_[i]).signed_inward_distance;

            if (signed_inward_distance <= -delete_distance_)
            {
                particles_.switchToBufferParticle(i);
                ++last_deleted_count_;
                // 不递增 i：switchToBufferParticle 会把最后一个真实粒子交换到当前位置，需继续检查当前位置。
            }
            else
            {
                ++i;
            }
        }
    }

    size_t lastDeletedCount() const { return last_deleted_count_; }
};

class OutletPressureDiagnostic {
private:
    BaseParticles &particles_;
    SurfaceInwardBufferRegion &buffer_region_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;

public:
    OutletPressureDiagnostic(FluidBody &fluid_body,
                             SurfaceInwardBufferRegion &buffer_region)
        : particles_(fluid_body.getBaseParticles()),
          buffer_region_(buffer_region),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")) {}

    void printSummary(size_t iteration, Real physical_time, size_t deleted_count) const
    {
        const size_t total = particles_.TotalRealParticles();
        size_t count = 0;
        Real mean_pressure = 0.0;
        Real mean_density = 0.0;
        Real mean_speed = 0.0;

        stl_surface::SurfaceFieldFromSTL::Query q;
        for (size_t i = 0; i < total; ++i)
        {
            if (!buffer_region_.tryQueryContains(pos_[i], q))
                continue;
            mean_pressure += p_[i];
            mean_density += rho_[i];
            mean_speed += vel_[i].norm();
            ++count;
        }

        if (count > 0)
        {
            mean_pressure /= Real(count);
            mean_density /= Real(count);
            mean_speed /= Real(count);
        }

        std::cout << std::fixed << std::setprecision(9)
                  << "[OutletDiag] N=" << iteration
                  << ", Time=" << physical_time
                  << ", count=" << count
                  << ", mean_p=" << mean_pressure
                  << ", mean_rho=" << mean_density
                  << ", mean|v|=" << mean_speed
                  << ", deleted_last_step=" << deleted_count
                  << std::endl;
    }
};


class InitialFluidParticleThinner {
private:
    BaseParticles &particles_;
    Vecd *pos_;
    Real *Vol_;
    stl_surface::SurfaceFieldFromSTL &inlet_surface_;
    stl_surface::SurfaceFieldFromSTL &outlet_surface_;
    stl_surface::SurfaceFieldFromSTL &wall_surface_;
    Real dp_;
    Real preserve_thickness_;
    int stride_;
    bool enabled_;

public:
    InitialFluidParticleThinner(FluidBody &fluid_body,
                                stl_surface::SurfaceFieldFromSTL &inlet_surface,
                                stl_surface::SurfaceFieldFromSTL &outlet_surface,
                                stl_surface::SurfaceFieldFromSTL &wall_surface,
                                Real dp,
                                Real preserve_thickness,
                                int stride,
                                bool enabled)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          Vol_(particles_.VolumetricMeasures()),
          inlet_surface_(inlet_surface),
          outlet_surface_(outlet_surface),
          wall_surface_(wall_surface),
          dp_(dp),
          preserve_thickness_(preserve_thickness),
          stride_(stride),
          enabled_(enabled) {}

    bool nearPreservedBoundary(const Vecd &x) const
    {
        // 入口/出口缓冲区附近不稀疏化，否则开边界会失效。
        if (inlet_surface_.insideExpandedBoundingBox(x, preserve_thickness_))
        {
            auto q = inlet_surface_.query(x);
            if (q.signed_inward_distance >= -dp_ && q.signed_inward_distance <= preserve_thickness_)
                return true;
        }
        if (outlet_surface_.insideExpandedBoundingBox(x, preserve_thickness_))
        {
            auto q = outlet_surface_.query(x);
            if (q.signed_inward_distance >= -dp_ && q.signed_inward_distance <= preserve_thickness_)
                return true;
        }

        // 壁面附近也不稀疏化：保持近壁流体-固体接触邻域，降低“壁面漏粒子/流体外溢”的风险。
        if (wall_surface_.insideExpandedBoundingBox(x, preserve_thickness_))
        {
            auto q = wall_surface_.query(x);
            if (std::fabs(q.signed_inward_distance) <= preserve_thickness_)
                return true;
        }
        return false;
    }

    bool keepByDeterministicCheckerboard(const Vecd &x) const
    {
        if (stride_ <= 1)
            return true;

        const long ix = static_cast<long>(std::floor(x[0] / dp_));
        const long iy = static_cast<long>(std::floor(x[1] / dp_));
        const long iz = static_cast<long>(std::floor(x[2] / dp_));

        // stride=2 大约保留 1/2，stride=3 大约保留 1/3。
        long key = ix + 3L * iy + 7L * iz;
        long mod = key % stride_;
        if (mod < 0)
            mod += stride_;
        return mod == 0;
    }

    void exec()
    {
        if (!enabled_ || stride_ <= 1)
        {
            std::cout << "[FluidThinning] disabled. RealParticles="
                      << particles_.TotalRealParticles() << std::endl;
            return;
        }

        const size_t before = particles_.TotalRealParticles();
        size_t removed = 0;
        size_t preserved_open_boundary = 0;
        size_t i = 0;

        while (i < particles_.TotalRealParticles())
        {
            if (nearPreservedBoundary(pos_[i]))
            {
                ++preserved_open_boundary;
                ++i;
                continue;
            }

            if (!keepByDeterministicCheckerboard(pos_[i]))
            {
                particles_.switchToBufferParticle(i);
                ++removed;
                continue;
            }

            // 只减少流体粒子数量，不改变物理密度；保留下来的粒子用更大的体积代表被删掉的流体体积。
            Vol_[i] *= Real(stride_);
            ++i;
        }

        std::cout << "[FluidThinning] before=" << before
                  << ", after=" << particles_.TotalRealParticles()
                  << ", removed=" << removed
                  << ", stride=" << stride_
                  << ", preserved_open_boundary=" << preserved_open_boundary
                  << std::endl;
    }
};

class InletVelocityDiagnostic {
private:
    BaseParticles &particles_;
    SurfaceInwardBufferRegion &buffer_region_;
    stl_surface::SurfaceFieldFromSTL &surface_;
    Vecd *pos_;
    Vecd *vel_;

public:
    InletVelocityDiagnostic(FluidBody &fluid_body,
                            SurfaceInwardBufferRegion &buffer_region,
                            stl_surface::SurfaceFieldFromSTL &surface)
        : particles_(fluid_body.getBaseParticles()),
          buffer_region_(buffer_region),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")) {}

    void printSummary(size_t iteration, Real physical_time) const
    {
        const size_t total = particles_.TotalRealParticles();
        size_t count = 0;
        Real mean_speed = 0.0;
        Real max_speed = 0.0;
        Real mean_normal_speed = 0.0;
        Vecd mean_velocity = Vecd::Zero();
        Vecd mean_direction = Vecd::Zero();

        stl_surface::SurfaceFieldFromSTL::Query q;
        for (size_t i = 0; i < total; ++i)
        {
            if (!buffer_region_.tryQueryContains(pos_[i], q))
                continue;
            Vecd v = vel_[i];
            Real speed = v.norm();
            mean_speed += speed;
            mean_normal_speed += v.dot(q.inward_normal);
            max_speed = SMAX(max_speed, speed);
            mean_velocity += v;
            if (speed > TinyReal)
                mean_direction += v / speed;
            ++count;
        }

        if (count == 0)
        {
            std::cout << "[InletDiag] N=" << iteration
                      << ", Time=" << physical_time
                      << ", inlet particles = 0" << std::endl;
            return;
        }

        mean_speed /= Real(count);
        mean_normal_speed /= Real(count);
        mean_velocity /= Real(count);
        mean_direction /= Real(count);
        if (mean_direction.norm() > TinyReal)
            mean_direction /= mean_direction.norm();

        std::cout << std::fixed << std::setprecision(9)
                  << "[InletDiag] N=" << iteration
                  << ", Time=" << physical_time
                  << ", count=" << count
                  << ", mean|v|=" << mean_speed
                  << ", max|v|=" << max_speed
                  << ", mean(v·n)=" << mean_normal_speed
                  << ", mean_v=(" << mean_velocity[0] << ", " << mean_velocity[1] << ", " << mean_velocity[2] << ")"
                  << ", mean_dir=(" << mean_direction[0] << ", " << mean_direction[1] << ", " << mean_direction[2] << ")"
                  << std::endl;
    }
};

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

int main(int ac, char *av[])
{
    using Kernel = float;
    using Index = int;

    SPH_Parameters<Kernel, Index> parameters("../input/sph_parameter.in");

    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string wall_stl = parameters.filename_input_solid;
    const std::string inlet_surface_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> wall_mesh = SurfaceMesh<Kernel, Index>::loadSTL(wall_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_surface_stl);
    SurfaceMesh<Kernel, Index> outlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(outlet_stl);

    auto fluid_bbox = scaledBoundingBox(fluid_mesh, length_scale);
    auto wall_bbox = scaledBoundingBox(wall_mesh, length_scale);
    auto inlet_bbox = scaledBoundingBox(inlet_mesh, length_scale);
    auto outlet_bbox = scaledBoundingBox(outlet_mesh, length_scale);

    Vec3d bbox_min(
        std::min(std::min(fluid_bbox.first[0], wall_bbox.first[0]), std::min(inlet_bbox.first[0], outlet_bbox.first[0])) - margin,
        std::min(std::min(fluid_bbox.first[1], wall_bbox.first[1]), std::min(inlet_bbox.first[1], outlet_bbox.first[1])) - margin,
        std::min(std::min(fluid_bbox.first[2], wall_bbox.first[2]), std::min(inlet_bbox.first[2], outlet_bbox.first[2])) - margin);

    Vec3d bbox_max(
        std::max(std::max(fluid_bbox.second[0], wall_bbox.second[0]), std::max(inlet_bbox.second[0], outlet_bbox.second[0])) + margin,
        std::max(std::max(fluid_bbox.second[1], wall_bbox.second[1]), std::max(inlet_bbox.second[1], outlet_bbox.second[1])) + margin,
        std::max(std::max(fluid_bbox.second[2], wall_bbox.second[2]), std::max(inlet_bbox.second[2], outlet_bbox.second[2])) + margin);

    Real global_resolution = (bbox_max - bbox_min).norm() / CaseParam::reference_resolution_divisor;
    Real inlet_buffer_thickness = CaseParam::inlet_buffer_thickness_ratio * global_resolution;
    Real outlet_pressure_buffer_thickness = CaseParam::outlet_pressure_buffer_thickness_ratio * global_resolution;
    Real outlet_delete_offset = CaseParam::outlet_delete_offset_ratio * global_resolution;

    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox.first + fluid_bbox.second);
    stl_surface::SurfaceFieldFromSTL inlet_surface(inlet_surface_stl, length_scale, fluid_bulk_reference);
    stl_surface::SurfaceFieldFromSTL outlet_surface(outlet_stl, length_scale, fluid_bulk_reference);
    stl_surface::SurfaceFieldFromSTL wall_surface(wall_stl, length_scale, fluid_bulk_reference);

    Real inlet_area = inlet_surface.totalArea();
    if (inlet_area <= TinyReal)
    {
        std::cerr << "[Error] inlet surface total area <= 0." << std::endl;
        return 1;
    }

    Real target_mass_flow_rate = CaseParam::inlet_mass_flow_rate;
    if (target_mass_flow_rate <= TinyReal)
        target_mass_flow_rate = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;

    Real inlet_mean_normal_speed = target_mass_flow_rate / (CaseParam::rho_f * inlet_area);
    Real c_f = CaseParam::sound_speed_ratio * inlet_mean_normal_speed;

    std::cout << std::fixed << std::setprecision(9)
              << "[InletSurface] surface_area = " << inlet_area << std::endl
              << "[InletSurface] target_mass_flow_rate = " << target_mass_flow_rate << std::endl
              << "[InletSurface] mean_normal_speed = " << inlet_mean_normal_speed << std::endl
              << "[InletSurface] buffer_thickness = " << inlet_buffer_thickness << std::endl
              << "[PressureInit] initial_pressure = " << CaseParam::initial_pressure << std::endl
              << "[FixedPressureOutlet] outlet_pressure = " << CaseParam::outlet_pressure << std::endl
              << "[FixedPressureOutlet] buffer_thickness = " << outlet_pressure_buffer_thickness << std::endl
              << "[FixedPressureOutlet] delete_offset = " << outlet_delete_offset << std::endl
              << "[FixedPressureOutlet] deletion = outlet STL signed-distance deletion" << std::endl
              << "[Fluid] sound_speed = " << c_f << std::endl
              << "[Efficiency] output_interval = " << CaseParam::output_interval << std::endl
              << "[Efficiency] initial_fluid_thinning = " << (CaseParam::enable_initial_fluid_thinning ? "on" : "off")
              << ", thinning_stride = " << CaseParam::fluid_thinning_stride << std::endl
              << "[Efficiency] inlet_injection = " << (CaseParam::enable_inlet_injection ? "on" : "off")
              << ", injector_exec_interval = " << CaseParam::injector_exec_interval << std::endl;

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    ParticleBuffer<ReserveSizeFactor> inlet_particle_buffer(CaseParam::enable_inlet_injection ? 0.5 : 0.1);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(inlet_particle_buffer);

    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    // 计算加速：只稀疏化流体粒子；壁面粒子仍按 global_resolution 生成，不改变壁面粒子数量密度。
    // 为避免入口/出口边界失效，保留入口/出口附近若干层流体粒子。
    InitialFluidParticleThinner initial_fluid_thinner(fluid_body,
                                                       inlet_surface,
                                                       outlet_surface,
                                                       wall_surface,
                                                       global_resolution,
                                                       CaseParam::thinning_preserve_open_boundary_layers * global_resolution,
                                                       CaseParam::fluid_thinning_stride,
                                                       CaseParam::enable_initial_fluid_thinning);
    initial_fluid_thinner.exec();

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
        get_fluid_advection_time_step_size(fluid_body, inlet_mean_normal_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    SurfaceInwardBufferRegion inlet_buffer_region(inlet_surface, inlet_buffer_thickness);
    SurfaceInwardBufferRegion outlet_buffer_region(outlet_surface, outlet_pressure_buffer_thickness);

    LocalSurfaceFlowRateInletVelocityCondition inlet_velocity_condition(
        fluid_body, inlet_buffer_region, inlet_surface, inlet_mean_normal_speed, CaseParam::inlet_ramp_time);

    OutletFixedPressureBufferCondition outlet_pressure_condition(fluid_body,
                                                                 outlet_buffer_region,
                                                                 outlet_surface,
                                                                 CaseParam::rho_f,
                                                                 c_f,
                                                                 CaseParam::outlet_pressure,
                                                                 CaseParam::outlet_min_density_ratio,
                                                                 CaseParam::outlet_suppress_backflow);

    SurfaceThinLayerInjectorByLocalNormal inlet_injector(fluid_body,
                                                         inlet_buffer_region,
                                                         inlet_surface,
                                                         inlet_mean_normal_speed,
                                                         CaseParam::inlet_ramp_time,
                                                         CaseParam::injector_back_shift_factor,
                                                         CaseParam::injector_occupancy_factor,
                                                         CaseParam::injector_min_speed_ratio,
                                                         CaseParam::rho_f,
                                                         CaseParam::initial_pressure,
                                                         c_f,
                                                         CaseParam::injector_max_passes);

    InletVelocityDiagnostic inlet_diagnostic(fluid_body, inlet_buffer_region, inlet_surface);
    OutletPressureDiagnostic outlet_diagnostic(fluid_body, outlet_buffer_region);
    UniformInitialPressureField initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    // 出口删除区：基于 outlet.stl 的有符号距离，而不是全局轴对齐盒。
    // 删除准则：signed_inward_distance <= -outlet_delete_offset。
    SurfaceSignedDistanceOutflowDeletion outlet_deletion(fluid_body,
                                                         outlet_surface,
                                                         outlet_delete_offset);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    initialize_pressure.exec();
    outlet_pressure_condition.exec(0.0);

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile(0);

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval &&
               physical_time < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = SMIN(dt_to_output, dt_to_end);

            Real Dt = SMIN(get_fluid_advection_time_step_size.exec(), Dt_limit);

            update_density_by_summation.exec();
            // 密度求和之后立即重置出口定压层，避免出口缓冲区被普通内部密度更新破坏。
            outlet_pressure_condition.exec(0.0);
            inlet_velocity_condition.exec(0.0);
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                // 自定义 STL 开边界很耗时：默认每隔 boundary_condition_substep_interval 个声学子步施加一次。
                // 若出口压力振荡或入口速度不足，将 boundary_condition_substep_interval 改为 1。
                if (inner_ite_dt % CaseParam::boundary_condition_substep_interval == 0)
                {
                    inlet_velocity_condition.exec(dt);
                    outlet_pressure_condition.exec(0.0);
                }

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            if (CaseParam::enable_inlet_injection &&
                (number_of_iterations % CaseParam::injector_exec_interval == 0))
            {
                inlet_injector.exec();
            }

            outlet_pressure_condition.exec(0.0);
            outlet_deletion.exec();

            fluid_body.updateCellLinkedList();
            // 壁面是固定边界，不需要每一步重建壁面 cell-linked list。
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::sorting_interval == 0 &&
                number_of_iterations != 0)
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
                inlet_diagnostic.printSummary(number_of_iterations, physical_time);
                outlet_diagnostic.printSummary(number_of_iterations,
                                               physical_time,
                                               outlet_deletion.lastDeletedCount());
            }

            number_of_iterations++;
        }

        if (CaseParam::output_vorticity)
            compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
