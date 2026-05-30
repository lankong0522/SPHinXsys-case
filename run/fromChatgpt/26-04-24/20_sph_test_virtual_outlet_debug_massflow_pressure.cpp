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
    Real rho_f = 5.5;

    // -----------------------------
    // 入口控制
    // -----------------------------
    // 若 inlet_mass_flow_rate > 0，则按质量流量换算入口平均法向速度；
    // 否则退回到 fallback_mean_normal_speed.
    Real fallback_mean_normal_speed = 20.0;
    Real inlet_mass_flow_rate = 0.0;

    // -----------------------------
    // 压力
    // -----------------------------
    Real initial_pressure = 5.0e5;
    Real outlet_pressure = 5.0e5;

    // -----------------------------
    // 流体
    // -----------------------------
    Real sound_speed_ratio = 30.0;
    Real mu_f = 5e-5;
    Real inlet_ramp_time = 5.0;

    // -----------------------------
    // 时间
    // -----------------------------
    Real end_time = 3.0;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;

    // -----------------------------
    // 入口 surface.stl -> 自动沿法线向内构造缓冲层
    // -----------------------------
    Real inlet_buffer_thickness_ratio = 2.5;

    // -----------------------------
    // 入口补粒子
    // -----------------------------
    Real injector_back_shift_factor = 1.0;
    Real injector_occupancy_factor = 0.45;
    Real injector_min_speed_ratio = 0.10;
    int injector_max_passes = 3;

    // -----------------------------
    // 出口“虚粒子层”参数
    // -----------------------------
    // 出口外侧虚粒子层厚度
    Real outlet_virtual_layer_thickness_ratio = 3.0;

    // 从出口内侧多厚的真实粒子层作为“镜像源层”
    Real outlet_source_layer_thickness_ratio = 1.0;

    // 生成虚粒子时的占据判据
    Real outlet_virtual_occupancy_factor = 0.45;

    // 出口外侧清理区：会把整个虚粒子层和已经流出的粒子一起删掉
    // 然后重新生成新的虚粒子层
    Real outlet_cleanup_extra_thickness_ratio = 4.0;

    // 密度下限
    Real outlet_min_density_ratio = 0.20;

    int sorting_interval = 100;
    int screen_output_interval = 20;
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
        // 自动统一法线朝向流体主体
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
        auto q = surface_.query(position);
        return q.signed_inward_distance >= 0.0 && q.signed_inward_distance <= thickness_;
    }

    Real thickness() const { return thickness_; }
};

class SurfaceOutwardBufferRegion {
private:
    stl_surface::SurfaceFieldFromSTL &surface_;
    Real thickness_;

public:
    SurfaceOutwardBufferRegion(stl_surface::SurfaceFieldFromSTL &surface, Real thickness)
        : surface_(surface), thickness_(thickness) {}

    bool contains(const Vecd &position) const
    {
        auto q = surface_.query(position);
        return q.signed_inward_distance <= 0.0 && q.signed_inward_distance >= -thickness_;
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
        for (size_t i = 0; i < total_particles; ++i)
        {
            if (!buffer_region_.contains(pos_[i]))
                continue;
            Vecd local_dir = surface_.directionToBulk(pos_[i]);
            vel_[i] = speed * local_dir;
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

// ==========================================================
// 出口虚粒子层生成器
// ==========================================================
class OutletVirtualLayerGenerator {
private:
    FluidBody &fluid_body_;
    BaseParticles &particles_;
    SurfaceInwardBufferRegion &source_region_;
    SurfaceOutwardBufferRegion &virtual_region_;
    stl_surface::SurfaceFieldFromSTL &surface_;

    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *Vol_;

    Real target_pressure_;
    Real rho_target_;
    Real occupancy_factor_;
    Real dp_ref_;

public:
    OutletVirtualLayerGenerator(FluidBody &fluid_body,
                                SurfaceInwardBufferRegion &source_region,
                                SurfaceOutwardBufferRegion &virtual_region,
                                stl_surface::SurfaceFieldFromSTL &surface,
                                Real target_pressure,
                                Real rho_ref,
                                Real c_ref,
                                Real occupancy_factor,
                                Real dp_ref)
        : fluid_body_(fluid_body),
          particles_(fluid_body.getBaseParticles()),
          source_region_(source_region),
          virtual_region_(virtual_region),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          Vol_(particles_.VolumetricMeasures()),
          target_pressure_(target_pressure),
          rho_target_(SMAX(rho_ref + target_pressure / (c_ref * c_ref),
                           CaseParam::outlet_min_density_ratio * rho_ref)),
          occupancy_factor_(occupancy_factor),
          dp_ref_(dp_ref) {}

    void exec()
    {
        const size_t total_now = particles_.TotalRealParticles();
        const int n_layers = SMAX(1, int(std::ceil(virtual_region_.thickness() / dp_ref_)));
        const Real tol = occupancy_factor_ * dp_ref_;

        StdVec<size_t> seed_indices;
        StdVec<Vecd> spawn_positions;
        StdVec<Vecd> spawn_velocities;

        seed_indices.reserve(2048);
        spawn_positions.reserve(2048);
        spawn_velocities.reserve(2048);

        for (size_t i = 0; i < total_now; ++i)
        {
            if (!source_region_.contains(pos_[i]))
                continue;

            auto q = surface_.query(pos_[i]);
            Vecd outward_dir = -q.inward_normal;

            Vecd v_src = vel_[i];
            Real vn = SMAX(v_src.dot(outward_dir), 0.0);
            Vecd src_vel = vn * outward_dir; // 只保留法向外流，抑制切向飞散

            for (int layer = 0; layer < n_layers; ++layer)
            {
                Real layer_distance = (Real(layer) + Real(0.5)) * dp_ref_;
                Vecd candidate = q.closest_point - layer_distance * q.inward_normal;

                if (!virtual_region_.contains(candidate))
                    continue;
                if (occupiedByExistingParticle(candidate, tol, total_now))
                    continue;
                if (occupiedByPendingSpawn(candidate, tol, spawn_positions))
                    continue;

                seed_indices.push_back(i);
                spawn_positions.push_back(candidate);
                spawn_velocities.push_back(src_vel);
            }
        }

        for (size_t k = 0; k < seed_indices.size(); ++k)
        {
            particles_.checkEnoughReserve();
            size_t seed = seed_indices[k];
            size_t new_index = particles_.createRealParticleFrom(seed);
            pos_[new_index] = spawn_positions[k];
            vel_[new_index] = spawn_velocities[k];
            rho_[new_index] = rho_target_;
            p_[new_index] = target_pressure_;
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

// ==========================================================
// 出口外侧虚粒子层定压条件
// ==========================================================
class OutletVirtualLayerCondition {
private:
    BaseParticles &particles_;
    SurfaceOutwardBufferRegion &virtual_region_;
    stl_surface::SurfaceFieldFromSTL &surface_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real target_pressure_;
    Real rho_target_;

public:
    OutletVirtualLayerCondition(FluidBody &fluid_body,
                                SurfaceOutwardBufferRegion &virtual_region,
                                stl_surface::SurfaceFieldFromSTL &surface,
                                Real rho_ref,
                                Real c_ref,
                                Real target_pressure)
        : particles_(fluid_body.getBaseParticles()),
          virtual_region_(virtual_region),
          surface_(surface),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          target_pressure_(target_pressure),
          rho_target_(SMAX(rho_ref + target_pressure / (c_ref * c_ref),
                           CaseParam::outlet_min_density_ratio * rho_ref)) {}

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const size_t total_particles = particles_.TotalRealParticles();

        for (size_t i = 0; i < total_particles; ++i)
        {
            if (!virtual_region_.contains(pos_[i]))
                continue;

            p_[i] = target_pressure_;
            rho_[i] = rho_target_;

            Vecd outward_dir = -surface_.directionToBulk(pos_[i]);
            Real vn = vel_[i].dot(outward_dir);

            // 出口外虚层不允许朝域内回流
            if (vn < 0.0)
                vel_[i] -= vn * outward_dir;
        }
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

        for (size_t i = 0; i < total; ++i)
        {
            if (!buffer_region_.contains(pos_[i]))
                continue;
            Vecd v = vel_[i];
            Real speed = v.norm();
            Vecd n = surface_.directionToBulk(pos_[i]);
            mean_speed += speed;
            mean_normal_speed += v.dot(n);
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
    const std::string outlet_surface_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> wall_mesh = SurfaceMesh<Kernel, Index>::loadSTL(wall_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_surface_stl);
    SurfaceMesh<Kernel, Index> outlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(outlet_surface_stl);

    auto fluid_bbox0 = scaledBoundingBox(fluid_mesh, length_scale);
    auto wall_bbox0 = scaledBoundingBox(wall_mesh, length_scale);
    auto inlet_bbox0 = scaledBoundingBox(inlet_mesh, length_scale);
    auto outlet_bbox0 = scaledBoundingBox(outlet_mesh, length_scale);

    Vec3d bbox_min0(
        std::min(std::min(fluid_bbox0.first[0], wall_bbox0.first[0]), std::min(inlet_bbox0.first[0], outlet_bbox0.first[0])) - margin,
        std::min(std::min(fluid_bbox0.first[1], wall_bbox0.first[1]), std::min(inlet_bbox0.first[1], outlet_bbox0.first[1])) - margin,
        std::min(std::min(fluid_bbox0.first[2], wall_bbox0.first[2]), std::min(inlet_bbox0.first[2], outlet_bbox0.first[2])) - margin);

    Vec3d bbox_max0(
        std::max(std::max(fluid_bbox0.second[0], wall_bbox0.second[0]), std::max(inlet_bbox0.second[0], outlet_bbox0.second[0])) + margin,
        std::max(std::max(fluid_bbox0.second[1], wall_bbox0.second[1]), std::max(inlet_bbox0.second[1], outlet_bbox0.second[1])) + margin,
        std::max(std::max(fluid_bbox0.second[2], wall_bbox0.second[2]), std::max(inlet_bbox0.second[2], outlet_bbox0.second[2])) + margin);

    Real global_resolution = (bbox_max0 - bbox_min0).norm() / CaseParam::reference_resolution_divisor;
    Real inlet_buffer_thickness = CaseParam::inlet_buffer_thickness_ratio * global_resolution;

    Real outlet_virtual_layer_thickness = CaseParam::outlet_virtual_layer_thickness_ratio * global_resolution;
    Real outlet_source_layer_thickness = CaseParam::outlet_source_layer_thickness_ratio * global_resolution;
    Real outlet_cleanup_extra_thickness = CaseParam::outlet_cleanup_extra_thickness_ratio * global_resolution;

    // 为出口外侧虚层和清理区额外放大系统边界
    Real extra_open_boundary_margin = outlet_virtual_layer_thickness + outlet_cleanup_extra_thickness + 2.0 * global_resolution;

    Vec3d bbox_min = bbox_min0 - Vec3d::Ones() * extra_open_boundary_margin;
    Vec3d bbox_max = bbox_max0 + Vec3d::Ones() * extra_open_boundary_margin;

    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox0.first + fluid_bbox0.second);
    stl_surface::SurfaceFieldFromSTL inlet_surface(inlet_surface_stl, length_scale, fluid_bulk_reference);
    stl_surface::SurfaceFieldFromSTL outlet_surface(outlet_surface_stl, length_scale, fluid_bulk_reference);

    Real inlet_area = inlet_surface.totalArea();
    if (inlet_area <= TinyReal)
    {
        std::cerr << "[Error] inlet surface total area <= 0." << std::endl;
        return 1;
    }

    Real target_mass_flow_rate = CaseParam::inlet_mass_flow_rate;
    bool use_prescribed_mass_flow_rate = (target_mass_flow_rate > TinyReal);
    if (!use_prescribed_mass_flow_rate)
        target_mass_flow_rate = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;

    Real inlet_mean_normal_speed = target_mass_flow_rate / (CaseParam::rho_f * inlet_area);
    Real c_f = CaseParam::sound_speed_ratio * inlet_mean_normal_speed;

    std::cout << std::fixed << std::setprecision(9)
              << "[InletSurface] surface_area = " << inlet_area << std::endl
              << "[InletControl] mode = " << (use_prescribed_mass_flow_rate ? "prescribed_mass_flow_rate" : "fallback_mean_normal_speed") << std::endl
              << "[InletControl] fallback_mean_normal_speed = " << CaseParam::fallback_mean_normal_speed << std::endl
              << "[InletControl] inlet_mass_flow_rate = " << CaseParam::inlet_mass_flow_rate << std::endl
              << "[InletSurface] target_mass_flow_rate = " << target_mass_flow_rate << std::endl
              << "[InletSurface] mean_normal_speed = " << inlet_mean_normal_speed << std::endl
              << "[InletSurface] inlet_buffer_thickness = " << inlet_buffer_thickness << std::endl
              << "[PressureInit] initial_pressure = " << CaseParam::initial_pressure << std::endl
              << "[VirtualOutlet] outlet_pressure = " << CaseParam::outlet_pressure << std::endl
              << "[VirtualOutlet] source_layer_thickness = " << outlet_source_layer_thickness << std::endl
              << "[VirtualOutlet] virtual_layer_thickness = " << outlet_virtual_layer_thickness << std::endl
              << "[VirtualOutlet] cleanup_extra_thickness = " << outlet_cleanup_extra_thickness << std::endl
              << "[Fluid] sound_speed = " << c_f << std::endl;

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);

    // 预留空间需要比以前更大：现在出口每个声学子步都要重建虚粒子层
    ParticleBuffer<ReserveSizeFactor> particle_buffer(2.5);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(particle_buffer);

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
        get_fluid_advection_time_step_size(fluid_body, inlet_mean_normal_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    SurfaceInwardBufferRegion inlet_buffer_region(inlet_surface, inlet_buffer_thickness);
    SurfaceInwardBufferRegion outlet_source_region(outlet_surface, outlet_source_layer_thickness);
    SurfaceOutwardBufferRegion outlet_virtual_region(outlet_surface, outlet_virtual_layer_thickness);

    LocalSurfaceFlowRateInletVelocityCondition inlet_velocity_condition(
        fluid_body, inlet_buffer_region, inlet_surface, inlet_mean_normal_speed, CaseParam::inlet_ramp_time);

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

    OutletVirtualLayerGenerator outlet_virtual_generator(fluid_body,
                                                         outlet_source_region,
                                                         outlet_virtual_region,
                                                         outlet_surface,
                                                         CaseParam::outlet_pressure,
                                                         CaseParam::rho_f,
                                                         c_f,
                                                         CaseParam::outlet_virtual_occupancy_factor,
                                                         global_resolution);

    OutletVirtualLayerCondition outlet_virtual_condition(fluid_body,
                                                         outlet_virtual_region,
                                                         outlet_surface,
                                                         CaseParam::rho_f,
                                                         c_f,
                                                         CaseParam::outlet_pressure);

    InletVelocityDiagnostic inlet_diagnostic(fluid_body, inlet_buffer_region, inlet_surface);
    UniformInitialPressureField initialize_pressure(fluid_body, CaseParam::rho_f, c_f, CaseParam::initial_pressure);

    // ----------------------------------------------------------
    // 出口外侧清理区：
    // 每个声学子步都删一次，再立即重建新的虚粒子层
    // ----------------------------------------------------------
    Vecd outlet_probe = 0.5 * (outlet_bbox0.first + outlet_bbox0.second);
    Vecd outlet_outward = -outlet_surface.directionToBulk(outlet_probe);
    if (outlet_outward.norm() < TinyReal)
        outlet_outward = Vecd(1.0, 0.0, 0.0);

    int normal_axis = 0;
    Real ax = std::fabs(outlet_outward[0]);
    Real ay = std::fabs(outlet_outward[1]);
    Real az = std::fabs(outlet_outward[2]);
    if (ay > ax && ay >= az)
        normal_axis = 1;
    else if (az > ax && az >= ay)
        normal_axis = 2;

    Real sign_normal = (outlet_outward[normal_axis] >= 0.0) ? 1.0 : -1.0;

    Real cleanup_total_thickness = outlet_virtual_layer_thickness + outlet_cleanup_extra_thickness;

    Vecd outlet_cleanup_center = outlet_probe;
    outlet_cleanup_center[normal_axis] += sign_normal * (0.5 * cleanup_total_thickness + 1.0 * global_resolution);

    Vecd domain_span = bbox_max - bbox_min;
    Vecd outlet_cleanup_halfsize = 0.75 * domain_span;
    outlet_cleanup_halfsize[normal_axis] = 0.5 * cleanup_total_thickness + 1.0 * global_resolution;

    AlignedBoxByCell outlet_cleanup_region(
        fluid_body,
        AlignedBox(normal_axis, Transform(outlet_cleanup_center), outlet_cleanup_halfsize));
    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion> outlet_cleanup_deletion(outlet_cleanup_region);

    // 输出前使用更激进的清理区，尽量只保留物理流体域内的真实粒子
    Real output_cleanup_total_thickness = extra_open_boundary_margin + 2.0 * domain_span[normal_axis];
    Vecd outlet_output_cleanup_center = outlet_probe;
    outlet_output_cleanup_center[normal_axis] += sign_normal * (0.5 * output_cleanup_total_thickness + 0.10 * global_resolution);

    Vecd outlet_output_cleanup_halfsize = 1.20 * domain_span;
    outlet_output_cleanup_halfsize[normal_axis] = 0.5 * output_cleanup_total_thickness;

    AlignedBoxByCell outlet_output_cleanup_region(
        fluid_body,
        AlignedBox(normal_axis, Transform(outlet_output_cleanup_center), outlet_output_cleanup_halfsize));
    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion> outlet_output_cleanup_deletion(outlet_output_cleanup_region);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    initialize_pressure.exec();

    // 初始生成出口虚粒子层
    outlet_virtual_generator.exec();
    outlet_virtual_condition.exec(0.0);

    fluid_body.updateCellLinkedList();
    wall_body.updateCellLinkedList();
    fluid_complex.updateConfiguration();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    BaseParticles &fluid_particles = fluid_body.getBaseParticles();
    Real *pressure_data = fluid_particles.getVariableDataByName<Real>("Pressure");
    Vecd *position_data = fluid_particles.ParticlePositions();

    auto count_particles_in_virtual_region = [&]() -> size_t
    {
        size_t count = 0;
        const size_t total_particles = fluid_particles.TotalRealParticles();
        for (size_t i = 0; i < total_particles; ++i)
        {
            if (outlet_virtual_region.contains(position_data[i]))
                ++count;
        }
        return count;
    };

    auto add_pressure_offset_for_output = [&](Real offset)
    {
        const size_t total_particles = fluid_particles.TotalRealParticles();
        for (size_t i = 0; i < total_particles; ++i)
        {
            pressure_data[i] += offset;
        }
    };

    // 初始输出时也先删除出口虚粒子，避免 0 时刻结果文件中出现虚粒子层
    std::cout << "[OutputDebug] t=0 before_output_cleanup, virtual_count="
              << count_particles_in_virtual_region() << std::endl;

    outlet_output_cleanup_deletion.exec();
    fluid_body.updateCellLinkedList();
    wall_body.updateCellLinkedList();
    fluid_complex.updateConfiguration();

    std::cout << "[OutputDebug] t=0 after_output_cleanup, virtual_count="
              << count_particles_in_virtual_region() << std::endl;

    // 为可视化输出恢复绝对压力基准
    add_pressure_offset_for_output(CaseParam::initial_pressure);
    write_result.writeToFile(0);
    add_pressure_offset_for_output(-CaseParam::initial_pressure);

    outlet_virtual_generator.exec();
    outlet_virtual_condition.exec(0.0);
    fluid_body.updateCellLinkedList();
    wall_body.updateCellLinkedList();
    fluid_complex.updateConfiguration();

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
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);

                // 入口条件
                inlet_velocity_condition.exec(dt);

                // 先对子步内现有出口虚粒子施加固定压力
                outlet_virtual_condition.exec(dt);

                // 每个声学子步都先清掉出口外侧虚粒子和已流出粒子
                outlet_cleanup_deletion.exec();

                // 立即重建新的出口虚粒子层
                outlet_virtual_generator.exec();
                outlet_virtual_condition.exec(0.0);

                // 立刻更新邻域配置，避免下一子步继续用旧邻域
                fluid_body.updateCellLinkedList();
                wall_body.updateCellLinkedList();
                fluid_complex.updateConfiguration();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // 入口补粒子
            inlet_injector.exec();

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::sorting_interval == 0 &&
                number_of_iterations != 0)
            {
                particle_sorting.exec();
            }

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                Real current_inlet_speed = inlet_velocity_condition.currentSpeed();
                Real current_mass_flow_rate = CaseParam::rho_f * inlet_area * current_inlet_speed;

                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;

                std::cout << std::fixed << std::setprecision(9)
                          << "[InletControl] current_speed=" << current_inlet_speed
                          << ", current_mass_flow_rate=" << current_mass_flow_rate
                          << ", target_mass_flow_rate=" << target_mass_flow_rate
                          << std::endl;

                std::cout << "[OutletDebug] virtual_count=" << count_particles_in_virtual_region()
                          << std::endl;

                inlet_diagnostic.printSummary(number_of_iterations, physical_time);
            }

            number_of_iterations++;
        }

        compute_vorticity.exec();

        // 输出前先用更激进的区域删除出口外侧虚粒子层与已流出粒子，
        // 避免它们被当作物理流体写入可视化结果。
        std::cout << "[OutputDebug] t=" << physical_time
                  << " before_output_cleanup, virtual_count="
                  << count_particles_in_virtual_region() << std::endl;

        outlet_output_cleanup_deletion.exec();
        fluid_body.updateCellLinkedList();
        wall_body.updateCellLinkedList();
        fluid_complex.updateConfiguration();

        std::cout << "[OutputDebug] t=" << physical_time
                  << " after_output_cleanup, virtual_count="
                  << count_particles_in_virtual_region() << std::endl;

        // 为可视化输出恢复绝对压力基准
        add_pressure_offset_for_output(CaseParam::initial_pressure);
        write_result.writeToFile();
        add_pressure_offset_for_output(-CaseParam::initial_pressure);

        // 输出完成后立即重建出口虚粒子层，供下一段时间推进使用。
        outlet_virtual_generator.exec();
        outlet_virtual_condition.exec(0.0);
        fluid_body.updateCellLinkedList();
        wall_body.updateCellLinkedList();
        fluid_complex.updateConfiguration();
    }

    return 0;
}
