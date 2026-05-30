#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <stdexcept>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace SPH;

namespace CaseParam
{
    Real rho_f = 5.5;
    Real inlet_speed = 100.0;
    Real sound_speed_ratio = 20.0;
    Real mu_f = 5e-5;
    Real inlet_ramp_time = 2.0;

    Real end_time = 3;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;

    // 分辨率设置
    Real fluid_smoothing_length_ratio = 1.3;
    Real fluid_particle_spacing_ratio = 1.0;
    Real solid_smoothing_length_ratio = 1.3;
    Real solid_particle_spacing_ratio = 0.5; // 固体粒子间距 = 0.5 * 流体粒子间距

    // 入口局部法线定向参数
    Real normal_probe_eps_ratio = 0.50;

    // 入口补粒子参数
    Real injector_back_shift_factor = 1.0;
    Real injector_occupancy_factor = 0.45;
    Real injector_min_speed_ratio = 0.10;
    Real injector_wall_clearance_factor = 0.85; // 新粒子距固壁最小距离 = factor * dp
    int injector_max_passes = 3;

    // 出口压力缓冲区参数
    Real outlet_pressure = 0.0;                // 表压出口
    Real outlet_velocity_relaxation = 0.65;    // 速度向内域外推值松弛
    Real outlet_sample_offset_ratio = 1.0;     // 沿指向流体内部法向取样偏移
    Real outlet_sampling_radius_ratio = 2.5;   // 出口速度外推采样半径
    Real outlet_min_outward_speed = 0.0;       // 防回流最低外向法向速度

    // 出口删除区设置：在压力缓冲层外侧再留一小段删除区
    Real outlet_expand_factor = 1.05;
    Real outlet_delete_thickness_ratio = 1.5;
    Real outlet_delete_offset_ratio = 1.0;

    int sorting_interval = 100;
    int screen_output_interval = 20;
}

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

namespace stl_normals
{
struct Triangle
{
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

class SurfaceNormalFieldFromSTL
{
private:
    StdVec<Triangle> triangles_;
    Vecd reference_point_;
    Real scale_;

public:
    SurfaceNormalFieldFromSTL(const std::string &filename, Real scale, const Vecd &reference_point)
        : reference_point_(reference_point), scale_(scale)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok)
            ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
        {
            throw std::runtime_error("Failed to load inlet STL surface normals from: " + filename);
        }
    }

    Vecd directionToBulk(const Vecd &position) const
    {
        size_t tri_id = 0;
        Vecd nearest = Vecd::Zero();
        Real d2_min = std::numeric_limits<Real>::max();
        nearestTriangle(position, tri_id, nearest, d2_min);

        Vecd n = triangles_[tri_id].normal;
        if (n.dot(reference_point_ - position) < 0.0)
            n = -n;
        return safeNormalize(n);
    }

    Real nearestDistance(const Vecd &position) const
    {
        size_t tri_id = 0;
        Vecd nearest = Vecd::Zero();
        Real d2_min = std::numeric_limits<Real>::max();
        nearestTriangle(position, tri_id, nearest, d2_min);
        return std::sqrt(std::max(d2_min, Real(0)));
    }

    Vecd nearestPoint(const Vecd &position) const
    {
        size_t tri_id = 0;
        Vecd nearest = Vecd::Zero();
        Real d2_min = std::numeric_limits<Real>::max();
        nearestTriangle(position, tri_id, nearest, d2_min);
        return nearest;
    }

private:
    void nearestTriangle(const Vecd &position, size_t &best_id, Vecd &best_point, Real &best_d2) const
    {
        best_id = 0;
        best_d2 = std::numeric_limits<Real>::max();
        best_point = Vecd::Zero();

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
} // namespace stl_normals

class LocalNormalInletVelocityCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;
    Real target_speed_, ramp_time_, current_speed_;
    Real *physical_time_;

public:
    LocalNormalInletVelocityCondition(BodyPartByCell &body_part,
                                      stl_normals::SurfaceNormalFieldFromSTL &normal_field,
                                      Real inlet_speed,
                                      Real ramp_time)
        : fluid_dynamics::FlowVelocityBuffer(body_part),
          normal_field_(normal_field),
          target_speed_(inlet_speed),
          ramp_time_(ramp_time),
          current_speed_(0.0),
          physical_time_(sph_system_->getSystemVariableDataByName<Real>("PhysicalTime"))
    {
    }

    Vecd getTargetVelocity(Vecd &position, Vecd &velocity) override
    {
        Vecd local_dir = normal_field_.directionToBulk(position);
        return current_speed_ * local_dir;
    }

    void setupDynamics(Real dt = 0.0) override
    {
        Real t = *physical_time_;
        current_speed_ = (t < ramp_time_)
                             ? 0.5 * target_speed_ * (1.0 - cos(Pi * t / ramp_time_))
                             : target_speed_;
    }
};

class StlThinLayerInjectorByLocalNormal
{
private:
    FluidBody &fluid_body_;
    Shape &inlet_shape_;
    BaseParticles &particles_;
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;
    stl_normals::SurfaceNormalFieldFromSTL *wall_distance_field_;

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
    Real wall_clearance_factor_;

public:
    StlThinLayerInjectorByLocalNormal(FluidBody &fluid_body,
                                      Shape &inlet_shape,
                                      stl_normals::SurfaceNormalFieldFromSTL &normal_field,
                                      Real inlet_speed,
                                      Real ramp_time,
                                      Real back_shift_factor,
                                      Real occupancy_factor,
                                      Real min_speed_ratio,
                                      Real ref_rho,
                                      Real ref_p,
                                      int max_passes,
                                      stl_normals::SurfaceNormalFieldFromSTL *wall_distance_field,
                                      Real wall_clearance_factor)
        : fluid_body_(fluid_body),
          inlet_shape_(inlet_shape),
          particles_(fluid_body.getBaseParticles()),
          normal_field_(normal_field),
          wall_distance_field_(wall_distance_field),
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
          max_passes_(max_passes),
          wall_clearance_factor_(wall_clearance_factor)
    {
        const size_t initial_total = particles_.TotalRealParticles();
        for (size_t i = 0; i < initial_total; ++i)
        {
            if (inlet_shape_.checkContain(pos_[i]))
                ++target_inlet_particles_;
        }
    }

    Real currentSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_)
                   ? 0.5 * target_speed_ * (1.0 - cos(Pi * t / ramp_time_))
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
            {
                if (inlet_shape_.checkContain(pos_[i]))
                    ++current_inlet_particles;
            }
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
                if (!inlet_shape_.checkContain(pos_[i]))
                    continue;

                Vecd local_dir = normal_field_.directionToBulk(pos_[i]);
                Vecd target_vel = speed * local_dir;
                vel_[i] = target_vel;

                Real dp = std::pow(Vol_[i], 1.0 / Real(Dimensions));
                Vecd candidate = pos_[i] - local_dir * (back_shift_factor_ * dp);

                if (!inlet_shape_.checkContain(candidate))
                    continue;
                if (occupiedByExistingParticle(candidate, occupancy_factor_ * dp, total_now))
                    continue;
                if (occupiedByPendingSpawn(candidate, occupancy_factor_ * dp, spawn_positions))
                    continue;
                if (wall_distance_field_ && wall_distance_field_->nearestDistance(candidate) < wall_clearance_factor_ * dp)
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
        {
            if ((pos_[j] - candidate).squaredNorm() < tol2)
                return true;
        }
        return false;
    }

    bool occupiedByPendingSpawn(const Vecd &candidate, Real tol, const StdVec<Vecd> &pending_positions) const
    {
        Real tol2 = tol * tol;
        for (const auto &x : pending_positions)
        {
            if ((x - candidate).squaredNorm() < tol2)
                return true;
        }
        return false;
    }
};


class OutletPressureCondition
{
private:
    BaseParticles &particles_;
    Shape &outlet_shape_;
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *Vol_;

    Real ref_rho_;
    Real sound_speed_;
    Real target_pressure_;
    Real velocity_relaxation_;
    Real sample_offset_ratio_;
    Real sampling_radius_ratio_;
    Real min_outward_speed_;

public:
    OutletPressureCondition(FluidBody &fluid_body,
                            Shape &outlet_shape,
                            stl_normals::SurfaceNormalFieldFromSTL &normal_field,
                            Real ref_rho,
                            Real sound_speed,
                            Real target_pressure,
                            Real velocity_relaxation,
                            Real sample_offset_ratio,
                            Real sampling_radius_ratio,
                            Real min_outward_speed)
        : particles_(fluid_body.getBaseParticles()),
          outlet_shape_(outlet_shape),
          normal_field_(normal_field),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          Vol_(particles_.VolumetricMeasures()),
          ref_rho_(ref_rho),
          sound_speed_(sound_speed),
          target_pressure_(target_pressure),
          velocity_relaxation_(velocity_relaxation),
          sample_offset_ratio_(sample_offset_ratio),
          sampling_radius_ratio_(sampling_radius_ratio),
          min_outward_speed_(min_outward_speed)
    {
    }

    void exec()
    {
        const size_t total = particles_.TotalRealParticles();
        const Real rho_target = std::max(ref_rho_ + target_pressure_ / (sound_speed_ * sound_speed_), Real(0.2) * ref_rho_);

        for (size_t i = 0; i < total; ++i)
        {
            if (!outlet_shape_.checkContain(pos_[i]))
                continue;

            Real dp = std::pow(Vol_[i], 1.0 / Real(Dimensions));
            Vecd n_in = normal_field_.directionToBulk(pos_[i]);
            Vecd n_out = -n_in;
            Vecd v_sample = sampleInteriorVelocity(i, total, n_in, dp);
            Vecd v_target = enforceNonNegativeOutflow(v_sample, n_out);

            vel_[i] = (1.0 - velocity_relaxation_) * vel_[i] + velocity_relaxation_ * v_target;
            p_[i] = target_pressure_;
            rho_[i] = rho_target;
        }
    }

private:
    Vecd sampleInteriorVelocity(size_t i, size_t total, const Vecd &n_in, Real dp) const
    {
        Vecd sample_center = pos_[i] + n_in * (sample_offset_ratio_ * dp);
        Real radius = sampling_radius_ratio_ * dp;
        Real r2 = radius * radius;

        Vecd weighted_velocity = Vecd::Zero();
        Real weight_sum = 0.0;

        for (size_t j = 0; j < total; ++j)
        {
            if (j == i)
                continue;
            if (outlet_shape_.checkContain(pos_[j]))
                continue;

            Vecd dx = pos_[j] - sample_center;
            Real d2 = dx.squaredNorm();
            if (d2 > r2)
                continue;

            Real w = 1.0 / (std::sqrt(d2) + 0.2 * dp);
            weighted_velocity += w * vel_[j];
            weight_sum += w;
        }

        if (weight_sum > TinyReal)
            return weighted_velocity / weight_sum;
        return vel_[i];
    }

    Vecd enforceNonNegativeOutflow(const Vecd &v, const Vecd &n_out) const
    {
        Real vn = v.dot(n_out);
        vn = std::max(vn, min_outward_speed_);
        Vecd vt = v - v.dot(n_out) * n_out;
        return vt + vn * n_out;
    }
};


class InletVelocityDiagnostic
{
private:
    BaseParticles &particles_;
    Shape &inlet_shape_;
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;
    Vecd *pos_;
    Vecd *vel_;

public:
    InletVelocityDiagnostic(FluidBody &fluid_body,
                            Shape &inlet_shape,
                            stl_normals::SurfaceNormalFieldFromSTL &normal_field)
        : particles_(fluid_body.getBaseParticles()),
          inlet_shape_(inlet_shape),
          normal_field_(normal_field),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity"))
    {
    }

    void printSummary(size_t iteration, Real physical_time) const
    {
        const size_t total = particles_.TotalRealParticles();
        size_t count = 0;
        Real mean_speed = 0.0;
        Real mean_normal_speed = 0.0;
        Vecd mean_velocity = Vecd::Zero();
        Vecd mean_direction = Vecd::Zero();

        for (size_t i = 0; i < total; ++i)
        {
            if (!inlet_shape_.checkContain(pos_[i]))
                continue;
            Vecd v = vel_[i];
            Real speed = v.norm();
            Vecd n = normal_field_.directionToBulk(pos_[i]);
            mean_speed += speed;
            mean_normal_speed += v.dot(n);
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
    const std::string inlet_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> wall_mesh = SurfaceMesh<Kernel, Index>::loadSTL(wall_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_stl);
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
    Real c_f = CaseParam::sound_speed_ratio * CaseParam::inlet_speed;

    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox.first + fluid_bbox.second);
    stl_normals::SurfaceNormalFieldFromSTL inlet_normal_field(inlet_stl, length_scale, fluid_bulk_reference);
    stl_normals::SurfaceNormalFieldFromSTL outlet_normal_field(outlet_stl, length_scale, fluid_bulk_reference);
    stl_normals::SurfaceNormalFieldFromSTL wall_distance_field(wall_stl, length_scale, fluid_bulk_reference);

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);
    auto inlet_shape = makeShared<StlClosedVolumeShape>("InletBufferShape", inlet_stl, length_scale);
    auto outlet_shape = makeShared<StlClosedVolumeShape>("OutletBufferShape", outlet_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineAdaptation<SPHAdaptation>(CaseParam::fluid_smoothing_length_ratio,
                                               CaseParam::fluid_particle_spacing_ratio);
    wall_body.defineAdaptation<SPHAdaptation>(CaseParam::solid_smoothing_length_ratio,
                                              CaseParam::solid_particle_spacing_ratio);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    ParticleBuffer<ReserveSizeFactor> inlet_particle_buffer(0.5);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(inlet_particle_buffer);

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
        get_fluid_advection_time_step_size(fluid_body, CaseParam::inlet_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    // 入口薄层 STL：仍作为局部区域；速度方向改为局部法线方向
    BodyRegionByCell inlet_buffer(fluid_body, inlet_shape);
    SimpleDynamics<LocalNormalInletVelocityCondition>
        inlet_velocity_condition(inlet_buffer,
                                 inlet_normal_field,
                                 CaseParam::inlet_speed,
                                 CaseParam::inlet_ramp_time);

    // 自定义 STL 薄层注入：使用最近三角面局部法线，并自动朝流体主体参考点定向
    StlThinLayerInjectorByLocalNormal inlet_injector(fluid_body,
                                                     *inlet_shape,
                                                     inlet_normal_field,
                                                     CaseParam::inlet_speed,
                                                     CaseParam::inlet_ramp_time,
                                                     CaseParam::injector_back_shift_factor,
                                                     CaseParam::injector_occupancy_factor,
                                                     CaseParam::injector_min_speed_ratio,
                                                     CaseParam::rho_f,
                                                     0.0,
                                                     CaseParam::injector_max_passes,
                                                     &wall_distance_field,
                                                     CaseParam::injector_wall_clearance_factor);

    OutletPressureCondition outlet_pressure_condition(fluid_body,
                                                      *outlet_shape,
                                                      outlet_normal_field,
                                                      CaseParam::rho_f,
                                                      c_f,
                                                      CaseParam::outlet_pressure,
                                                      CaseParam::outlet_velocity_relaxation,
                                                      CaseParam::outlet_sample_offset_ratio,
                                                      CaseParam::outlet_sampling_radius_ratio,
                                                      CaseParam::outlet_min_outward_speed);

    InletVelocityDiagnostic inlet_diagnostic(fluid_body, *inlet_shape, inlet_normal_field);

    // 出口采用“压力缓冲层 + 外侧删除区”。
    // 删除区仍采用 AlignedBox，但不再占据出口薄层本身，而是放到其外侧。
    Vec3d outlet_extent = outlet_bbox.second - outlet_bbox.first;
    int outlet_axis = 0;
    if (outlet_extent[1] < outlet_extent[outlet_axis])
        outlet_axis = 1;
    if (outlet_extent[2] < outlet_extent[outlet_axis])
        outlet_axis = 2;

    Vec3d outlet_center_geom = 0.5 * (outlet_bbox.first + outlet_bbox.second);
    int outlet_sign = ((outlet_center_geom[outlet_axis] - fluid_bulk_reference[outlet_axis]) >= 0.0) ? 1 : -1;

    Real outlet_plane = 0.5 * (outlet_bbox.first[outlet_axis] + outlet_bbox.second[outlet_axis]);
    Real outlet_delete_thickness = CaseParam::outlet_delete_thickness_ratio * global_resolution;
    Real outlet_delete_offset = CaseParam::outlet_delete_offset_ratio * global_resolution;

    Vec3d outlet_center = outlet_center_geom;
    outlet_center[outlet_axis] = outlet_plane + outlet_sign * (outlet_delete_offset + 0.5 * outlet_delete_thickness);

    Vec3d outlet_halfsize(
        0.5 * (outlet_bbox.second[0] - outlet_bbox.first[0]) * CaseParam::outlet_expand_factor,
        0.5 * (outlet_bbox.second[1] - outlet_bbox.first[1]) * CaseParam::outlet_expand_factor,
        0.5 * (outlet_bbox.second[2] - outlet_bbox.first[2]) * CaseParam::outlet_expand_factor);
    outlet_halfsize[outlet_axis] = 0.5 * outlet_delete_thickness;

    int aligned_axis = (outlet_axis == 0) ? xAxis : ((outlet_axis == 1) ? yAxis : zAxis);
    AlignedBoxByCell outlet_region(
        fluid_body,
        AlignedBox(aligned_axis, Transform(outlet_center), outlet_halfsize));

    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion>
        outlet_deletion(outlet_region);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    // Velocity 本身就是速度矢量输出，包含大小和方向。
    // 在 ParaView 中：
    // 1) 用 Glyph 选择 Velocity 可直接看方向；
    // 2) 用 Calculator 输入 mag(Velocity) 可直接看速度大小。
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();
    outlet_pressure_condition.exec();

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
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);
                inlet_velocity_condition.exec(dt);
                outlet_pressure_condition.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // 外层步末：先按局部法线补入口，再删出口，再更新邻域
            inlet_injector.exec();
            outlet_pressure_condition.exec();
            outlet_deletion.exec();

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
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
                inlet_diagnostic.printSummary(number_of_iterations, physical_time);
            }

            number_of_iterations++;
        }

        compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
