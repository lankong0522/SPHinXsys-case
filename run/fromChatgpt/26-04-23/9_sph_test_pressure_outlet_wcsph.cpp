#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace SPH;

namespace CaseParam
{
    // ---- fluid ----
    Real rho_ref = 5.5;
    Real inlet_mass_flow_rate = 5.0e-2; // kg/s-equivalent in your nondim/unit system
    Real outlet_pressure = 0.0;         // use gauge pressure compatible with WCSPH EOS
    Real sound_speed_ratio = 20.0;      // c = ratio * u_ref
    Real mu_f = 5e-5;
    Real inlet_ramp_time = 2.0;

    // ---- run control ----
    Real end_time = 0.5;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;
    int sorting_interval = 100;
    int screen_output_interval = 20;

    // ---- STL inlet injector ----
    Real injector_back_shift_factor = 0.45;
    Real injector_occupancy_factor = 0.45;
    int injector_max_new_particles_per_step = 4000;

    // ---- outlet buffer ----
    Real outlet_relaxation_factor = 0.18;     // pressure/density relaxation strength per acoustic sub-step
    Real outlet_reverse_speed_damping = 0.15; // damp reverse flow in outlet buffer

    // ---- outer delete layer ----
    Real outlet_delete_thickness_ratio = 1.5;
    Real outlet_delete_offset_ratio = 0.5;
    Real outlet_expand_factor = 1.02;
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

namespace stl_geom
{
struct Triangle
{
    Vecd a, b, c;
    Vecd normal;
    Real area;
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
    Real total_area_;

public:
    SurfaceNormalFieldFromSTL(const std::string &filename, Real scale, const Vecd &reference_point)
        : reference_point_(reference_point), scale_(scale), total_area_(0.0)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok)
            ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
            throw std::runtime_error("Failed to load STL surface normals from: " + filename);
        computeTotalArea();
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

    Real totalArea() const { return total_area_; }

private:
    void computeTotalArea()
    {
        total_area_ = 0.0;
        for (const auto &tri : triangles_)
            total_area_ += tri.area;
    }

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
            tri.area = 0.5 * geom_n.norm();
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
                    tri.area = 0.5 * geom_n.norm();
                    triangles_.push_back(tri);
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }
};
} // namespace stl_geom

class LocalNormalMassFlowVelocityCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    stl_geom::SurfaceNormalFieldFromSTL &normal_field_;
    Real mass_flow_rate_;
    Real rho_ref_;
    Real inlet_area_;
    Real ramp_time_;
    Real *physical_time_;
    Real current_speed_;

public:
    LocalNormalMassFlowVelocityCondition(BodyPartByCell &body_part,
                                         stl_geom::SurfaceNormalFieldFromSTL &normal_field,
                                         Real mass_flow_rate,
                                         Real rho_ref,
                                         Real inlet_area,
                                         Real ramp_time)
        : fluid_dynamics::FlowVelocityBuffer(body_part),
          normal_field_(normal_field),
          mass_flow_rate_(mass_flow_rate),
          rho_ref_(rho_ref),
          inlet_area_(SMAX(inlet_area, TinyReal)),
          ramp_time_(ramp_time),
          physical_time_(sph_system_->getSystemVariableDataByName<Real>("PhysicalTime")),
          current_speed_(0.0)
    {
    }

    Vecd getTargetVelocity(Vecd &position, Vecd &velocity) override
    {
        Vecd n = normal_field_.directionToBulk(position);
        return current_speed_ * n;
    }

    void setupDynamics(Real dt = 0.0) override
    {
        Real target_speed = mass_flow_rate_ / (rho_ref_ * inlet_area_);
        Real t = *physical_time_;
        current_speed_ = (t < ramp_time_) ? 0.5 * target_speed * (1.0 - cos(Pi * t / ramp_time_)) : target_speed;
    }

    Real currentSpeed() const { return current_speed_; }
};

class OutletPressureRelaxation
{
private:
    BaseParticles &particles_;
    Shape &outlet_shape_;
    Vecd outlet_axis_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real p_out_;
    Real c_ref_;
    Real alpha_;
    Real reverse_damping_;

public:
    OutletPressureRelaxation(FluidBody &fluid_body,
                             Shape &outlet_shape,
                             const Vecd &outlet_axis,
                             Real rho_ref,
                             Real p_out,
                             Real c_ref,
                             Real alpha,
                             Real reverse_damping)
        : particles_(fluid_body.getBaseParticles()),
          outlet_shape_(outlet_shape),
          outlet_axis_(stl_geom::safeNormalize(outlet_axis)),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_ref_(rho_ref),
          p_out_(p_out),
          c_ref_(c_ref),
          alpha_(alpha),
          reverse_damping_(reverse_damping)
    {
    }

    void exec(Real dt)
    {
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            if (!outlet_shape_.checkContain(pos_[i]))
                continue;

            p_[i] = (1.0 - alpha_) * p_[i] + alpha_ * p_out_;
            Real rho_target = rho_ref_ + p_[i] / (c_ref_ * c_ref_);
            rho_[i] = (1.0 - alpha_) * rho_[i] + alpha_ * rho_target;

            Real un = vel_[i].dot(outlet_axis_);
            if (un < 0.0)
            {
                vel_[i] -= (1.0 + reverse_damping_) * un * outlet_axis_;
            }
        }
    }
};

class StlMassFlowInjector
{
private:
    FluidBody &fluid_body_;
    Shape &inlet_shape_;
    Shape &fluid_shape_;
    Shape &wall_shape_;
    BaseParticles &particles_;
    stl_geom::SurfaceNormalFieldFromSTL &normal_field_;

    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *Vol_;

    Real mass_flow_rate_;
    Real rho_ref_;
    Real p_ref_;
    Real inlet_area_;
    Real ramp_time_;
    Real *physical_time_;
    Real back_shift_factor_;
    Real occupancy_factor_;
    int max_new_particles_per_step_;
    Real accumulated_particle_quota_;

public:
    StlMassFlowInjector(FluidBody &fluid_body,
                        Shape &fluid_shape,
                        Shape &wall_shape,
                        Shape &inlet_shape,
                        stl_geom::SurfaceNormalFieldFromSTL &normal_field,
                        Real mass_flow_rate,
                        Real rho_ref,
                        Real p_ref,
                        Real inlet_area,
                        Real ramp_time,
                        Real back_shift_factor,
                        Real occupancy_factor,
                        int max_new_particles_per_step)
        : fluid_body_(fluid_body),
          inlet_shape_(inlet_shape),
          fluid_shape_(fluid_shape),
          wall_shape_(wall_shape),
          particles_(fluid_body.getBaseParticles()),
          normal_field_(normal_field),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          Vol_(particles_.VolumetricMeasures()),
          mass_flow_rate_(mass_flow_rate),
          rho_ref_(rho_ref),
          p_ref_(p_ref),
          inlet_area_(SMAX(inlet_area, TinyReal)),
          ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          back_shift_factor_(back_shift_factor),
          occupancy_factor_(occupancy_factor),
          max_new_particles_per_step_(max_new_particles_per_step),
          accumulated_particle_quota_(0.0)
    {
    }

    Real currentNormalSpeed() const
    {
        Real target_speed = mass_flow_rate_ / (rho_ref_ * inlet_area_);
        Real t = *physical_time_;
        return (t < ramp_time_) ? 0.5 * target_speed * (1.0 - cos(Pi * t / ramp_time_)) : target_speed;
    }

    void exec(Real dt)
    {
        const size_t total_now = particles_.TotalRealParticles();
        if (total_now == 0)
            return;

        Real avg_vol = 0.0;
        for (size_t i = 0; i < total_now; ++i) avg_vol += Vol_[i];
        avg_vol /= Real(total_now);
        Real particle_mass = rho_ref_ * avg_vol;
        if (particle_mass < TinyReal)
            return;

        accumulated_particle_quota_ += mass_flow_rate_ * dt / particle_mass;
        int n_to_add = int(std::floor(accumulated_particle_quota_));
        if (n_to_add <= 0)
            return;
        n_to_add = SMIN(n_to_add, max_new_particles_per_step_);
        accumulated_particle_quota_ -= Real(n_to_add);

        StdVec<size_t> seed_indices;
        StdVec<Vecd> candidate_pos;
        StdVec<Vecd> candidate_vel;
        seed_indices.reserve(n_to_add * 2);
        candidate_pos.reserve(n_to_add * 2);
        candidate_vel.reserve(n_to_add * 2);

        Real speed = currentNormalSpeed();
        for (size_t i = 0; i < total_now; ++i)
        {
            if (!inlet_shape_.checkContain(pos_[i]))
                continue;

            Vecd n = normal_field_.directionToBulk(pos_[i]);
            Vecd target_vel = speed * n;
            Real dp = std::pow(Vol_[i], 1.0 / Real(Dimensions));
            Vecd candidate = pos_[i] - back_shift_factor_ * dp * n;

            if (!inlet_shape_.checkContain(candidate))
                continue;
            if (!fluid_shape_.checkContain(candidate))
                continue;
            if (wall_shape_.checkContain(candidate))
                continue;
            if (occupiedByExistingParticle(candidate, occupancy_factor_ * dp, total_now))
                continue;
            if (occupiedByPendingSpawn(candidate, occupancy_factor_ * dp, candidate_pos))
                continue;

            seed_indices.push_back(i);
            candidate_pos.push_back(candidate);
            candidate_vel.push_back(target_vel);
            if ((int)seed_indices.size() >= n_to_add)
                break;
        }

        int injections = SMIN(n_to_add, int(seed_indices.size()));
        for (int k = 0; k < injections; ++k)
        {
            particles_.checkEnoughReserve();
            size_t seed = seed_indices[k];
            size_t new_index = particles_.createRealParticleFrom(seed);
            pos_[new_index] = candidate_pos[k];
            vel_[new_index] = candidate_vel[k];
            rho_[new_index] = rho_ref_;
            p_[new_index] = p_ref_;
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
    Real u_ref = CaseParam::inlet_mass_flow_rate / (CaseParam::rho_ref * SMAX(global_resolution * global_resolution, TinyReal));
    Real c_f = CaseParam::sound_speed_ratio * u_ref;

    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox.first + fluid_bbox.second);
    stl_geom::SurfaceNormalFieldFromSTL inlet_normal_field(inlet_stl, length_scale, fluid_bulk_reference);
    Real inlet_area = inlet_normal_field.totalArea();

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);
    auto inlet_shape = makeShared<StlClosedVolumeShape>("InletBufferShape", inlet_stl, length_scale);
    auto outlet_shape = makeShared<StlClosedVolumeShape>("OutletBufferShape", outlet_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    // Keep the library's original storage / registered state-variable path.
    // SPHinXsys primarily uses a weakly-compressible formulation for low-Mach compressible flows.
    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(ConstructArgs(CaseParam::rho_ref, c_f), CaseParam::mu_f);
    ParticleBuffer<ReserveSizeFactor> inlet_particle_buffer(0.5);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(inlet_particle_buffer);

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
    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep> get_fluid_advection_time_step_size(fluid_body, u_ref);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep> get_fluid_time_step_size(fluid_body);
    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    BodyRegionByCell inlet_buffer(fluid_body, inlet_shape);
    SimpleDynamics<LocalNormalMassFlowVelocityCondition> inlet_velocity_condition(
        inlet_buffer,
        inlet_normal_field,
        CaseParam::inlet_mass_flow_rate,
        CaseParam::rho_ref,
        inlet_area,
        CaseParam::inlet_ramp_time);

    StlMassFlowInjector inlet_injector(fluid_body,
                                       *fluid_shape,
                                       *wall_shape,
                                       *inlet_shape,
                                       inlet_normal_field,
                                       CaseParam::inlet_mass_flow_rate,
                                       CaseParam::rho_ref,
                                       CaseParam::outlet_pressure,
                                       inlet_area,
                                       CaseParam::inlet_ramp_time,
                                       CaseParam::injector_back_shift_factor,
                                       CaseParam::injector_occupancy_factor,
                                       CaseParam::injector_max_new_particles_per_step);

    OutletPressureRelaxation outlet_pressure_relaxation(fluid_body,
                                                        *outlet_shape,
                                                        Vecd(1.0, 0.0, 0.0),
                                                        CaseParam::rho_ref,
                                                        CaseParam::outlet_pressure,
                                                        c_f,
                                                        CaseParam::outlet_relaxation_factor,
                                                        CaseParam::outlet_reverse_speed_damping);

    Real outlet_plane_x = 0.5 * (outlet_bbox.first[0] + outlet_bbox.second[0]);
    Real outlet_delete_thickness = CaseParam::outlet_delete_thickness_ratio * global_resolution;
    Real outlet_delete_offset = CaseParam::outlet_delete_offset_ratio * global_resolution;

    Vec3d outlet_center(
        outlet_plane_x + outlet_delete_offset + 0.5 * outlet_delete_thickness,
        0.5 * (outlet_bbox.first[1] + outlet_bbox.second[1]),
        0.5 * (outlet_bbox.first[2] + outlet_bbox.second[2]));

    Vec3d outlet_halfsize(
        0.5 * outlet_delete_thickness,
        0.5 * (outlet_bbox.second[1] - outlet_bbox.first[1]) * CaseParam::outlet_expand_factor,
        0.5 * (outlet_bbox.second[2] - outlet_bbox.first[2]) * CaseParam::outlet_expand_factor);

    AlignedBoxByCell outlet_delete_region(fluid_body, AlignedBox(xAxis, Transform(outlet_center), outlet_halfsize));
    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion> outlet_deletion(outlet_delete_region);

    // Restore the original storage style: do not manually override the fields to write.
    // BodyStatesRecordingToVtp will write the registered body states as in the original path.
    BodyStatesRecordingToVtp write_result(system);

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t iteration = 0;
    write_result.writeToFile(0);

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = SMIN(dt_to_output, dt_to_end);

            update_density_by_summation.exec();
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real Dt = SMIN(get_fluid_advection_time_step_size.exec(), Dt_limit);
            Real relaxation_time = 0.0;
            size_t inner_ite = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);
                inlet_velocity_condition.exec(dt);
                outlet_pressure_relaxation.exec(dt);

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                ++inner_ite;
            }

            inlet_injector.exec(Dt);
            outlet_deletion.exec();

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (iteration % CaseParam::sorting_interval == 0 && iteration != 0)
                particle_sorting.exec();

            if (iteration % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << iteration
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
            }
            ++iteration;
        }

        compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
