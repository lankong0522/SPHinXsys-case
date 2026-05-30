#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <cctype>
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
    // ---------- Fluid ----------
    Real rho_f = 5.5;
    Real mu_f = 5e-5;
    Real sound_speed_ratio = 20.0;

    // ---------- Inlet: mass-flow boundary ----------
    Real inlet_mass_flow_rate = 5.0;     // kg/s, or your consistent unit system mass-flow rate
    Real inlet_ramp_time = 2.0;
    Real inlet_pressure_ref = 0.0;       // gauge pressure for newly injected particles
    Real injector_back_shift_factor = 0.35;
    Real injector_occupancy_factor = 0.45;
    Real injector_min_speed_ratio = 0.05;
    Real reserve_size_factor = 0.8;

    // ---------- Outlet: pressure outlet + deletion layer ----------
    Real outlet_pressure = 0.0;          // set equal to initial/reference pressure in current weakly-compressible model
    Real outlet_density_ref = rho_f;
    Real outlet_pressure_relaxation = 0.20;   // 0~1, larger means stronger pressure anchoring to outlet_pressure
    Real outlet_density_relaxation = 0.12;    // 0~1
    Real outlet_tangential_damping = 0.92;    // damp tangential disturbance near outlet
    Real outlet_backflow_damping = 0.10;      // if backflow occurs, keep only a small fraction
    Real outlet_delete_thickness_ratio = 1.5; // thickness = ratio * dp
    Real outlet_delete_offset_ratio = 0.6;    // offset outside physical outlet plane = ratio * dp
    Real outlet_expand_factor = 1.02;         // slight lateral enlargement for delete layer

    // ---------- Time/output ----------
    Real end_time = 0.5;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;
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

namespace stl_geom
{
struct Triangle
{
    Vecd a, b, c;
    Vecd normal;
    Real area;
    Vecd centroid;
};

inline Vecd safeNormalize(const Vecd &v, const Vecd &fallback = Vecd(1.0, 0.0, 0.0))
{
    Real n = v.norm();
    return (n > TinyReal) ? v / n : fallback;
}

inline Real triangleArea(const Vecd &a, const Vecd &b, const Vecd &c)
{
    return 0.5 * ((b - a).cross(c - a)).norm();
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
    Real active_area_;

public:
    SurfaceNormalFieldFromSTL(const std::string &filename, Real scale, const Vecd &reference_point)
        : reference_point_(reference_point), scale_(scale), active_area_(0.0)
    {
        bool ok = loadBinarySTL(filename);
        if (!ok)
            ok = loadAsciiSTL(filename);
        if (!ok || triangles_.empty())
        {
            throw std::runtime_error("Failed to load STL surface normals from: " + filename);
        }
        computeActiveArea();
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

    Real activeArea() const { return active_area_; }

private:
    void computeActiveArea()
    {
        active_area_ = 0.0;
        for (const auto &tri : triangles_)
        {
            Vecd n = tri.normal;
            if (n.dot(reference_point_ - tri.centroid) > 0.0)
                active_area_ += tri.area;
        }
        if (active_area_ <= TinyReal)
        {
            for (const auto &tri : triangles_)
                active_area_ += tri.area;
            active_area_ *= 0.5; // thin-layer closed STL fallback: roughly one active side
        }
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

    void finalizeTriangle(Triangle &tri, const Vecd &input_normal)
    {
        Vecd geom_n = (tri.b - tri.a).cross(tri.c - tri.a);
        tri.normal = safeNormalize(input_normal.norm() > TinyReal ? input_normal : geom_n);
        tri.area = triangleArea(tri.a, tri.b, tri.c);
        tri.centroid = (tri.a + tri.b + tri.c) / 3.0;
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
            finalizeTriangle(tri, input_n);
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
                    finalizeTriangle(tri, current_normal);
                    triangles_.push_back(tri);
                }
                vertices.clear();
            }
        }
        return !triangles_.empty();
    }
};
} // namespace stl_geom

inline Real smoothRamp(Real time, Real end_value, Real ramp_time)
{
    if (ramp_time <= TinyReal)
        return end_value;
    if (time < ramp_time)
        return 0.5 * end_value * (1.0 - cos(Pi * time / ramp_time));
    return end_value;
}

class MassFlowLocalNormalInletCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    stl_geom::SurfaceNormalFieldFromSTL &normal_field_;
    Real mass_flow_rate_;
    Real rho_ref_;
    Real active_area_;
    Real ramp_time_;
    Real current_speed_;
    Real *physical_time_;

public:
    MassFlowLocalNormalInletCondition(BodyPartByCell &body_part,
                                      stl_geom::SurfaceNormalFieldFromSTL &normal_field,
                                      Real mass_flow_rate,
                                      Real rho_ref,
                                      Real active_area,
                                      Real ramp_time)
        : fluid_dynamics::FlowVelocityBuffer(body_part),
          normal_field_(normal_field),
          mass_flow_rate_(mass_flow_rate),
          rho_ref_(rho_ref),
          active_area_(active_area),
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
        Real steady_speed = (rho_ref_ * active_area_ > TinyReal)
                                ? (mass_flow_rate_ / (rho_ref_ * active_area_))
                                : 0.0;
        current_speed_ = smoothRamp(*physical_time_, steady_speed, ramp_time_);
    }
};

class MassFlowThinLayerInjectorByLocalNormal
{
private:
    FluidBody &fluid_body_;
    Shape &fluid_shape_;
    Shape &wall_shape_;
    Shape &inlet_shape_;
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
    Real active_area_;
    Real ramp_time_;
    Real back_shift_factor_;
    Real occupancy_factor_;
    Real min_speed_ratio_;
    Real particle_mass_ref_;
    Real particle_spacing_ref_;
    Real mass_remainder_;
    size_t template_particle_index_;
    size_t rotating_seed_start_;
    Real *physical_time_;

    StdVec<Vecd> seed_positions_;
    StdVec<Vecd> seed_directions_;

public:
    MassFlowThinLayerInjectorByLocalNormal(FluidBody &fluid_body,
                                           Shape &fluid_shape,
                                           Shape &wall_shape,
                                           Shape &inlet_shape,
                                           stl_geom::SurfaceNormalFieldFromSTL &normal_field,
                                           Real mass_flow_rate,
                                           Real rho_ref,
                                           Real p_ref,
                                           Real active_area,
                                           Real ramp_time,
                                           Real back_shift_factor,
                                           Real occupancy_factor,
                                           Real min_speed_ratio,
                                           Real default_dp)
        : fluid_body_(fluid_body),
          fluid_shape_(fluid_shape),
          wall_shape_(wall_shape),
          inlet_shape_(inlet_shape),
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
          active_area_(active_area),
          ramp_time_(ramp_time),
          back_shift_factor_(back_shift_factor),
          occupancy_factor_(occupancy_factor),
          min_speed_ratio_(min_speed_ratio),
          particle_mass_ref_(0.0),
          particle_spacing_ref_(default_dp),
          mass_remainder_(0.0),
          template_particle_index_(0),
          rotating_seed_start_(0),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime"))
    {
        initializeSeedLattice();
    }

    Real targetSpeed() const
    {
        Real steady_speed = (rho_ref_ * active_area_ > TinyReal)
                                ? (mass_flow_rate_ / (rho_ref_ * active_area_))
                                : 0.0;
        return smoothRamp(*physical_time_, steady_speed, ramp_time_);
    }

    void exec(Real Dt)
    {
        const Real speed = targetSpeed();
        const Real steady_speed = (rho_ref_ * active_area_ > TinyReal)
                                      ? (mass_flow_rate_ / (rho_ref_ * active_area_))
                                      : 0.0;
        if (steady_speed <= TinyReal)
            return;
        if (speed < min_speed_ratio_ * steady_speed)
            return;
        if (particle_mass_ref_ <= TinyReal || seed_positions_.empty())
            return;

        Real target_mass = mass_flow_rate_ * Dt + mass_remainder_;
        size_t requested_new_particles = static_cast<size_t>(std::floor(target_mass / particle_mass_ref_));
        mass_remainder_ = target_mass - Real(requested_new_particles) * particle_mass_ref_;
        if (requested_new_particles == 0)
            return;

        const size_t total_now = particles_.TotalRealParticles();
        for (size_t i = 0; i < total_now; ++i)
        {
            if (inlet_shape_.checkContain(pos_[i]))
                vel_[i] = speed * normal_field_.directionToBulk(pos_[i]);
        }

        size_t injected = 0;
        const size_t seed_count = seed_positions_.size();
        const Real occ_radius = occupancy_factor_ * particle_spacing_ref_;

        for (size_t trial = 0; trial < seed_count && injected < requested_new_particles; ++trial)
        {
            size_t sid = (rotating_seed_start_ + trial) % seed_count;
            Vecd local_dir = seed_directions_[sid];
            Vecd candidate = seed_positions_[sid] - back_shift_factor_ * particle_spacing_ref_ * local_dir;

            if (!inlet_shape_.checkContain(candidate))
                continue;
            if (!fluid_shape_.checkContain(candidate))
                continue;
            if (wall_shape_.checkContain(candidate))
                continue;
            if (occupiedByExistingParticle(candidate, occ_radius))
                continue;

            particles_.checkEnoughReserve();
            size_t new_index = particles_.createRealParticleFrom(template_particle_index_);
            pos_[new_index] = candidate;
            vel_[new_index] = speed * local_dir;
            rho_[new_index] = rho_ref_;
            p_[new_index] = p_ref_;
            injected++;
        }

        if (seed_count > 0)
            rotating_seed_start_ = (rotating_seed_start_ + injected + 1) % seed_count;
    }

private:
    void initializeSeedLattice()
    {
        const size_t total_now = particles_.TotalRealParticles();
        Real volume_sum = 0.0;
        size_t count = 0;
        bool template_found = false;

        for (size_t i = 0; i < total_now; ++i)
        {
            if (!inlet_shape_.checkContain(pos_[i]))
                continue;

            if (!template_found)
            {
                template_particle_index_ = i;
                template_found = true;
            }

            seed_positions_.push_back(pos_[i]);
            seed_directions_.push_back(normal_field_.directionToBulk(pos_[i]));
            volume_sum += Vol_[i];
            count++;
        }

        if (!template_found)
            throw std::runtime_error("No initial fluid particles found inside inlet STL thin layer.");

        if (count > 0)
        {
            Real volume_mean = volume_sum / Real(count);
            particle_mass_ref_ = rho_ref_ * volume_mean;
            particle_spacing_ref_ = std::pow(volume_mean, 1.0 / Real(Dimensions));
        }
        else
        {
            particle_mass_ref_ = rho_ref_ * std::pow(particle_spacing_ref_, Real(Dimensions));
        }
    }

    bool occupiedByExistingParticle(const Vecd &candidate, Real tol) const
    {
        const size_t total_now = particles_.TotalRealParticles();
        Real tol2 = tol * tol;
        for (size_t j = 0; j < total_now; ++j)
        {
            if ((pos_[j] - candidate).squaredNorm() < tol2)
                return true;
        }
        return false;
    }
};

class PressureOutletBufferByShape
{
private:
    Shape &outlet_shape_;
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Vecd outlet_axis_;
    Real outlet_pressure_;
    Real outlet_density_ref_;
    Real pressure_relaxation_;
    Real density_relaxation_;
    Real tangential_damping_;
    Real backflow_damping_;

public:
    PressureOutletBufferByShape(FluidBody &fluid_body,
                                Shape &outlet_shape,
                                const Vecd &outlet_axis,
                                Real outlet_pressure,
                                Real outlet_density_ref,
                                Real pressure_relaxation,
                                Real density_relaxation,
                                Real tangential_damping,
                                Real backflow_damping)
        : outlet_shape_(outlet_shape),
          particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          outlet_axis_(stl_geom::safeNormalize(outlet_axis)),
          outlet_pressure_(outlet_pressure),
          outlet_density_ref_(outlet_density_ref),
          pressure_relaxation_(pressure_relaxation),
          density_relaxation_(density_relaxation),
          tangential_damping_(tangential_damping),
          backflow_damping_(backflow_damping)
    {
    }

    void exec()
    {
        const size_t total_now = particles_.TotalRealParticles();
        for (size_t i = 0; i < total_now; ++i)
        {
            if (!outlet_shape_.checkContain(pos_[i]))
                continue;

            p_[i] = (1.0 - pressure_relaxation_) * p_[i] + pressure_relaxation_ * outlet_pressure_;
            rho_[i] = (1.0 - density_relaxation_) * rho_[i] + density_relaxation_ * outlet_density_ref_;

            Real vn = vel_[i].dot(outlet_axis_);
            Vecd vt = vel_[i] - vn * outlet_axis_;
            if (vn < 0.0)
                vn *= backflow_damping_;
            vel_[i] = vn * outlet_axis_ + tangential_damping_ * vt;
        }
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

    // Estimate a characteristic speed from mass-flow rate for timestep evaluation.
    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox.first + fluid_bbox.second);
    stl_geom::SurfaceNormalFieldFromSTL inlet_normal_field(inlet_stl, length_scale, fluid_bulk_reference);
    Real inlet_active_area = inlet_normal_field.activeArea();
    Real estimated_inlet_speed = (CaseParam::rho_f * inlet_active_area > TinyReal)
                                     ? (CaseParam::inlet_mass_flow_rate / (CaseParam::rho_f * inlet_active_area))
                                     : 1.0;
    Real c_f = CaseParam::sound_speed_ratio * estimated_inlet_speed;

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);
    auto inlet_shape = makeShared<StlClosedVolumeShape>("InletBufferShape", inlet_stl, length_scale);
    auto outlet_shape = makeShared<StlClosedVolumeShape>("OutletBufferShape", outlet_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    ParticleBuffer<ReserveSizeFactor> inlet_particle_buffer(CaseParam::reserve_size_factor);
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
        get_fluid_advection_time_step_size(fluid_body, estimated_inlet_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);
    ParticleSorting particle_sorting(fluid_body);

    // Inlet: mass-flow + local normal velocity buffer
    BodyRegionByCell inlet_buffer(fluid_body, inlet_shape);
    SimpleDynamics<MassFlowLocalNormalInletCondition>
        inlet_velocity_condition(inlet_buffer,
                                 inlet_normal_field,
                                 CaseParam::inlet_mass_flow_rate,
                                 CaseParam::rho_f,
                                 inlet_active_area,
                                 CaseParam::inlet_ramp_time);

    MassFlowThinLayerInjectorByLocalNormal inlet_injector(fluid_body,
                                                          *fluid_shape,
                                                          *wall_shape,
                                                          *inlet_shape,
                                                          inlet_normal_field,
                                                          CaseParam::inlet_mass_flow_rate,
                                                          CaseParam::rho_f,
                                                          CaseParam::inlet_pressure_ref,
                                                          inlet_active_area,
                                                          CaseParam::inlet_ramp_time,
                                                          CaseParam::injector_back_shift_factor,
                                                          CaseParam::injector_occupancy_factor,
                                                          CaseParam::injector_min_speed_ratio,
                                                          global_resolution);

    // Outlet: pressure outlet buffer over STL, plus external deletion layer outside outlet plane.
    PressureOutletBufferByShape outlet_buffer_relax(fluid_body,
                                                    *outlet_shape,
                                                    Vecd(1.0, 0.0, 0.0),
                                                    CaseParam::outlet_pressure,
                                                    CaseParam::outlet_density_ref,
                                                    CaseParam::outlet_pressure_relaxation,
                                                    CaseParam::outlet_density_relaxation,
                                                    CaseParam::outlet_tangential_damping,
                                                    CaseParam::outlet_backflow_damping);

    Real outlet_plane_x = 0.5 * (outlet_bbox.first[0] + outlet_bbox.second[0]);
    Real outlet_delete_thickness = CaseParam::outlet_delete_thickness_ratio * global_resolution;
    Real outlet_delete_offset = CaseParam::outlet_delete_offset_ratio * global_resolution;

    Vec3d outlet_delete_center(
        outlet_plane_x + outlet_delete_offset + 0.5 * outlet_delete_thickness,
        0.5 * (outlet_bbox.first[1] + outlet_bbox.second[1]),
        0.5 * (outlet_bbox.first[2] + outlet_bbox.second[2]));

    Vec3d outlet_delete_halfsize(
        0.5 * outlet_delete_thickness,
        0.5 * (outlet_bbox.second[1] - outlet_bbox.first[1]) * CaseParam::outlet_expand_factor,
        0.5 * (outlet_bbox.second[2] - outlet_bbox.first[2]) * CaseParam::outlet_expand_factor);

    AlignedBoxByCell outlet_delete_region(
        fluid_body,
        AlignedBox(xAxis, Transform(outlet_delete_center), outlet_delete_halfsize));

    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion>
        outlet_deletion(outlet_delete_region);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile(0);

    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval && physical_time < CaseParam::end_time)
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
                outlet_buffer_relax.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // Replenish inlet mass according to mdot, then delete particles only in an external layer.
            inlet_injector.exec(Dt);
            outlet_deletion.exec();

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
                          << ", InletArea=" << inlet_active_area
                          << ", Uin=" << estimated_inlet_speed
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
            }

            number_of_iterations++;
        }

        compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
