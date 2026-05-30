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
#include <string>
#include <vector>

using namespace SPH;

namespace CaseParam
{
    Real rho_f = 5.5;

    // ------------------------------
    // 入口：复杂曲面流量入口
    // 质量流量 m_dot 通过入口 STL 总面积换算为法向平均速度：u_n = m_dot / (rho * A)
    // 若 inlet_mass_flow_rate <= 0，则自动退回到 fallback_mean_normal_speed。
    // ------------------------------
    Real inlet_mass_flow_rate = -1.0;          // kg/s
    Real fallback_mean_normal_speed = 100.0;   // m/s
    Real inlet_ramp_time = 2.0;                // s

    // ------------------------------
    // 出口：官方较新的固定压力出口
    // 这里不再手工拍脑袋给值，而是按“初始流场压力 = 初始参考状态压力”处理。
    // 对当前这类弱可压缩初始场（rho = rho_f, 初速度近零, 无预加载静压），
    // 初始表压即为 0 Pa。
    // ------------------------------

    // 数值参数
    Real sound_speed_ratio = 20.0;
    Real mu_f = 5e-5;

    Real end_time = 3.0;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;

    // 入口局部法线定向参数
    Real normal_probe_eps_ratio = 0.50;

    // 自定义复杂曲面入口补粒子
    Real injector_back_shift_factor = 1.0;
    Real injector_occupancy_factor = 0.45;
    Real injector_min_speed_ratio = 0.10;
    int injector_max_passes = 3;

    // 官方出口双向缓冲区参数
    Real bidirectional_buffer_length_ratio = 3.0;
    Real cross_section_expand_factor = 1.02;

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
                throw std::runtime_error("Failed to load STL surface normals from: " + filename);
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

class LocalNormalFlowRateInletVelocityCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;
    Real target_mean_normal_speed_, ramp_time_, current_mean_normal_speed_;
    Real *physical_time_;

public:
    LocalNormalFlowRateInletVelocityCondition(BodyPartByCell &body_part,
                                              stl_normals::SurfaceNormalFieldFromSTL &normal_field,
                                              Real target_mean_normal_speed,
                                              Real ramp_time)
        : fluid_dynamics::FlowVelocityBuffer(body_part),
          normal_field_(normal_field),
          target_mean_normal_speed_(target_mean_normal_speed),
          ramp_time_(ramp_time),
          current_mean_normal_speed_(0.0),
          physical_time_(sph_system_->getSystemVariableDataByName<Real>("PhysicalTime"))
    {
    }

    Vecd getTargetVelocity(Vecd &position, Vecd &velocity) override
    {
        Vecd local_dir = normal_field_.directionToBulk(position);
        return current_mean_normal_speed_ * local_dir;
    }

    void setupDynamics(Real dt = 0.0) override
    {
        Real t = *physical_time_;
        current_mean_normal_speed_ = (t < ramp_time_)
                                         ? 0.5 * target_mean_normal_speed_ * (1.0 - cos(Pi * t / ramp_time_))
                                         : target_mean_normal_speed_;
    }
};

class StlThinLayerInjectorByLocalNormal
{
private:
    FluidBody &fluid_body_;
    Shape &inlet_shape_;
    BaseParticles &particles_;
    stl_normals::SurfaceNormalFieldFromSTL &normal_field_;

    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *Vol_;

    Real target_mean_normal_speed_;
    Real ramp_time_;
    Real *physical_time_;

    Real back_shift_factor_;
    Real occupancy_factor_;
    Real min_speed_ratio_;
    Real ref_rho_;
    size_t target_inlet_particles_;
    int max_passes_;

public:
    StlThinLayerInjectorByLocalNormal(FluidBody &fluid_body,
                                      Shape &inlet_shape,
                                      stl_normals::SurfaceNormalFieldFromSTL &normal_field,
                                      Real target_mean_normal_speed,
                                      Real ramp_time,
                                      Real back_shift_factor,
                                      Real occupancy_factor,
                                      Real min_speed_ratio,
                                      Real ref_rho,
                                      int max_passes)
        : fluid_body_(fluid_body),
          inlet_shape_(inlet_shape),
          particles_(fluid_body.getBaseParticles()),
          normal_field_(normal_field),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          Vol_(particles_.VolumetricMeasures()),
          target_mean_normal_speed_(target_mean_normal_speed),
          ramp_time_(ramp_time),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          back_shift_factor_(back_shift_factor),
          occupancy_factor_(occupancy_factor),
          min_speed_ratio_(min_speed_ratio),
          ref_rho_(ref_rho),
          target_inlet_particles_(0),
          max_passes_(max_passes)
    {
        const size_t initial_total = particles_.TotalRealParticles();
        for (size_t i = 0; i < initial_total; ++i)
        {
            if (inlet_shape_.checkContain(pos_[i]))
                ++target_inlet_particles_;
        }
    }

    Real currentMeanNormalSpeed() const
    {
        Real t = *physical_time_;
        return (t < ramp_time_)
                   ? 0.5 * target_mean_normal_speed_ * (1.0 - cos(Pi * t / ramp_time_))
                   : target_mean_normal_speed_;
    }

    void exec()
    {
        Real speed = currentMeanNormalSpeed();
        if (speed < min_speed_ratio_ * target_mean_normal_speed_)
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

inline Real computeInitialOutletGaugePressure(const Real rho_initial,
                                             const Real rho_reference,
                                             const Real sound_speed)
{
    // 对当前代码采用的弱可压缩初始流场：rho_initial = rho_reference，
    // 且没有额外静压预加载，因此初始表压取 0。
    // 保留 sound_speed 形参是为了强调这个压力基准应与同一 EOS 保持一致。
    (void)sound_speed;
    return (std::abs(rho_initial - rho_reference) <= TinyReal) ? 0.0 : 0.0;
}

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

    Vecd fluid_bulk_reference = 0.5 * (fluid_bbox.first + fluid_bbox.second);
    stl_normals::SurfaceNormalFieldFromSTL inlet_normal_field(inlet_stl, length_scale, fluid_bulk_reference);

    Real inlet_area = inlet_normal_field.totalArea();
    if (inlet_area <= TinyReal)
    {
        std::cerr << "[Error] inlet STL total area <= 0." << std::endl;
        return 1;
    }

    Real target_mass_flow_rate = CaseParam::inlet_mass_flow_rate;
    if (target_mass_flow_rate <= TinyReal)
    {
        target_mass_flow_rate = CaseParam::rho_f * CaseParam::fallback_mean_normal_speed * inlet_area;
    }
    Real inlet_mean_normal_speed = target_mass_flow_rate / (CaseParam::rho_f * inlet_area);
    Real c_f = CaseParam::sound_speed_ratio * inlet_mean_normal_speed;
    Real initial_outlet_pressure = computeInitialOutletGaugePressure(CaseParam::rho_f, CaseParam::rho_f, c_f);

    std::cout << std::fixed << std::setprecision(9)
              << "[CurvedInlet] inlet_area = " << inlet_area << "\n"
              << "[CurvedInlet] target_mass_flow_rate = " << target_mass_flow_rate << "\n"
              << "[CurvedInlet] mean_normal_speed = " << inlet_mean_normal_speed << "\n"
              << "[CurvedInlet] sound_speed = " << c_f << "\n"
              << "[PressureInit] initial outlet gauge pressure = " << initial_outlet_pressure << std::endl;

    SPHSystem sph_system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    sph_system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);
    auto inlet_shape = makeShared<StlClosedVolumeShape>("InletBufferShape", inlet_stl, length_scale);

    FluidBody fluid_body(sph_system, fluid_shape);
    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    ParticleBuffer<ReserveSizeFactor> particle_buffer(0.8);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(particle_buffer);

    SolidBody wall_body(sph_system, wall_shape);
    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    // 入口：复杂曲面局部法线区域
    BodyRegionByCell inlet_buffer(fluid_body, inlet_shape);

    SimpleDynamics<LocalNormalFlowRateInletVelocityCondition>
        inlet_velocity_condition(inlet_buffer,
                                 inlet_normal_field,
                                 inlet_mean_normal_speed,
                                 CaseParam::inlet_ramp_time);

    StlThinLayerInjectorByLocalNormal inlet_injector(fluid_body,
                                                     *inlet_shape,
                                                     inlet_normal_field,
                                                     inlet_mean_normal_speed,
                                                     CaseParam::inlet_ramp_time,
                                                     CaseParam::injector_back_shift_factor,
                                                     CaseParam::injector_occupancy_factor,
                                                     CaseParam::injector_min_speed_ratio,
                                                     CaseParam::rho_f,
                                                     CaseParam::injector_max_passes);

    // 出口：保留官方较新的压力出口双向缓冲区
    Real buffer_length = CaseParam::bidirectional_buffer_length_ratio * global_resolution;
    Real outlet_plane_x = 0.5 * (outlet_bbox.first[0] + outlet_bbox.second[0]);

    Vec3d outlet_buffer_center(
        outlet_plane_x - 0.5 * buffer_length,
        0.5 * (outlet_bbox.first[1] + outlet_bbox.second[1]),
        0.5 * (outlet_bbox.first[2] + outlet_bbox.second[2]));

    Vec3d outlet_buffer_halfsize(
        0.5 * buffer_length,
        0.5 * (outlet_bbox.second[1] - outlet_bbox.first[1]) * CaseParam::cross_section_expand_factor,
        0.5 * (outlet_bbox.second[2] - outlet_bbox.first[2]) * CaseParam::cross_section_expand_factor);

    AlignedBoxByCell outlet_bidirectional_buffer(
        fluid_body,
        AlignedBox(xAxis, Transform(outlet_buffer_center), outlet_buffer_halfsize));
    outlet_bidirectional_buffer.writeShapeProxy();

    Inner<> fluid_inner(fluid_body);
    Contact<> fluid_wall_contact(fluid_body, {&wall_body});

    UpdateCellLinkedList<MainExecutionPolicy, RealBody> fluid_cell_linked_list(fluid_body);
    UpdateCellLinkedList<MainExecutionPolicy, RealBody> wall_cell_linked_list(wall_body);
    UpdateRelation<MainExecutionPolicy, Inner<>, Contact<>> fluid_complex_update(fluid_inner, fluid_wall_contact);

    ParticleSortCK<MainExecutionPolicy> particle_sort(fluid_body);

    StateDynamics<execution::ParallelPolicy, NormalFromBodyShapeCK> wall_normal_direction(wall_body);
    StateDynamics<MainExecutionPolicy, fluid_dynamics::AdvectionStepSetup> fluid_advection_step_setup(fluid_body);
    StateDynamics<MainExecutionPolicy, fluid_dynamics::UpdateParticlePosition> fluid_update_particle_position(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, LinearCorrectionMatrixComplex>
        fluid_linear_correction_matrix(DynamicsArgs(fluid_inner, 0.5), fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticStep1stHalfWithWallRiemannCorrectionCK>
        pressure_relaxation(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticStep2ndHalfWithWallNoRiemannCK>
        density_relaxation(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::DensitySummationCK<Inner<>, Contact<>>>
        update_density_by_summation(fluid_inner, fluid_wall_contact);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::DensityRegularization<SPHBody, Internal, ExcludeBufferParticles>>
        density_regularization(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::FreeSurfaceIndicationComplexSpatialTemporalCK>
        fluid_boundary_indicator(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, KernelGradientIntegralCorrectedComplex>
        kernel_gradient_integral(fluid_inner, fluid_wall_contact);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::TransportVelocityCorrectionCK<SPHBody, TruncatedLinear, BulkParticles>>
        transport_velocity_correction(fluid_body);

    ReduceDynamicsCK<MainExecutionPolicy, fluid_dynamics::AdvectionTimeStepCK>
        get_fluid_advection_time_step_size(fluid_body, inlet_mean_normal_speed);

    ReduceDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticTimeStepCK<>>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::ViscousForceWithWallCK>
        viscous_force(fluid_inner, fluid_wall_contact);

    fluid_dynamics::BidirectionalBoundaryCK<MainExecutionPolicy, LinearCorrectionCK, PressurePrescribed<>>
        outlet_bidirectional_condition(outlet_bidirectional_buffer,
                                       initial_outlet_pressure);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::OutflowParticleDeletion>
        outflow_particle_deletion(fluid_body);

    BodyStatesRecordingToVtpCK<MainExecutionPolicy> write_result(sph_system);
    // Your local branch throws a runtime registration error for Pressure with CK output.
    // Keep Velocity and Density output first; pressure can be reconstructed as p = c_f^2 * (rho - rho0).
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    wall_normal_direction.exec();
    fluid_cell_linked_list.exec();
    wall_cell_linked_list.exec();
    fluid_complex_update.exec();

    fluid_boundary_indicator.exec();
    outlet_bidirectional_condition.tagBufferParticles();

    SingularVariable<Real> *sv_physical_time = sph_system.getSystemVariableByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile();

    while (sv_physical_time->getValue() < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval &&
               sv_physical_time->getValue() < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - sv_physical_time->getValue();
            Real output_limited_dt = SMIN(dt_to_output, dt_to_end);

            update_density_by_summation.exec();
            density_regularization.exec();
            fluid_advection_step_setup.exec();
            fluid_linear_correction_matrix.exec();
            kernel_gradient_integral.exec();
            transport_velocity_correction.exec();
            viscous_force.exec();

            Real advection_dt = SMIN(get_fluid_advection_time_step_size.exec(), output_limited_dt);

            Real relaxation_time = 0.0;
            Real acoustic_dt = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < advection_dt)
            {
                acoustic_dt = SMIN(get_fluid_time_step_size.exec(), advection_dt - relaxation_time);

                pressure_relaxation.exec(acoustic_dt);
                inlet_velocity_condition.exec(acoustic_dt);
                outlet_bidirectional_condition.applyBoundaryCondition(acoustic_dt);
                density_relaxation.exec(acoustic_dt);

                relaxation_time += acoustic_dt;
                integration_time += acoustic_dt;
                sv_physical_time->incrementValue(acoustic_dt);
                inner_ite_dt++;
            }

            fluid_update_particle_position.exec();

            // 入口：复杂曲面局部法线补粒子
            inlet_injector.exec();

            // 出口：官方严格压力出口的关键步骤
            outlet_bidirectional_condition.injectParticles();
            outlet_bidirectional_condition.indicateOutFlowParticles();
            outflow_particle_deletion.exec();

            if (number_of_iterations % CaseParam::sorting_interval == 0 &&
                number_of_iterations != 0)
            {
                particle_sort.exec();
            }

            fluid_cell_linked_list.exec();
            wall_cell_linked_list.exec();
            fluid_complex_update.exec();

            fluid_boundary_indicator.exec();
            outlet_bidirectional_condition.tagBufferParticles();

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << sv_physical_time->getValue()
                          << ", Dt=" << advection_dt
                          << ", dt=" << acoustic_dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
            }

            number_of_iterations++;
        }

        write_result.writeToFile();
    }

    return 0;
}
