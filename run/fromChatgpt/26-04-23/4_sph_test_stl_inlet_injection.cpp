#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

using namespace SPH;

namespace CaseParam
{
    Real rho_f = 5.5;
    Real inlet_speed = 100.0;
    Real sound_speed_ratio = 10.0;
    Real mu_f = 5e-5;

    Vec3d inlet_direction_raw(1.0, 0.0, 0.0);
    Real inlet_ramp_time = 2.0;

    Real end_time = 0.5;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;

    // 自定义 STL 薄层注入参数
    Real injector_back_shift_factor = 1.0;      // 在入口方向反向回退 1 个粒子间距生成新粒子
    Real injector_occupancy_factor = 0.45;      // 若候选点附近已有粒子，小于该比例*dp 则不再注入
    Real injector_min_speed_ratio = 0.10;       // 速度太小则不注入，避免启动初期瞬时大量复制

    // 出口删除区加宽倍数（基于 outlet STL bbox）
    Real outlet_expand_factor = 1.20;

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

class MeshInletVelocityCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    Vecd inlet_direction_;
    Real target_speed_, ramp_time_, current_speed_;
    Real *physical_time_;

public:
    MeshInletVelocityCondition(BodyPartByCell &body_part,
                               const Vecd &inlet_direction,
                               Real inlet_speed,
                               Real ramp_time)
        : fluid_dynamics::FlowVelocityBuffer(body_part),
          target_speed_(inlet_speed),
          ramp_time_(ramp_time),
          current_speed_(0.0),
          physical_time_(sph_system_->getSystemVariableDataByName<Real>("PhysicalTime"))
    {
        Real nrm = inlet_direction.norm();
        inlet_direction_ = (nrm > TinyReal) ? inlet_direction / nrm : Vecd(1.0, 0.0, 0.0);
    }

    Vecd getTargetVelocity(Vecd &position, Vecd &velocity) override
    {
        return current_speed_ * inlet_direction_;
    }

    void setupDynamics(Real dt = 0.0) override
    {
        Real t = *physical_time_;
        current_speed_ = (t < ramp_time_)
                             ? 0.5 * target_speed_ * (1.0 - cos(Pi * t / ramp_time_))
                             : target_speed_;
    }
};

/**
 * 自定义 STL 薄层注入器。
 * 说明：
 * 1) 不调用库内置 EmitterInflowInjection，因为你当前版本只支持 AlignedBoxByParticle。
 * 2) 这里采用“复制 + 回退一个粒子间距”的方式，在 inlet STL 薄层内补粒子。
 * 3) createRealParticleFrom() / TotalRealParticles() / ParticlePositions() / switchToBufferParticle()
 *    等接口来自 SPHinXsys BaseParticles 官方源码。 
 */
class StlThinLayerInjector
{
private:
    FluidBody &fluid_body_;
    Shape &inlet_shape_;
    BaseParticles &particles_;

    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *Vol_;

    Vecd inlet_direction_;
    Real target_speed_;
    Real ramp_time_;
    Real *physical_time_;

    Real back_shift_factor_;
    Real occupancy_factor_;
    Real min_speed_ratio_;

    std::mutex mutex_create_;

public:
    StlThinLayerInjector(FluidBody &fluid_body,
                         Shape &inlet_shape,
                         const Vecd &inlet_direction,
                         Real inlet_speed,
                         Real ramp_time,
                         Real back_shift_factor,
                         Real occupancy_factor,
                         Real min_speed_ratio)
        : fluid_body_(fluid_body),
          inlet_shape_(inlet_shape),
          particles_(fluid_body.getBaseParticles()),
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
          min_speed_ratio_(min_speed_ratio)
    {
        Real nrm = inlet_direction.norm();
        inlet_direction_ = (nrm > TinyReal) ? inlet_direction / nrm : Vecd(1.0, 0.0, 0.0);
    }

    Vecd currentTargetVelocity() const
    {
        Real t = *physical_time_;
        Real current_speed = (t < ramp_time_)
                                 ? 0.5 * target_speed_ * (1.0 - cos(Pi * t / ramp_time_))
                                 : target_speed_;
        return current_speed * inlet_direction_;
    }

    void exec()
    {
        Vecd target_vel = currentTargetVelocity();
        Real current_speed = target_vel.norm();
        if (current_speed < min_speed_ratio_ * target_speed_)
            return;

        const size_t initial_total = particles_.TotalRealParticles();
        StdVec<size_t> seed_indices;
        StdVec<Vecd> spawn_positions;
        seed_indices.reserve(512);
        spawn_positions.reserve(512);

        // 第一遍：寻找位于 inlet STL 薄层内的“种子粒子”，并在其后方检查是否存在空位
        for (size_t i = 0; i < initial_total; ++i)
        {
            if (!inlet_shape_.checkContain(pos_[i]))
                continue;

            // 对当前处于入口薄层的粒子，直接赋目标速度，增强入口一致性
            vel_[i] = target_vel;

            Real dp = std::pow(Vol_[i], 1.0 / Real(Dimensions));
            Vecd candidate = pos_[i] - inlet_direction_ * (back_shift_factor_ * dp);

            // 候选位置必须仍位于入口 STL 薄层内
            if (!inlet_shape_.checkContain(candidate))
                continue;

            // 若候选点附近已经有粒子，则不再补粒子
            if (occupiedByExistingParticle(candidate, occupancy_factor_ * dp, initial_total))
                continue;
            if (occupiedByPendingSpawn(candidate, occupancy_factor_ * dp, spawn_positions))
                continue;

            seed_indices.push_back(i);
            spawn_positions.push_back(candidate);
        }

        // 第二遍：真正创建新粒子
        for (size_t k = 0; k < seed_indices.size(); ++k)
        {
            std::lock_guard<std::mutex> lock(mutex_create_);
            particles_.checkEnoughReserve();

            size_t seed = seed_indices[k];
            size_t new_index = particles_.createRealParticleFrom(seed);

            pos_[new_index] = spawn_positions[k];
            vel_[new_index] = target_vel;
            rho_[new_index] = rho_[seed];
            p_[new_index] = p_[seed];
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

    // 需要在 SPH_Parameters / sph_parameter.in 中提供这四个路径
    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string wall_stl = parameters.filename_input_solid;
    const std::string inlet_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    // 读 STL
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

    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);
    auto inlet_shape = makeShared<StlClosedVolumeShape>("InletBufferShape", inlet_stl, length_scale);

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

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

    // inlet STL 作为速度约束区（cell）
    BodyRegionByCell inlet_buffer(fluid_body, inlet_shape);
    Vecd inlet_direction(
        CaseParam::inlet_direction_raw[0],
        CaseParam::inlet_direction_raw[1],
        CaseParam::inlet_direction_raw[2]);

    SimpleDynamics<MeshInletVelocityCondition>
        inlet_velocity_condition(inlet_buffer,
                                 inlet_direction,
                                 CaseParam::inlet_speed,
                                 CaseParam::inlet_ramp_time);

    // inlet STL 作为自定义薄层注入区（serial custom injector）
    StlThinLayerInjector inlet_injector(fluid_body,
                                        *inlet_shape,
                                        inlet_direction,
                                        CaseParam::inlet_speed,
                                        CaseParam::inlet_ramp_time,
                                        CaseParam::injector_back_shift_factor,
                                        CaseParam::injector_occupancy_factor,
                                        CaseParam::injector_min_speed_ratio);

    // 出口仍然使用 aligned box，因为当前库版本内置删除只支持 AlignedBoxByCell
    Vec3d outlet_center = 0.5 * (outlet_bbox.first + outlet_bbox.second);
    Vec3d outlet_halfsize = 0.5 * (outlet_bbox.second - outlet_bbox.first) * CaseParam::outlet_expand_factor;

    AlignedBoxByCell outlet_region(
        fluid_body,
        AlignedBox(xAxis, Transform(outlet_center), outlet_halfsize));

    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion>
        outlet_deletion(outlet_region);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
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

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // 外层步末：先补入口，再删出口，再更新邻域
            inlet_injector.exec();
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
            }

            number_of_iterations++;
        }

        compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
