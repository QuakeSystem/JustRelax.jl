push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const TA = PTArray(backend)

# `adjoint_kwargs = (; warm_start = true)` starts the adjoint from the λ of the previous solve
# kept in `stokes_ad`, as between optimizer iterations. The stopping criterion does not depend on
# the starting point, so a warm and a cold start agree to within the tolerance.

@parallel_indices (i, j) function init_inclusion!(phases, xc, yc)
    inside = (xc[i] - 0.5)^2 + (yc[j] - 0.5)^2 ≤ 0.15^2
    @index phases[1, i, j] = inside ? 0.0 : 1.0
    @index phases[2, i, j] = inside ? 1.0 : 0.0
    return nothing
end

function velocity_box_bcs(stokes, grid; center, half, v)
    dirichlet = map((:Vx, :Vy)) do c
        d = c === :Vx ? 1 : 2
        x, y = map(Array, grid.xi_vel[d])
        V = getproperty(stokes.V, c)
        mask = [Float64(abs(x[i] - center[1]) ≤ half[1] && abs(y[j] - center[2]) ≤ half[2]) for i in axes(V, 1), j in axes(V, 2)]
        c => JustRelax.DirichletBoundaryCondition(
            copyto!(similar(V), mask .* v[d]), JustRelax.Mask(copyto!(similar(V), mask)),
        )
    end
    return VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        dirichlet = (; dirichlet...),
    )
end

const observation = (; field = :Vx, center = (0.7, 0.6), half_width = (0.1, 0.1))

function material(phase, η, G, plastic)
    elasticity = ConstantElasticity(; G, Kb = 5.0)
    elements = plastic ?
        (LinearViscous(; η), elasticity, DruckerPrager_regularised(; C = 0.9, ϕ = 30.0, Ψ = 0.0, η_vp = 1.0e-2)) :
        (LinearViscous(; η), elasticity)
    return SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(elements),
        Elasticity = elasticity,
    )
end

# Two steps of pure shear around a weak inclusion, the adjoint of the last one in `stokes_ad`.
# `scale` multiplies the matrix shear modulus, as an optimizer update would; `box_center` adds a
# velocity box. With `variational`, the variational solver with ϕ ≡ 1.
function shear_adjoint(
        igg, stokes_ad; scale = 1.0, plastic = false, box_center = nothing, warm_start = false,
        variational = false, nt = 2, observation = observation,
    )
    ni = (16, 16)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xv, yv = Array.(grid.xvi)
    dt = 0.25
    rheology = (material(1, 1.0, scale, plastic), material(2, 0.1, 0.5, plastic))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    @parallel (@idx ni) init_inclusion!(phase_ratios.center, grid.xci...)
    @parallel (@idx ni .+ 1) init_inclusion!(phase_ratios.vertex, grid.xvi...)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    Vx = [x for x in xv, _ in 1:(ni[2] + 2)]
    Vy = [-y for _ in 1:(ni[1] + 2), y in yv]
    Vx[2:(end - 1), 2:(end - 1)] .= 0.0
    Vy[2:(end - 1), 2:(end - 1)] .= 0.0
    stokes.V.Vx .= TA(Vx)
    stokes.V.Vy .= TA(Vy)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = isnothing(box_center) ?
        VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true)) :
        velocity_box_bcs(stokes, grid; center = box_center, half = (0.06, 0.1), v = (0.3, -0.2))
    flow_bcs!(stokes, flow_bcs)
    gradients = material_controls(backend, ni, (:G, :η); nphases = length(rheology))
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    dyrel = variational ?
        DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-11) :
        DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-11)
    options = (;
        verbose_PH = false, verbose_DR = false, iterMax = 2.0e5, total_iterMax = 4.0e5,
        nout = 50, rel_drop = 0.5, linear_viscosity = true, observation, gradients,
        adjoint_kwargs = (; warm_start),
    )
    for n in 1:nt
        adjoint = n == nt
        out = variational ?
            solve_VariationalDYREL!(
                stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid,
                dt, igg; options..., adjoint,
            ) :
            solve_DYREL!(
                stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt,
                igg; options..., adjoint,
            )
        out.converged || error("forward step $n did not converge")
    end
    gradient = [sum(Array(gradients[name].center)[k, :, :]) for name in (:G, :η) for k in 1:2]
    return (;
        gradient, iterations = stokes_ad.solver.iterations,
        warm_started = stokes_ad.solver.warm_started, yielded = count(>(0), Array(stokes.λ)),
    )
end

agree(a, b; rtol = 1.0e-6) = maximum(abs.(a .- b)) ≤ rtol * maximum(abs, b)

@testset "adjoint warm start" begin
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(16, 16, 1; init_MPI = init_mpi)...)
    ni = (16, 16)

    @testset "$(variational ? "variational" : "standard"), $(plastic ? "Drucker–Prager" : "viscoelastic")" for variational in (false, true), plastic in (false, true)
        run(stokes_ad; kwargs...) = @suppress shear_adjoint(igg, stokes_ad; plastic, variational, kwargs...)
        stokes_ad = AdjointStokesArrays(backend, ni)
        cold = run(stokes_ad)
        plastic && @test cold.yielded > 0
        @test cold.iterations > 0
        @test !cold.warm_started
        # from the converged λ of the same problem there is little left to do
        same = run(stokes_ad; warm_start = true)
        @test same.warm_started
        @test agree(same.gradient, cold.gradient)
        @test same.iterations < cold.iterations / 4
        # an optimizer step: the previous λ is a good start for slightly changed parameters
        warm = run(stokes_ad; scale = 1.01, warm_start = true)
        cold_changed = run(AdjointStokesArrays(backend, ni); scale = 1.01)
        @test agree(warm.gradient, cold_changed.gradient)
        # how much a warm start saves depends on the tolerance and the size of the step; it is
        # measured by dev/adjoint_benchmarks/warm_start.jl, not asserted
        @info "warm start after a 1% step" variational plastic warm.iterations cold_changed.iterations
    end

    # λ is not an unknown on nodes the new solve prescribes; a warm start from a solve with the
    # box elsewhere must give the cold-start gradient
    @testset "velocity box moved, $(variational ? "variational" : "standard")" for variational in (false, true)
        stokes_ad = AdjointStokesArrays(backend, ni)
        @suppress shear_adjoint(igg, stokes_ad; variational, box_center = (0.22, 0.3))
        warm = @suppress shear_adjoint(igg, stokes_ad; variational, box_center = (0.22, 0.7), warm_start = true)
        cold = @suppress shear_adjoint(igg, AdjointStokesArrays(backend, ni); variational, box_center = (0.22, 0.7))
        @test agree(warm.gradient, cold.gradient)
    end

    # The λ of an objective elsewhere leaves the residual seed_B − seed_A, larger than seed_B
    # itself: the warm start is rejected and the solve starts cold.
    @testset "rejected warm start, $(variational ? "variational" : "standard")" for variational in (false, true)
        elsewhere = (; field = :Vx, center = (0.3, 0.3), half_width = (0.1, 0.1))
        stokes_ad = AdjointStokesArrays(backend, ni)
        @suppress shear_adjoint(igg, stokes_ad; variational, observation = elsewhere)
        rejected = @suppress shear_adjoint(igg, stokes_ad; variational, warm_start = true)
        cold = @suppress shear_adjoint(igg, AdjointStokesArrays(backend, ni); variational)
        @test !rejected.warm_started
        @test agree(rejected.gradient, cold.gradient)
        # the check costs one sweep
        @test rejected.iterations == cold.iterations + 1
    end

    @test JustRelax.AdjointSolverState(nothing).iterations == 0
    @test !JustRelax.AdjointSolverState(nothing).warm_started
    finalize_global_grid(; finalize_MPI = false)
end
