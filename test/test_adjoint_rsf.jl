push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
using Enzyme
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

const JR2 = JustRelax.JustRelax2D

function sliding_composite(; η = 1.0e18, G = 3.0e10, μ₀ = 0.2, V₀ = 1.0e-6, a = 0.02, b = 0.01, L = 0.01, D = 50.0)
    el = ConstantElasticity(; G = G, ν = 0.25)
    visc = LinearViscous(; η = η)
    rsf = GeoParams.RateStateFriction(0.0, μ₀, V₀, a, b, L, 0.0, D)
    comp = CompositeRheology((visc, rsf, el))
    return comp, el, visc, rsf
end

function creep_η(comp, εxx, εyy, εxy, τxx, τyy, τxy, P, Ω, a, b, dt)
    DII = JR2._gp_trial_DII(comp, εxx, εyy, εxy, τxx, τyy, τxy, dt)
    return maxwell_creep_viscosity(comp, DII, (; P, Ω_old = Ω, a, b, dt, τII_old = 0.0))
end

function central(f, x; h)
    return (f(x + h) - f(x - h)) / (2 * h)
end

@testset "RSF viscosity tangents" begin
    comp, = sliding_composite()
    # A sliding point: trial rate high enough that friction, not the dashpot, sets η.
    εxy = 1.0e-8
    P = 1.0e6
    Ω = 0.0
    a = 0.02
    b = 0.01
    dt = 1.0e6
    t = JR2.rsf_viscosity_tangents(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt)
    η = creep_η(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt)
    @test t.active
    @test t.η ≈ η
    @test t.dL == 0
    @test abs(t.dΩ) > 0

    # Relative step. A floor of 1 would dwarf strain rates of 1e-8 and bias the difference.
    step(x) = 1.0e-6 * (abs(x) > 0 ? abs(x) : one(x))
    @test t.dΩ ≈ central(ω -> creep_η(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, ω, a, b, dt), Ω; h = step(1.0)) rtol = 1.0e-4
    @test t.da ≈ central(aa -> creep_η(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, aa, b, dt), a; h = step(a)) rtol = 1.0e-4
    @test t.db ≈ central(bb -> creep_η(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, bb, dt), b; h = step(b)) rtol = 1.0e-4
    @test t.dεxy ≈ central(e -> creep_η(comp, 0.0, 0.0, e, 0.0, 0.0, 0.0, P, Ω, a, b, dt), εxy; h = step(εxy)) rtol = 1.0e-4
    @test t.dP ≈ central(p -> creep_η(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, p, Ω, a, b, dt), P; h = step(P)) rtol = 1.0e-4

    comp_D, = sliding_composite(; D = 50.0)
    comp_D2, = sliding_composite(; D = 50.0 * (1 + 1.0e-6))
    ηD = creep_η(comp_D, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt)
    ηD2 = creep_η(comp_D2, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt)
    @test t.dD ≈ (ηD2 - ηD) / (50.0 * 1.0e-6) rtol = 1.0e-3

    comp_L, = sliding_composite(; L = 0.01)
    comp_L2, = sliding_composite(; L = 0.02)
    @test creep_η(comp_L, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt) ≈
        creep_η(comp_L2, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, P, Ω, a, b, dt)

    # Locked: no trial rate, so the law returns the dashpot and ∂η/∂Ω is zero.
    locked = JR2.rsf_viscosity_tangents(comp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, P, Ω, a, b, dt)
    @test !locked.active
    @test locked.dΩ == 0
    @test locked.dD == 0

    DII = JR2._gp_trial_DII(comp, 0.0, 0.0, εxy, 0.0, 0.0, 0.0, dt)
    τ_of_ε(ε) = solve_series_τII(comp, ε, (; P, Ω_old = Ω, a, b, dt, τII_old = 0.0))
    g = Enzyme.autodiff(Enzyme.Reverse, τ_of_ε, Enzyme.Active, Enzyme.Active(DII))[1][1]
    hτ = step(DII)
    @test g ≈ central(τ_of_ε, DII; h = hτ) rtol = 1.0e-4
end

@parallel_indices (i, j) function _fill_fault_band!(phases, j_lo, j_hi)
    if j_lo ≤ j ≤ j_hi
        @index phases[1, i, j] = 0.0
        @index phases[2, i, j] = 1.0
    else
        @index phases[1, i, j] = 1.0
        @index phases[2, i, j] = 0.0
    end
    return nothing
end

function rsf_shear_objective(igg, grid, phase_ratios, rheology; Ω_fault, adjoint = false)
    ni = grid.ni
    dt = 1.0e6
    V_top = 1.0e-6
    P0 = 1.0e6
    fields = RateStateArrays(backend, ni; loc = :vertex)
    init_geoparams_rate_state!(fields, rheology, phase_ratios, (0.0, Ω_fault), grid.xvi; xci = grid.xci)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = true),
        periodic = (left = true, right = true, top = false, bot = false),
    )
    stokes = StokesArrays(backend, ni, flow_bcs)
    stokes_ad = AdjointStokesArrays(backend, ni, flow_bcs)
    fill!(stokes.P, P0)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (1.0e12, 1.0e24))
    yVx = grid.xi_vel[1][2]
    ybot, ytop = 0.0, grid.li[2]
    stokes.V.Vx .= PTArray(backend)([
            V_top * (y - ybot) / (ytop - ybot) for _ in grid.xvi[1], y in yVx
        ])
    fill!(stokes.V.Vy, 0.0)
    @views stokes.V.Vx[:, 2:(end - 1)] .= 0.0
    @views stokes.V.Vx[:, end] .= V_top
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-7)
    observation = (; field = :Vx, center = (500.0, 500.0), half_width = (250.0, 200.0))
    out = solve_DYREL!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 20.0e3,
            total_iterMax = 40.0e3,
            nout = 50,
            rel_drop = 1.0e-2,
            linear_viscosity = true,
            viscosity_cutoff = (1.0e12, 1.0e24),
            gp_rsf = fields,
            adjoint,
            observation,
            adjoint_kwargs = (; inner_solver = :dr),
        ),
    )
    # Same nodes the adjoint observation seeds: Vx at (xvi, xci) inside the box.
    xs = Array(grid.xvi[1])
    ys = Array(grid.xci[2])
    i = findall(x -> abs(x - 500.0) ≤ 250.0, xs)
    j = findall(y -> abs(y - 500.0) ≤ 200.0, ys) .+ 1
    J = sum(Array(stokes.V.Vx)[first(i):last(i), first(j):last(j)])
    dΩ = adjoint ? sum(Array(stokes_ad.solver.rsf.dΩ_v)) : nothing
    return (; J, dΩ, converged = out.converged, err = out.err)
end

@testset "DYREL adjoint of frozen Ω" begin
    init_mpi = !JustRelax.MPI.Initialized()
    nx, ny = 8, 8
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)
    ni = (nx, ny)
    li = (1.0e3, 1.0e3)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    comp, el, visc, = sliding_composite()
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el)),
            Elasticity = el,
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = comp,
            Elasticity = el,
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    j_lo, j_hi = ny ÷ 2, ny ÷ 2 + 1
    @parallel (@idx ni .+ 1) _fill_fault_band!(phase_ratios.vertex, j_lo, j_hi)
    @parallel (@idx ni) _fill_fault_band!(phase_ratios.center, j_lo, j_hi)

    Ω0 = 0.0
    base = rsf_shear_objective(igg, grid, phase_ratios, rheology; Ω_fault = Ω0, adjoint = true)
    @test base.converged
    @test isfinite(base.dΩ)
    h = 1.0e-4
    Jp = rsf_shear_objective(igg, grid, phase_ratios, rheology; Ω_fault = Ω0 + h).J
    Jm = rsf_shear_objective(igg, grid, phase_ratios, rheology; Ω_fault = Ω0 - h).J
    fd = (Jp - Jm) / (2 * h)
    @test abs(base.dΩ) > 0
    @test base.dΩ ≈ fd rtol = 1.0e-2 atol = 1.0e-12
    finalize_global_grid(; finalize_MPI = false)
end
