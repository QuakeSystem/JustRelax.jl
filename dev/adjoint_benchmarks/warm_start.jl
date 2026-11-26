# Warm start of the adjoint between optimizer iterations, `adjoint_kwargs = (; warm_start)`:
# pure shear around an inclusion (viscoelastic, and with Drucker–Prager), `nt` forward steps
# with the adjoint of the last. An optimizer is imitated by multiplying the matrix shear modulus
# by (1 + δ) at every iteration. Cold and warm starts each keep their own `stokes_ad` across the
# iterations, so the adjoint damping carries over alike and only the starting λ differs.
#
# Run: caffeinate -i julia --project=. -t 4 --startup-file=no dev/adjoint_benchmarks/warm_start.jl
# Grids: CELLS="32,64" (default); steps: STEPS="0.001,0.01,0.1"; iterations per step: ITERATIONS=4;
# adjoint tolerances: EPSILON="1e-8,5e-3"

using Printf
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
using JustPIC

@init_parallel_stencil(Threads, Float64, 2)
const backend = JustRelax.CPUBackend
const backend_JP = JustPIC.CPU
const TA = PTArray(backend)

@parallel_indices (i, j) function init_inclusion!(phases, xc, yc)
    inside = (xc[i] - 0.5)^2 + (yc[j] - 0.5)^2 ≤ 0.15^2
    @index phases[1, i, j] = inside ? 0.0 : 1.0
    @index phases[2, i, j] = inside ? 1.0 : 0.0
    return nothing
end

function material(phase, η, G, plastic)
    elasticity = ConstantElasticity(; G, Kb = 5.0)
    elements = plastic ?
        (LinearViscous(; η), elasticity, DruckerPrager_regularised(; C = 1.3, ϕ = 30.0, Ψ = 0.0, η_vp = 1.0e-2)) :
        (LinearViscous(; η), elasticity)
    return SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(elements),
        Elasticity = elasticity,
    )
end

const observation = (; field = :Vx, center = (0.7, 0.6), half_width = (0.1, 0.1))

# Returns the forward time of the last step, the time of the last step with its adjoint, the
# reverse sweeps of the adjoint and the gradient with respect to G of both phases.
function shear_adjoint(igg, stokes_ad, cells, G_matrix, plastic, warm_start, ϵ_adjoint; nt = 4)
    ni = (cells, cells)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xv, yv = Array.(grid.xvi)
    dt = 0.25
    rheology = (material(1, 1.0, G_matrix, plastic), material(2, 0.1, 0.5, plastic))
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
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    flow_bcs!(stokes, flow_bcs)
    gradients = material_controls(backend, ni, (:G,); nphases = length(rheology))
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)
    step!(stokes, dyrel; adjoint = false) = solve_DYREL!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, rheology, merge(args, (; P = stokes.P)),
        grid, dt, igg;
        verbose_PH = false, verbose_DR = false, iterMax = 2.0e5, total_iterMax = 4.0e5,
        nout = 50, rel_drop = 0.5, linear_viscosity = true, observation, gradients, adjoint,
        adjoint_kwargs = (; warm_start, ϵ = ϵ_adjoint, total_iterMax = 2_000_000),
    )
    for _ in 1:(nt - 1)
        step!(stokes, dyrel).converged || error("forward did not converge")
    end
    saved = deepcopy((stokes, dyrel))
    t_forward = @elapsed step!(deepcopy(saved)...)
    stokes, dyrel = saved
    t_step = @elapsed step!(stokes, dyrel; adjoint = true)
    gradient = [sum(Array(gradients.G.center)[k, :, :]) for k in 1:2]
    return (; t_adjoint = t_step - t_forward, sweeps = stokes_ad.solver.iterations, gradient)
end

function benchmark(igg, cells, plastic, steps, iterations, ϵ_adjoint; warmup = false)
    warmup || @printf(
        "\n== %s, %d×%d cells, adjoint ϵ = %.0e\n%8s %4s %12s %12s %8s %12s %12s %10s\n",
        plastic ? "Drucker–Prager" : "viscoelastic", cells, cells, ϵ_adjoint,
        "δ", "it", "sweeps cold", "sweeps warm", "ratio", "time cold", "time warm", "Δg rel"
    )
    for δ in steps
        stokes_ad_cold = AdjointStokesArrays(backend, (cells, cells))
        stokes_ad_warm = AdjointStokesArrays(backend, (cells, cells))
        sweeps_cold = sweeps_warm = 0
        for k in 0:iterations
            G_matrix = (1 + δ)^k
            cold = redirect_stdout(devnull) do
                shear_adjoint(igg, stokes_ad_cold, cells, G_matrix, plastic, false, ϵ_adjoint)
            end
            warm = redirect_stdout(devnull) do
                shear_adjoint(igg, stokes_ad_warm, cells, G_matrix, plastic, true, ϵ_adjoint)
            end
            # the first iteration has nothing to warm-start from
            if k > 0
                sweeps_cold += cold.sweeps
                sweeps_warm += warm.sweeps
            end
            Δ = maximum(abs.(warm.gradient .- cold.gradient)) / maximum(abs, cold.gradient)
            warmup || @printf(
                "%8.3g %4d %12d %12d %8.2f %11.2fs %11.2fs %10.1e\n", δ, k, cold.sweeps,
                warm.sweeps, warm.sweeps / max(cold.sweeps, 1), cold.t_adjoint, warm.t_adjoint, Δ
            )
            flush(stdout)
        end
        warmup || @printf("%8.3g  sum over iterations 1–%d: warm/cold sweeps = %.2f\n", δ, iterations, sweeps_warm / max(sweeps_cold, 1))
    end
    return nothing
end

function main()
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    cell_list = parse.(Int, split(get(ENV, "CELLS", "32,64"), ","))
    steps = parse.(Float64, split(get(ENV, "STEPS", "0.001,0.01,0.1"), ","))
    iterations = parse(Int, get(ENV, "ITERATIONS", "4"))
    tolerances = parse.(Float64, split(get(ENV, "EPSILON", "1e-8,5e-3"), ","))
    for (k, cells) in enumerate([16; cell_list])
        igg = IGG(init_global_grid(cells, cells, 1; init_MPI = init_mpi && k == 1)...)
        for plastic in (false, true), ϵ_adjoint in tolerances
            if k == 1
                benchmark(igg, cells, plastic, steps[1:1], 1, ϵ_adjoint; warmup = true)
            else
                benchmark(igg, cells, plastic, steps, iterations, ϵ_adjoint)
            end
        end
        finalize_global_grid(; finalize_MPI = false)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
