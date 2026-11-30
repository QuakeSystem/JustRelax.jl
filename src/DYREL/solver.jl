## VISCO-ELASTIC STOKES SOLVER
"""
    solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs...,
    )
    solve_DYREL!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        adjoint = true, observation, kwargs...,
    )

Solve the Stokes system with the self-tuned dynamic relaxation (DYREL) method.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `ρg`: buoyancy forces arrays.
- `dyrel`: DYREL-specific parameters and fields.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions.
- `phase_ratios`: `JustPIC.PhaseRatios` for material phase tracking.
- `rheology`: Material properties and rheological laws.
- `args`: Tuple of additional arguments needed to update viscosity, stress, and buoyancy forces.
- `grid`: `Geometry` object carrying grid spacing and staggered-grid coordinates. A legacy
  2D spacing tuple or named tuple is also accepted and converted to a uniform `Geometry`.
- `dt`: Time step.
- `igg`: `IGG` object for global grid information (MPI).

# Keyword Arguments
- `viscosity_cutoff`: Limits for viscosity `(min, max)`. Default: `(-Inf, Inf)`.
- `viscosity_relaxation`: Relaxation factor for viscosity updates. Default: `1.0e-2`.
- `λ_relaxation_DR`: Relaxation factor for dynamic relaxation. Default: `1`.
- `λ_relaxation_PH`: Relaxation factor for Powell-Hestenes iterations. Default: `1`.
- `pressure_relaxation`: Relaxation factor for the Powell-Hestenes pressure update. Default: `1`.
- `iterMax_PH`: Maximum number of Powell-Hestenes passes. Default: `1.0e3`.
- `iterMax_DR`: Maximum number of iterations for each dynamic-relaxation solve. Default: `50.0e3`.
- `iterMax`: Compatibility alias for `iterMax_DR`; used when `iterMax_DR` is not given.
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations. Default: `50.0e3`.
- `nout`: Output frequency for residuals. Default: `100`.
- `rel_drop`: Relative residual drop tolerance. Default: `1.0e-2`.
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
- `update_material`: Recompute viscosity and buoyancy from `rheology`. Set to `false` when
  those fields are prescribed by the caller. Default: `true`.
- `gp_rsf`: Optional `RateStateArrays` (2D vertices) or `RateStateXY` (3D antiplane
  edges). Each iteration writes the GeoParams series viscosity with frozen `Ω`.
  The state advances only after the step. Returns also `dt_rsf`, `Vp_max`.
- `inertia`: Include physical inertia ``ρ (V − V0)/dt`` in the momentum residual (LaMEM-style).
  Uses `stokes.V0` from the previous converged step. Default: `false`.
  The adjoint residual does not include this term.
- `ρ_inertia`: Density for the inertia term when `inertia=true`:
  `nothing` (default) → cell-centred phase-averaged density from `phase_ratios` + `rheology`;
  a scalar → uniform fill; a cell-centred array → copied as-is. Face values are averaged
  in the residual and Gershgorin diagonal.
- `adjoint`: Run `solve_DYREL_adjoint!` after convergence and before the stress history is
  updated; needs `stokes_ad` (`AdjointStokesArrays`) as the second argument. 2D, single MPI
  rank; an unconverged forward solve throws an error instead of returning sensitivities.
  Internal velocity Dirichlet nodes (velocity boxes) are constants of the adjoint.
  Default: `false`. With `gp_rsf`, the 2D adjoint also linearizes the series viscosity
  at the frozen state: strain rate and pressure stay inside the residual, and
  `stokes_ad.solver.rsf` holds ∂J/∂Ω (and ∂J/∂a, ∂J/∂b, ∂J/∂D). The aging-law update
  after the step is not differentiated. Inertia is not in the adjoint residual.
- `observation`, `gradients`, `adjoint_kwargs`: objective, parameter buffers and iteration
  controls of the adjoint solve, as for `solve_VariationalDYREL!`. Default: `nothing`, `(;)`, `(;)`.
- `η_multiplier`: Optional cell-wise viscosity scaling `(; center, vertex)`, applied right after
  the rheology-driven viscosity update, for gradient tests. Default: `nothing`.

Options may be passed either as plain keywords or bundled as a single
`kwargs = (; ...)` NamedTuple.
"""
function solve_DYREL!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_incompressible_cap(rheology_of(args), "`solve_DYREL!`")
    return solve_DYREL!(backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs))
end

# entry point for extensions
solve_DYREL!(::CPUBackendTrait, stokes, args...; kwargs) = _solve_DYREL!(stokes, args...; kwargs...)

"""
    solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
        rheology, args, grid, dt, igg; kwargs...)
    solve_VariationalDYREL!(stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
        rheology, args, grid, dt, igg; adjoint = true, observation, kwargs...)

Solve the 2D variational Stokes problem with DYREL relaxation and the
`RockRatio` volume weights. This is a separate entry point from
`solve_DYREL!`; the latter remains the standard, unweighted DYREL solver.

Center fractions weight pressure and normal stress, vertex fractions weight
shear stress, and face fractions weight momentum rows. Rows whose volume
fraction vanishes are eliminated rather than solved with air properties.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `stokes_ad`: `JustRelax.AdjointStokesArrays` for the adjoint solve; only needed with
  `adjoint = true`.
- `ρg`: buoyancy forces arrays.
- `dyrel`: DYREL-specific parameters and fields, built with the same `ϕ`.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions.
- `phase_ratios`: `JustPIC.PhaseRatios` for material phase tracking.
- `ϕ`: `JustRelax.RockRatio` carrying the cell, vertex and face volume fractions.
- `rheology`: Material properties and rheological laws.
- `args`: Tuple of additional arguments needed to update viscosity, stress, and buoyancy forces.
- `grid`: `Geometry{2}` object carrying grid spacing and staggered-grid coordinates. A legacy
  2D spacing tuple or named tuple is also accepted and converted to a uniform `Geometry`.
- `dt`: Time step.
- `igg`: `IGG` object for global grid information (MPI).

# Keyword Arguments
- `air_phase`: Phase index excluded from material averages; `0` disables the correction. Default: `0`.
- `viscosity_cutoff`: Limits for viscosity `(min, max)`. Default: `(-Inf, Inf)`.
- `viscosity_relaxation`: Relaxation factor for viscosity updates. Default: `1.0e-2`.
- `λ_relaxation_DR`: Relaxation factor for dynamic relaxation. Default: `1`.
- `λ_relaxation_PH`: Relaxation factor for Powell-Hestenes iterations. Default: `1`.
- `pressure_relaxation`: Relaxation factor for the Powell-Hestenes pressure update. Default: `1`.
- `iterMax_PH`: Maximum number of Powell-Hestenes passes. Default: `1.0e3`.
- `iterMax_DR`: Maximum number of iterations for each dynamic-relaxation solve. Default: `50.0e3`.
- `iterMax`: Alias for `iterMax_DR`; used when `iterMax_DR` is not given.
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations. Default: `50.0e3`.
- `nout`: Frequency for residual checks and DYREL parameter updates. Default: `100`.
- `rel_drop`: Relative residual drop tolerance. Default: `1.0e-2`.
- `convergence`: Convergence test of the forward solve against `ϵ` (the `ϵ` of `dyrel`); the
  residuals are taken over the rock cells only, and the two tests differ in the scale of the
  momentum residual. `:force` (cs-adjoint2026) measures the momentum residuals against the force
  density that drives the flow (the buoyancy anomaly, or the deviatoric stress over the domain
  length), the continuity residual against the velocity, and, for nonlinear rheology, also
  requires the viscosity to match the viscosity its stress implies. `:pressure` is the test of
  this solver in JustRelax v0.8.1-QS: the momentum residuals are measured against the pressure
  span over the domain length, the continuity residual against the velocity (it also passes when
  `RP·dt` is below `ϵ`), and the viscosity is not tested. In a gravity-driven model the pressure
  span is dominated by the hydrostatic pressure, so `:pressure` is looser and can accept a state
  whose residuals are large against the force that drives the flow, which also limits the
  accuracy of an adjoint computed from it. Each velocity solve targets a `rel_drop` drop of the
  momentum residual on the same scale. The adjoint solve is not affected. Default: `:force`.
  The penalty uses the mean viscosity of the rock cells only (cs-adjoint2026; v0.8.1-QS
  included the air cells), so `:pressure` reproduces v0.8.1-QS variational results exactly only
  in models without air (see `rock_mean_viscosity`).
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
- `adjoint`: Run `solve_VariationalDYREL_adjoint!` after convergence and before updating
  history-dependent state. `ϕ` and the validity masks are frozen for the adjoint. Single MPI
  rank only; an unconverged forward or adjoint solve throws an error instead of returning
  sensitivities. Every adjoint solve starts from `stokes_ad.λV = 0`, `stokes_ad.λP = 0`.
  Default: `false`.
  The adjoint keeps its own DYREL iteration state in `stokes_ad`: it rebuilds the
  preconditioner from its own penalty at the current state, and carries its damping over from one
  adjoint solve to the next; the forward DYREL state is not modified.
- `adjoint_kwargs`: Iteration controls of the adjoint solve that differ from the forward's, as
  a NamedTuple with any of `ϵ`, `rel_drop`, `iterMax_PH`, `iterMax_DR` (or `iterMax`),
  `total_iterMax`, `nout`, `verbose_PH`, `verbose_DR`, `pressure_relaxation`,
  `penalty_scaling`, `penalty_factor`, `inner_solver` and `deflation`, e.g.
  `adjoint_kwargs = (; ϵ = 1.0e-6, total_iterMax = 100_000, verbose_PH = false)`. Options not
  given are those of the forward solve, except `rel_drop` (default `0.1`). `ϵ` defaults to
  the `ϵ` of `dyrel`. Default: `(;)`.
  The default `penalty_scaling = :local` rebuilds the adjoint penalty and preconditioner from
  the local converged viscosity, with `penalty_factor = 320.0` unless specified;
  `penalty_scaling = :global` inherits the forward penalty unchanged and takes no
  `penalty_factor`. The default `inner_solver = :bicgstab` solves the adjoint velocity system
  of each pressure pass with BiCGStab, which needs no damping or eigenvalue estimates and
  tolerates a non-symmetric Jacobian; `inner_solver = :dr` uses damped dynamic relaxation.
  `deflation = k` lets BiCGStab deflate the last `k` solution increments of the pressure
  passes, which helps when a few modes converge very slowly, e.g. a stiff body enclosed by a
  weak layer. Default: `0`, no deflation.
- `observation`: Objective `J` of the adjoint solve, required with `adjoint = true`: a box
  `(; field, center, half_width)` with `J = Σ field` over the nodes inside it, or a weighted
  field `(; field, weights)` with `J = Σ weights · field` and `weights` of the size of the
  observed field (see `observation_mask`). `field` is `:Vx`, `:Vy` or `:P`. Default: `nothing`.
- `gradients`: Optional phase-resolved buffers from `material_controls`, filled by the adjoint
  solve with derivatives with respect to the requested density, stress-law, and viscosity-law
  parameters. Linear and nonlinear viscosity are supported. Default: `(;)`.
- `η_multiplier`: Optional cell-wise viscosity scaling `(; center, vertex)`, applied right after
  the rheology-driven viscosity update, for gradient tests. Pair it with `linear_viscosity = true`.
  Default: `nothing`.

Options may be passed either as plain keywords or bundled as a single
`kwargs = (; ...)` NamedTuple.
"""
function solve_VariationalDYREL!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_incompressible_cap(rheology_of(args), "`solve_VariationalDYREL!`")
    return solve_VariationalDYREL!(
        backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs)
    )
end

solve_VariationalDYREL!(::CPUBackendTrait, stokes, args...; kwargs) =
    _solve_VariationalDYREL!(stokes, args...; kwargs...)

function _solve_DYREL!(
        stokes::JustRelax.StokesArrays,
        stokes_ad::Union{Nothing, JustRelax.AdjointStokesArrays},
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        grid::Geometry{N},
        dt,
        igg::IGG;
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        λ_relaxation_DR = 1,
        λ_relaxation_PH = 1,
        pressure_relaxation = 1,
        iterMax = nothing,
        iterMax_PH = 1.0e3,
        iterMax_DR = isnothing(iterMax) ? 50.0e3 : iterMax,
        total_iterMax = 50.0e3,
        nout = 100,
        rel_drop = 1.0e-2,
        verbose_PH = true,
        verbose_DR = true,
        linear_viscosity = false,
        free_surface = false,
        update_material = true,
        gp_rsf = nothing,
        inertia = false,
        ρ_inertia = nothing,
        adjoint = false,
        observation = nothing,
        gradients = (;),
        adjoint_kwargs = (;),
        η_multiplier = nothing,
        kwargs...,
    ) where {N}

    haskey(kwargs, :rsf) &&
        error("The hand-written `rsf` viscosity fold was removed. Pass GeoParams rate-and-state as `gp_rsf`.")
    adjoint && isnothing(stokes_ad) &&
        throw(ArgumentError("adjoint = true requires AdjointStokesArrays as the second argument"))
    adjoint && check_adjoint_support(Val(N), igg)
    if adjoint && !update_material
        names = prescribed_field_parameters(rheology, keys(gradients), linear_viscosity)
        isempty(names) || @warn(
            "update_material = false: the gradients of $(join(names, ", ")) assume that ρg " *
                "and η were computed from `rheology`; for fields prescribed otherwise, use " *
                "the field sensitivities `stokes_ad.ρ` and `stokes_ad.viscosity`",
            maxlog = 1,
        )
    end

    check_periodic_bcs(stokes, flow_bcs, igg, grid.di.center)

    @copy stokes.P0 stokes.P

    dim = Val(N)
    v_dofs = velocity_dofs(dim, periodic_dims(stokes))
    p_dof = pressure_dof(dim)
    di = grid.di
    _di = grid._di
    di_center = di.center
    ni = size(stokes.P)
    gp_rsf_on = gp_rsf isa JustRelax.RateStateArrays || gp_rsf isa JustRelax.RateStateXY
    if gp_rsf isa NamedTuple
        error("gp_rsf must be a RateStateArrays or a RateStateXY.")
    elseif !isnothing(gp_rsf) && !gp_rsf_on
        error("gp_rsf must be a RateStateArrays (2D) or a RateStateXY (3D antiplane edges).")
    end
    η_xy, mask_xy = _gp_rsf_xy_viscosity(gp_rsf)
    # Physical inertia ρ(V − V0)/dt (V0 = previous converged velocity)
    dt_fs = dt * free_surface
    _inv_dt = (inertia && !isinf(dt) && dt > 0) ? inv(Float64(dt)) : 0.0
    dirichlet_v = velocity_dirichlet_args(flow_bcs, dim)
    if adjoint && gp_rsf_on && !linear_viscosity
        @warn "The rate-and-state adjoint is the series viscosity at frozen Ω. `linear_viscosity = false` also applies the power-law viscosity tangent on the same points." maxlog = 1
    end
    if adjoint && !iszero(_inv_dt)
        @warn "The adjoint momentum residual omits physical inertia. `inertia = true` affects the forward solve only." maxlog = 1
    end

    residuals = @residuals(stokes.R)
    fields = dyrel_fields(dyrel, dim)

    # errors
    err = 1.0
    iter = 0

    # solver loop
    residuals0 = fields.R0

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    # reset plastic multiplier at the beginning of the time step
    stokes.λ .= 0.0
    reset_dyrel_vertex_λ!(dyrel_vertex_λ(stokes, dim))

    # Iteration loop
    err_min = Inf
    err = 1.0
    errV0 = ntuple(_ -> 1.0, dim)
    errPt0 = 1.0
    errV00 = ntuple(_ -> 1.0, dim)
    iter = 0
    ϵ = dyrel.ϵ
    err = 2 * ϵ
    err_evo_tot = Float64[]
    err_evo_V = Float64[]
    err_evo_P = Float64[]
    err_evo_it = Float64[]
    itg = 0
    # small pressure correction θc = P_num + ΔPψ = γ_eff·RP + ΔPψ, assembled by the stress kernel and
    # read (alongside the separately-differenced P) by the momentum kernel. Reuses the dyrel.P_num
    # scratch — P_num is no longer materialized separately.
    θc = dyrel.P_num
    converged = false

    # Cell-centred density for inertia: nothing → from phases; Number → uniform; array → copy
    ρ_inertia_c = @zeros(ni...)
    if !iszero(_inv_dt)
        if isnothing(ρ_inertia)
            compute_ρ!(ρ_inertia_c, phase_ratios, rheology, args)
        elseif ρ_inertia isa Number
            fill!(ρ_inertia_c, Float64(ρ_inertia))
        else
            copyto!(ρ_inertia_c, ρ_inertia)
        end
    end

    # recompute all the DYREL variables
    if update_material
        compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
        compute_ρg!(ρg[end], phase_ratios, rheology, args)
    end
    # Series RSF viscosity before the pseudo-time diagonal. Strain rate is still the
    # previous step (or zero), so a locked fault stays on the linear dashpot.
    if gp_rsf_on
        apply_geoparams_rsf_viscosity!(
            stokes, gp_rsf, phase_ratios, rheology, dt; viscosity_cutoff = viscosity_cutoff,
        )
    end
    # cell-wise viscosity scaling (adjoint gradient tests), applied before `DYREL!` so that the
    # preconditioner is built from the viscosity the solve uses
    if !isnothing(η_multiplier)
        stokes.viscosity.η .*= η_multiplier.center
        stokes.viscosity.ηv .*= η_multiplier.vertex
    end
    DYREL!(dyrel, stokes, rheology, phase_ratios, grid.di, dt; CFL = dyrel.CFL)
    if free_surface
        apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt)
    end
    add_inertia_diagonal!(fields.D..., fields.λmaxV..., ρ_inertia_c, _inv_dt)
    if free_surface || !iszero(_inv_dt)
        update_dτV_α_β!(dyrel)
    end
    apply_geoparams_rsf_dirichlet!(stokes, fields, gp_rsf)

    # Powell-Hestenes iterations
    for itPH in 1:Int(iterMax_PH)
        # update buoyancy forces
        update_material && update_ρg!(ρg, phase_ratios, rheology, args)

        # compute divergence, deviatoric strain rate and pressure residual in one pass
        # isone(itPH) &&
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

        if gp_rsf_on
            apply_geoparams_rsf_viscosity!(
                stokes, gp_rsf, phase_ratios, rheology, dt; viscosity_cutoff = viscosity_cutoff,
            )
        end

        # compute deviatoric stress, refresh τII viscosity, and assemble θc = γ_eff·RP + ΔPψ in one pass
        compute_stress_viscosity_DYREL!(stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_PH, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_xy, mask_xy)
        if gp_rsf_on && !linear_viscosity
            apply_geoparams_rsf_viscosity!(
                stokes, gp_rsf, phase_ratios, rheology, dt; viscosity_cutoff = viscosity_cutoff,
            )
        end
        update_stress_halo!(stokes, dim, linear_viscosity && !gp_rsf_on)
        free_surface_stress_bcs!(stokes, flow_bcs, dim)
        # update_halo!(stokes.λv)
        # update_halo!(stokes.τ.xx_v)
        # update_halo!(stokes.τ.yy_v)
        # update_halo!(stokes.τ.xy)

        # compute velocity residuals
        @parallel (@idx ni) compute_PH_residual_V!(
            residuals...,
            @velocity(stokes)...,
            @velocity_old(stokes)...,
            stokes.P,
            stokes.ΔPψ,
            @stress(stokes)...,
            ρg...,
            ρ_inertia_c,
            _di.center,
            _di.vertex,
            dt_fs,
            _inv_dt,
            dirichlet_v...,
        )
        # Fixed Vx nodes are not unknowns: drop them from the convergence norm.
        apply_geoparams_rsf_dirichlet!(stokes, fields, gp_rsf)

        # pressure residual stokes.R.RP already computed in compute_∇V_strain_rate_RP! above
        # Residual check
        errV = ntuple(d -> norm_mpi(residuals[d]) / √(v_dofs[d]), dim)
        errPt = norm_mpi(stokes.R.RP) / √(p_dof)
        if isone(itPH)
            errV0 = map(x -> x + eps(), errV)
            errPt0 = errPt + eps()
        end
        if itPH == 2
            errPt0 = errPt + eps()
        end
        errV_rel = ntuple(d -> min(errV[d] / errV0[d], errV[d]), dim)
        err = maximum((errV_rel..., min(errPt / errPt0, errPt)))

        if verbose_PH && igg.me == 0
            errV_msg = join(
                ntuple(d -> @sprintf("R%d=%1.3e %1.3e", d, errV[d], errV[d] / errV0[d]), dim),
                ", ",
            )
            @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e - norm[%s, Rp=%1.3e %1.3e] \n", itPH, iter, iter / ni[1], err, errV_msg, errPt, errPt / errPt0)
        end
        igg.me == 0 && isnan(err) && error("NaN detected in outer loop")
        igg.me == 0 && err > 1.0e10 && error("Kaboom! Error > 1e10 in outer loop")
        if err < ϵ
            converged = true
            break
        end

        # Set tolerance of velocity solve proportional to residual
        if err > err_min * 1.05
            # rel_drop = max(rel_drop * 0.1, ϵ)
            rel_drop = max(rel_drop * 0.1, 1.0e-3)
        end
        if err_min > err
            err_min = err
        end

        ϵ_vel = err * rel_drop
        itPT = 0
        while (err > ϵ_vel && itPT ≤ iterMax_DR)
            itPT += 1
            itg += 1
            iter += 1

            # Pseudo-old dudes (only needed by compute_λminV! on residual-check iterations)
            iszero(iter % nout) && foreach(copyto!, residuals0, residuals)

            # compute divergence, deviatoric strain rate and pressure residual in one pass
            compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

            if gp_rsf_on
                apply_geoparams_rsf_viscosity!(
                    stokes, gp_rsf, phase_ratios, rheology, dt; viscosity_cutoff = viscosity_cutoff,
                )
            end

            # Deviatoric stress, τII viscosity refresh, and θc = γ_eff·RP + ΔPψ assembly in one pass
            compute_stress_viscosity_DYREL!(stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_DR, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_xy, mask_xy)
            if gp_rsf_on && !linear_viscosity
                apply_geoparams_rsf_viscosity!(
                    stokes, gp_rsf, phase_ratios, rheology, dt; viscosity_cutoff = viscosity_cutoff,
                )
            end
            update_stress_halo!(stokes, dim, linear_viscosity && !gp_rsf_on)
            free_surface_stress_bcs!(stokes, flow_bcs, dim)

            # Velocity residuals + damped pseudo-transient velocity update (fused; the small pressure
            # correction θc = γ_eff·RP + ΔPψ was assembled by the stress kernel above; P stays separate)
            @parallel (@idx ni) compute_DR_residual_update_V!(
                residuals...,
                @velocity(stokes)...,
                @velocity_old(stokes)...,
                fields.dVdτ...,
                stokes.P,
                θc,
                @stress(stokes)...,
                ρg...,
                ρ_inertia_c,
                fields.D...,
                fields.αV...,
                fields.βV...,
                fields.dτV...,
                _di.center,
                _di.vertex,
                dt_fs,
                _inv_dt,
                dirichlet_v...,
            )
            flow_bcs!(stokes, flow_bcs)
            free_surface_bcs!(
                stokes, flow_bcs, stokes.viscosity.η_vep, grid.di.velocity..., dim
            )
            update_halo!(@velocity(stokes)...)
            apply_geoparams_rsf_dirichlet!(stokes, fields, gp_rsf)

            # Residual check
            if iszero(iter % nout)

                errV = ntuple(d -> norm_mpi(fields.D[d] .* residuals[d]) / √(v_dofs[d]), dim)

                if iter == nout
                    errV_scale = maximum(errV) + eps()
                    errV00 = ntuple(_ -> errV_scale, dim)
                end

                errV_ratio = ntuple(d -> errV[d] / errV00[d], dim)
                err = maximum(errV_ratio)
                isnan(err) && igg.me == 0 && error("NaN detected in inner loop")

                push!(err_evo_tot, err)
                push!(err_evo_V, maximum(errV_ratio))
                push!(err_evo_P, errPt / errPt0)
                push!(err_evo_it, iter)

                #  @printf("it = %d, iter = %d, ϵ_vel = %1.3e, err = %1.3e norm[Rx=%1.3e, Ry=%1.3e] \n", itPT, iter, ϵ_vel, err, errVx, errVy)
                if verbose_DR && igg.me == 0
                    @printf("it = %d, iter = %d, err = %1.3e \n", itPT, iter, err)
                end
                λminV = compute_λminV!(fields, residuals, residuals0, ni, dim)
                @parallel (@idx ni) update_cV!(fields.cV, 2 * √(λminV) * dyrel.c_fact)

                # Optimal pseudo-time steps - can be replaced by AD
                Gershgorin_Stokes_SchurComplement!(dim, fields.D..., fields.λmaxV..., stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, grid.di, dt)
                free_surface && apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt)
                add_inertia_diagonal!(fields.D..., fields.λmaxV..., ρ_inertia_c, _inv_dt)

                # Select dτ
                update_dτV_α_β!(dyrel)
            end
        end

        # update pressure
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, false; args...)
        @. stokes.P += pressure_relaxation * dyrel.γ_eff * stokes.R.RP

        iter > total_iterMax && break
    end

    # The adjoint linearizes around the converged state, so it runs before the plastic pressure
    # correction is absorbed into P and before τ_o is overwritten.
    adjoint && !converged && error(
        "the adjoint needs a converged forward state, but the DYREL solve did not meet ϵ " *
            "(err=$err, ϵ=$ϵ, iterations=$iter, total_iterMax=$total_iterMax)"
    )
    adjoint_out = if adjoint
        solve_DYREL_adjoint!(
            stokes,
            stokes_ad,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            rheology,
            args,
            grid,
            dt,
            igg;
            λ_relaxation_DR,
            λ_relaxation_PH,
            free_surface,
            observation,
            gradients,
            viscosity_cutoff,
            linear_viscosity,
            update_material,
            gp_rsf,
            adjoint_solver_options(
                (;
                    pressure_relaxation, iterMax_PH, iterMax_DR, total_iterMax, nout,
                    rel_drop = 0.1, verbose_PH, verbose_DR,
                ),
                adjoint_kwargs,
            )...,
        )
    end

    # absorb plastic pressure correction into P (mirrors APT: stokes.P .= θ = P + ΔPψ)
    @. stokes.P += stokes.ΔPψ

    # refresh the ∇V diagnostic from the converged velocity field (it is not stored inside the
    # DYREL/PH loop — see compute_∇V_strain_rate_RP!)
    @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)

    # compute vorticity
    compute_vorticity!(stokes, _di, ni, dim)

    # Interpolate shear components to cell center arrays
    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    # accumulate plastic strain tensor
    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))
    copy_stress_vertices!(stokes, dim)

    # Snapshot V → V0 for the next physical time step (inertia). After the adjoint, which
    # linearizes the velocity that just converged.
    if inertia
        for (V, V0) in zip(unpack_velocity(stokes.V), unpack_velocity(stokes.V0))
            copyto!(V0, V)
        end
    end

    # Advance the GeoParams state only after a converged time step (Ω was frozen during iterations
    # and during the adjoint).
    dt_rsf = Inf
    Vp_max = 0.0
    dt_h = Inf
    dt_w = Inf
    dt_c = Inf
    if gp_rsf_on
        update_geoparams_rate_state!(gp_rsf, stokes, phase_ratios, rheology, dt)
        dt_info = compute_dt_geoparams_rsf(gp_rsf, stokes, phase_ratios, rheology, dt)
        dt_rsf = dt_info.dt_rsf
        Vp_max = dt_info.Vp_max
        dt_h = dt_info.dt_h
        dt_w = dt_info.dt_w
        dt_c = dt_info.dt_c
    end

    out = (;
        iter, err_evo_it, err_evo_V, err_evo_P, err_evo_tot, err, converged,
        dt_rsf, Vp_max, dt_h, dt_w, dt_c,
    )
    return adjoint ? (; out..., adjoint = adjoint_out) : out

end

# forward-only entry point: no adjoint arrays
function _solve_DYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        grid::Geometry,
        dt,
        igg::IGG;
        kwargs...,
    )
    return _solve_DYREL!(stokes, nothing, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
end

function _solve_DYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        di::Union{NTuple{2, <:Real}, NTuple{3, <:Real}, NamedTuple},
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
end

# Dimension-agnostic helpers for DYREL

@inline function dyrel_fields(dyrel::JustRelax.DYREL, ::Val{2})
    return (
        D = (dyrel.Dx, dyrel.Dy),
        λmaxV = (dyrel.λmaxVx, dyrel.λmaxVy),
        dVdτ = (dyrel.dVxdτ, dyrel.dVydτ),
        dτV = (dyrel.dτVx, dyrel.dτVy),
        dV = (dyrel.dVx, dyrel.dVy),
        βV = (dyrel.βVx, dyrel.βVy),
        cV = (dyrel.cVx, dyrel.cVy),
        αV = (dyrel.αVx, dyrel.αVy),
        R0 = (dyrel.Rx0, dyrel.Ry0),
    )
end

@inline function dyrel_fields(dyrel::JustRelax.DYREL, ::Val{3})
    return (
        D = (dyrel.Dx, dyrel.Dy, dyrel.Dz),
        λmaxV = (dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz),
        dVdτ = (dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ),
        dτV = (dyrel.dτVx, dyrel.dτVy, dyrel.dτVz),
        dV = (dyrel.dVx, dyrel.dVy, dyrel.dVz),
        βV = (dyrel.βVx, dyrel.βVy, dyrel.βVz),
        cV = (dyrel.cVx, dyrel.cVy, dyrel.cVz),
        αV = (dyrel.αVx, dyrel.αVy, dyrel.αVz),
        R0 = (dyrel.Rx0, dyrel.Ry0, dyrel.Rz0),
    )
end

@inline dyrel_fields(::JustRelax.DYREL, ::Val{N}) where {N} = error("Unsupported dimension $N")

#Dirichlet velocity bc's not implemented yet for 3D
@inline velocity_dirichlet_args(bcs, ::Val{2}) = ((bcs.dirichlet.Vx, bcs.dirichlet.Vy),)
@inline velocity_dirichlet_args(_, ::Val{3}) = ()

# Viscosity residual of a nonlinear rheology: the RMS of |h(τ) - η| / η over the selected points,
# recovered from the relaxed update η_new = η + ν (h(τ) - η). The momentum and continuity
# residuals use the stress of the previous viscosity, so they alone can be small while η is
# still far from the viscosity its stress implies.
function viscosity_residual(η_new, η_old, ν)
    sum_sq = sum_mpi((a, b) -> abs2((a - b) / b), η_new, η_old)
    return sqrt(sum_sq / sum_mpi(_ -> 1.0, η_old)) / ν
end

function viscosity_residual(η_new, η_old, ν, mask)
    sum_sq = sum_mpi((m, a, b) -> m ? abs2((a - b) / b) : zero(a), mask, η_new, η_old)
    return sqrt(sum_sq / max(sum_mpi(m -> m ? 1.0 : 0.0, mask), 1)) / ν
end

# The adjoint differentiates the 2D kernels point by point, and its reverse pass adds into
# neighbouring cells, which would need a summing halo exchange across ranks.
function check_adjoint_support(::Val{N}, igg) where {N}
    N == 2 || throw(ArgumentError("the adjoint DYREL solver is implemented in 2D only"))
    nprocs = hasproperty(igg, :nprocs) ? igg.nprocs : 1
    nprocs == 1 || throw(
        ArgumentError("the adjoint DYREL solver does not support MPI yet (nprocs = $nprocs)")
    )
    return nothing
end

function update_stress_halo!(stokes::JustRelax.StokesArrays, ::Val{2}, linear_viscosity)
    if linear_viscosity
        update_halo!(stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy)
    else
        update_halo!(stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy, stokes.viscosity.ηv)
    end
    return nothing
end

function update_stress_halo!(stokes::JustRelax.StokesArrays, ::Val{3}, _linear_viscosity)
    # The 3D momentum kernels use center viscosity directly; only edge shear stresses need halos.
    update_halo!(stokes.τ.yz, stokes.τ.xz, stokes.τ.xy)
    return nothing
end

# Substitutes a unit scale for a field that is identically zero up to accumulated roundoff, so the
# relative residual norms it normalizes stay finite: the pressure field of a boundary-driven shear
# problem and the velocity field of a hydrostatic one are both of this kind.
#
# The threshold is absolute while the span is dimensional, so a problem nondimensionalized such
# that its true span falls below `sqrt(eps)` has its error deflated instead. Replacing it needs an
# absolute residual scale to fall back on, and no single one covers every problem: the buoyancy
# norm is exactly zero for boundary-driven flow, the pressure span for pure shear. `errPt` has such
# a fallback (see `_solve_VariationalDYREL!`); `errV` does not.
@inline nonzero_span(s) = abs(s) ≤ sqrt(eps(typeof(s))) ? one(s) : s

# Velocity scale of the continuity check `errPt = RP·lx/V`: the velocity magnitude, floored at a
# small fraction of the velocity the pressure span could drive through the stiffest material,
# `Vref = Pspan·lx/η_max`. A field at rest carries round-off noise only, `RP ≈ c·eps·Vref/lx` with
# c ≲ 1, where `errPt` would otherwise compare noise with noise and never converge. Flooring at
# `10·eps/ϵ·Vref` makes that noise read as `≈ 0.1·c·ϵ`, for any tolerance. A moving field is far
# above the floor (2e-9·Vref at ϵ = 1e-6), and even one below it has its relative continuity
# error off by only `floor/V`. The floor does not depend on `dt`, which in a viscous solve can be
# an arbitrary placeholder.
@inline function continuity_velocity_scale(Vscale, Pspan, lx, η_max, ϵ)
    floor_fraction = min(one(Vscale), 10 * eps(typeof(Vscale)) / ϵ)
    V = max(Vscale, floor_fraction * Pspan * lx / η_max)
    return iszero(V) || !isfinite(V) ? one(V) : V
end

# Force density the momentum residuals are measured against: the force that drives the flow, i.e.
# the buoyancy anomaly or, for boundary-driven flow, the deviatoric stress over the domain length.
# The pressure gradient `Pspan/lx` is no such scale in a gravity-driven model: it is dominated by
# the hydrostatic pressure, which balances the mean body force and drives nothing, so a residual
# small against it can leave the driving force barely balanced. A field at rest has a residual of
# hydrostatic round-off, `≈ eps·P/dx`; the floor makes that read as `≈ 0.1ϵ`.
@inline function momentum_force_scale(ρg_anomaly, ρg_rms, τII_max, Pspan, lx, dx_min, ϵ)
    floor_fraction = min(one(ϵ), 10 * eps(typeof(ϵ)) / ϵ * lx / dx_min)
    F = max(ρg_anomaly, τII_max / lx, floor_fraction * max(Pspan / lx, ρg_rms))
    return iszero(F) || !isfinite(F) ? one(F) : F
end

# RMS deviation of the body force from its mean, and its RMS, over the selected cells. A uniform
# body force is balanced by a pressure gradient alone; only its deviation drives flow.
function body_force_scales(ρg, mask = nothing)
    n = max(masked_sum(_ -> 1.0, first(ρg), mask), 1)
    anomaly = total = 0.0
    for f in ρg
        mean = masked_sum(identity, f, mask) / n
        total += masked_sum(abs2, f, mask) / n
        anomaly += masked_sum(x -> abs2(x - mean), f, mask) / n
    end
    return sqrt(anomaly), sqrt(total)
end

masked_sum(f, A, ::Nothing) = sum_mpi(f, A)
masked_sum(f, A, mask) = sum_mpi((m, a) -> m ? f(a) : zero(f(a)), mask, A)
@inline volumetric_compliance(ηb) = ηb > 0 ? inv(ηb) : zero(ηb)

@inline function masked_extrema(mask, A)
    lo = mapreduce((m, a) -> m ? a : typemax(a), min, mask, A)
    hi = mapreduce((m, a) -> m ? a : typemin(a), max, mask, A)
    return lo, hi
end

@inline function masked_value_span(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi > lo ? hi - lo : zero(eltype(A))
end

@inline function masked_value_scale(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi > lo ? max(hi - lo, abs(hi), abs(lo)) : zero(eltype(A))
end

# Total compliance of the valid pressure rows. Zero for an incompressible rheology, where the
# uniform volumetric mode carries no pressure correction and `relax_volumetric_mode!` is a no-op.
function volumetric_compliance_total(ηb, mask)
    return sum_mpi((ηbᵢ, valid) -> valid ? volumetric_compliance(ηbᵢ) : zero(ηbᵢ), ηb, mask)
end

# Variational counterpart: a uniform shift of the retained pressures moves each residual by
# `ϕ.center / ηb`, because the continuity residual is weighted by the rock fraction.
function volumetric_compliance_total(ηb, ϕ::JustRelax.RockRatio, mask)
    return sum_mpi(
        (ηbᵢ, ϕᵢ, valid) -> valid ? ϕᵢ * volumetric_compliance(ηbᵢ) : zero(ηbᵢ),
        ηb, ϕ.center, mask,
    )
end

function relax_volumetric_mode!(P, RP, ηb, mask, relaxation = 1, compliance = volumetric_compliance_total(ηb, mask))
    iszero(compliance) && return nothing
    δ = sum_mpi((RPᵢ, valid) -> valid ? RPᵢ : zero(RPᵢ), RP, mask) / compliance
    @. P += ifelse(mask, relaxation * δ, zero(δ))
    return nothing
end

@inline rayleigh_quotient(numerator, denominator) = iszero(denominator) ? zero(denominator) : abs(numerator) / denominator

function masked_λminV(dV::NTuple{N}, residuals::NTuple{N}, residuals0::NTuple{N}, masks::NTuple{N}) where {N}
    numerator = sum(ntuple(d -> sum_mpi((m, dv, r, r0) -> m ? dv * (r - r0) : zero(dv), masks[d], dV[d], residuals[d], residuals0[d]), Val(N)))
    denominator = sum(ntuple(d -> sum_mpi((m, dv) -> m ? abs2(dv) : zero(abs2(dv)), masks[d], dV[d]), Val(N)))
    return rayleigh_quotient(numerator, denominator)
end

@inline pressure_dof(N) = prod(global_grid_size(N))

# Number of momentum unknowns per direction, used to turn the residual norms into per-degree-of-
# freedom quantities. `global_grid_size` counts vertices, so a direction of `n` cells contributes
# its `n - 1` interior faces, or all `n` of them when it is periodic and the two boundary faces
# collapse onto a single unknown.
function velocity_dofs(::Val{N}, periodic::NTuple{N, Bool}) where {N}
    global_size = global_grid_size(Val(N))
    return ntuple(Val(N)) do d
        @inline
        prod(i -> i == d ? global_size[i] - 2 + periodic[d] : global_size[i] - 1, 1:N)
    end
end

velocity_dofs(::Val{N}) where {N} = velocity_dofs(Val(N), ntuple(_ -> false, Val(N)))

function compute_λminV!(fields, residuals, residuals0, ni, ::Val{N}) where {N}
    @parallel (@idx ni) compute_dV!(fields.dV, fields.dVdτ, fields.βV, fields.dτV)

    numerator = sum(ntuple(d -> sum_mpi(fields.dV[d] .* (residuals[d] .- residuals0[d])), Val(N)))
    denominator = sum(ntuple(d -> sum_mpi(fields.dV[d] .^ 2), Val(N)))
    return rayleigh_quotient(numerator, denominator)
end

function copy_stress_vertices!(stokes::JustRelax.StokesArrays, ::Val{2})
    stokes.τ_o.xx_v .= stokes.τ.xx_v
    return stokes.τ_o.yy_v .= stokes.τ.yy_v
end

function copy_stress_vertices!(stokes::JustRelax.StokesArrays, ::Val{3})
    stokes.τ_o.xx_v .= stokes.τ.xx_v
    stokes.τ_o.yy_v .= stokes.τ.yy_v
    return stokes.τ_o.zz_v .= stokes.τ.zz_v
end
