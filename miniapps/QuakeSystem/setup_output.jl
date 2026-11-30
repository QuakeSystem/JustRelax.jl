# Shared run output for the QuakeSystem miniapps.
#
#     files = setup_output(@__FILE__)
#     csv = output_file(files, "probe.csv")
#     save_setup_vtk(files, xvi, it, t) do vtk
#         vtk["P", VTKCellData()] = pressure
#     end
#
# A run writes `<setup>.pvd` next to the source file, and puts every VTK snapshot
# and CSV inside `<setup>/`. A snapshot is named
#
#     <setup>_<step>_<years>_yr_<seconds>_sec.vtr
#
# with years to two decimals and seconds to five. The extension is `.vtr` because
# these grids are rectilinear; WriteVTK and the `.pvd` collection use that type.
# One year is 365.25 days.

using Printf
using WriteVTK

const SEC_PER_YEAR = 365.25 * 24 * 60 * 60

struct SetupOutput
    name::String
    source_dir::String
    dir::String
    pvd::String
end

"""
    setup_output(source_file; name = file stem)

Prepare a clean output layout for the setup in `source_file`.

The `.pvd` is `<directory of source_file>/<name>.pvd`. Snapshots and other
files go in `<directory of source_file>/<name>/`. A previous `.pvd` and the
previous files in that folder are removed.
"""
function setup_output(source_file::AbstractString; name::AbstractString = splitext(basename(source_file))[1])
    source_dir = dirname(abspath(source_file))
    folder = joinpath(source_dir, name)
    mkpath(folder)
    pvd = joinpath(source_dir, name)
    rm(pvd * ".pvd"; force = true)
    for path in readdir(folder; join = true)
        isfile(path) && rm(path; force = true)
    end
    return SetupOutput(String(name), source_dir, folder, pvd)
end

"Path of `filename` inside the setup's output folder."
output_file(files::SetupOutput, filename::AbstractString) = joinpath(files.dir, filename)

"`.pvd` path ParaView should open."
pvd_file(files::SetupOutput) = files.pvd * ".pvd"

"""Path of one snapshot, including the `.vtr` extension."""
function vtk_snapshot_path(files::SetupOutput, it::Integer, t_seconds::Real)
    years = Float64(t_seconds) / SEC_PER_YEAR
    tag = @sprintf("%s_%d_%.2f_yr_%.5f_sec.vtr", files.name, Int(it), years, Float64(t_seconds))
    return joinpath(files.dir, tag)
end

"""
    save_setup_vtk(fill, files, xvi, it, t; compress = false)

Write one rectilinear snapshot and append it to the setup `.pvd`. `fill`
receives the open VTK file. The collection time is `t` in seconds.

The `.vtr` extension is part of the path passed to WriteVTK. The seconds field
contains a decimal point, and WriteVTK would otherwise treat that as an extension.
"""
function save_setup_vtk(fill::Function, files::SetupOutput, xvi, it::Integer, t_seconds::Real; compress::Bool = false)
    path = vtk_snapshot_path(files, it, t_seconds)
    vtk_grid(path, xvi...; compress = compress) do vtk
        fill(vtk)
        paraview_collection(files.pvd; append = true) do collection
            collection_add_timestep(collection, vtk, Float64(t_seconds))
        end
    end
    return path
end
