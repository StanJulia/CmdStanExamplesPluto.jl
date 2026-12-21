using Test

# Every Pluto notebook in `notebooks/` must run top to bottom without an
# error; each ends with a `@testset` of the example's checks.
#
# Each notebook runs in its own Julia process, with this project active,
# and is loaded with `REPL.softscope`, the scoping Pluto uses for cells.
# Plots are built but not looked at.
#
# Environment variables:
#   CSEP_NOTEBOOKS  only run notebooks whose path contains one of these
#                   (comma separated), e.g. CSEP_NOTEBOOKS=Bernoulli,LKJ
#   CSEP_ALL        "true" also runs the optional notebooks (RedCardsStudy:
#                   downloads 32 MB once and takes a few minutes)
#   CSEP_NTASKS     number of notebooks run at once (default 2)
#   CSEP_TIMEOUT    seconds allowed per notebook (default 1200)

const PROJECT_DIR = dirname(@__DIR__)
const NOTEBOOK_DIR = joinpath(PROJECT_DIR, "notebooks")
const LOG_DIR = mkpath(joinpath(@__DIR__, "logs"))

const OPTIONAL = ["RedCardsStudy"]
const FILTERS = filter(!isempty, strip.(split(get(ENV, "CSEP_NOTEBOOKS", ""), ",")))
const ALL = lowercase(get(ENV, "CSEP_ALL", "false")) == "true"
const NTASKS = parse(Int, get(ENV, "CSEP_NTASKS", "2"))
const TIMEOUT = parse(Int, get(ENV, "CSEP_TIMEOUT", "1200"))

function find_notebooks(dir)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        endswith(name, ".jl") || continue
        path = joinpath(root, name)
        occursin("### A Pluto.jl notebook ###", read(path, String)) || continue
        rel = relpath(path, dir)
        isempty(FILTERS) || any(f -> occursin(f, rel), FILTERS) || continue
        ALL || !isempty(FILTERS) || !any(o -> occursin(o, rel), OPTIONAL) || continue
        push!(files, path)
    end
    return sort(files)
end

function run_notebook(path)
    logfile = joinpath(LOG_DIR, replace(relpath(path, NOTEBOOK_DIR), r"[/ :]" => "_") * ".log")
    script = "using REPL; include(REPL.softscope, ARGS[1])"
    # `Pkg.test()` sets JULIA_LOAD_PATH (and JULIA_PROJECT) for its own process,
    # without `@stdlib`, so a notebook process would not find REPL. Each notebook
    # gets Julia's default load path, as when this file is run directly.
    env = filter(p -> !(p.first in ("JULIA_LOAD_PATH", "JULIA_PROJECT")), ENV)
    cmd = setenv(`$(Base.julia_cmd()) --project=$PROJECT_DIR -e $script $path`, env)
    start = time()
    proc = open(pipeline(ignorestatus(cmd); stdout = logfile, stderr = logfile, append = false))
    timed_out = false
    while process_running(proc)
        if time() - start > TIMEOUT
            kill(proc)
            timed_out = true
            break
        end
        sleep(1)
    end
    wait(proc)
    ok = !timed_out && success(proc)
    println(ok ? "  ✓ " : "  ✗ ", relpath(path, NOTEBOOK_DIR),
            " (", round(Int, time() - start), " s)", timed_out ? " timed out" : "")
    return (; path, ok, timed_out, logfile)
end

notebooks = find_notebooks(NOTEBOOK_DIR)
println("Running $(length(notebooks)) notebooks, $NTASKS at a time (logs in $LOG_DIR).")

results = asyncmap(run_notebook, notebooks; ntasks = NTASKS)

@testset "Notebooks" begin
    for r in results
        if !r.ok
            println("\n---- ", relpath(r.path, NOTEBOOK_DIR), r.timed_out ? " (timed out)" : "",
                    ": last 40 lines of its log ----")
            lines = readlines(r.logfile)
            foreach(println, lines[max(1, end - 39):end])
        end
        @test r.ok
    end
end
