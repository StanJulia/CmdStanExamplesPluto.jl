"""
    CmdStanExamplesPluto

Helpers for the Pluto notebooks in this project: a summary table,
and AlgebraOfGraphics plots of CmdStan.jl results (densities, traces,
intervals and pair plots).

Every function that takes a result accepts a `StanResult` or a `DataFrame`
made from one (`DataFrame(fit)`, possibly with `warmup = true`).
Variables are given by their Stan name: `:theta`, `:b` (all of `b.1`, `b.2`,
…) or a single element as its column name, e.g. `"Rho.1.2"`.
"""
module CmdStanExamplesPluto

using CmdStan: StanResult, stan_summary
using DataFrames
using AlgebraOfGraphics
using CairoMakie

export expand_vars, draws_long, summary_df,
    plot_density, plot_trace, plot_intervals, plot_pairs

const META_COLUMNS = ("chain", "draw")
is_internal(name::AbstractString) = endswith(name, "__")

as_dataframe(x::AbstractDataFrame) = x
as_dataframe(r::StanResult) = DataFrame(r)

"""
    expand_vars(df, vars = nothing) -> Vector{String}

The columns of `df` that hold the variables in `vars`: `:b` gives `"b.1"`,
`"b.2"`, …; `"b.1"` gives just that column. With `vars = nothing`: every
column except `chain`, `draw` and CmdStan's own (`lp__`, `divergent__`, …).
"""
function expand_vars(df::AbstractDataFrame, vars = nothing)
    vars === nothing &&
        return filter(c -> !(c in META_COLUMNS) && !is_internal(c), names(df))
    cols = String[]
    for v in string.(collect(vars))
        hits = filter(c -> c == v || startswith(c, v * "."), names(df))
        isempty(hits) && throw(ArgumentError("no column for variable `$v`"))
        append!(cols, hits)
    end
    cols
end

"""
    draws_long(x, vars = nothing) -> DataFrame

Draws in long form, with columns `chain`, `draw`, `parameter` and `value`:
the shape AlgebraOfGraphics needs for faceting and coloring.
"""
function draws_long(x, vars = nothing)
    df = as_dataframe(x)
    chain = "chain" in names(df) ? df.chain : ones(Int, nrow(df))
    draw = "draw" in names(df) ? df.draw : collect(1:nrow(df))
    reduce(vcat, [DataFrame(chain = chain, draw = draw, parameter = c,
                            value = Float64.(df[!, c])) for c in expand_vars(df, vars)])
end

"""
    summary_df(r::StanResult, vars = nothing; columns = nothing,
               percentiles = nothing, sig_figs = nothing) -> DataFrame

CmdStan's `stansummary` as a DataFrame, without CmdStan's own rows
(`lp__`, …), for the variables in `vars` (all of them by default).

All of `stansummary`'s columns are shown: Mean, MCSE, StdDev, MAD, the
percentiles, ESS_bulk, ESS_tail, ESS_bulk/s and R_hat. Pass `columns` (names
of columns to keep, `"name"` always included) for a narrower table.
`percentiles` and `sig_figs` go to `stan_summary`.

### Example
```julia
summary_df(fit, [:mu, :tau])
summary_df(fit; columns = ["Mean", "MAD", "ESS_bulk", "R_hat"])
summary_df(fit; percentiles = [2.5, 50, 97.5])
```
"""
function summary_df(r::StanResult, vars = nothing; columns = nothing,
        percentiles = nothing, sig_figs = nothing)
    s = DataFrame(stan_summary(r; percentiles, sig_figs))
    s = s[.!endswith.(s.name, "__"), :]
    if vars !== nothing
        keep = string.(collect(vars))
        s = s[[any(v -> n == v || startswith(n, v * "["), keep) for n in s.name], :]
    end
    columns === nothing && return s
    select(s, unique(["name"; intersect(string.(columns), names(s))]))
end

# Figure size for `n` facets laid out in a grid of at most 3 columns.
function grid_size(n)
    ncol = min(n, 3)
    (min(320 * ncol + 120, 1100), 260 * cld(n, ncol) + 40)
end

"""
    plot_density(x, vars = nothing; by_chain = true, figsize = nothing)

A kernel density per variable (one panel each), one line per chain.
"""
function plot_density(x, vars = nothing; by_chain::Bool = true, figsize = nothing)
    long = draws_long(x, vars)
    np = length(unique(long.parameter))
    m = by_chain ?
        mapping(:value => "value", color = :chain => nonnumeric => "chain",
                layout = :parameter => presorted) :
        mapping(:value => "value", layout = :parameter => presorted)
    plt = data(long) * m * AlgebraOfGraphics.density()
    draw(plt; facet = (; linkxaxes = :none, linkyaxes = :none),
         figure = (; size = something(figsize, grid_size(np))))
end

"""
    plot_trace(x, vars = nothing; figsize = nothing)

Trace plots, one row per variable, one line per chain.
"""
function plot_trace(x, vars = nothing; figsize = nothing)
    long = draws_long(x, vars)
    np = length(unique(long.parameter))
    plt = data(long) *
          mapping(:draw => "draw", :value => "value",
                  color = :chain => nonnumeric => "chain", row = :parameter => presorted) *
          visual(Lines; linewidth = 0.6)
    draw(plt; facet = (; linkyaxes = :none),
         figure = (; size = something(figsize, (900, 170 * np + 60))))
end

"""
    plot_intervals(r::StanResult, vars = nothing; figsize = (800, 420))

Posterior mean (dot) and 5%–95% interval (bar) per variable, from
`stansummary`.
"""
function plot_intervals(r::StanResult, vars = nothing; figsize = (800, 420))
    s = summary_df(r, vars)
    iv = DataFrame(name = String.(s.name), mean = s.Mean,
                   lower = s[!, "5%"], upper = s[!, "95%"])
    x = :name => presorted => ""
    plt = data(iv) * (
        mapping(x, :lower => "value", :upper => "value") * visual(Rangebars; whiskerwidth = 8) +
        mapping(x, :mean => "value") * visual(Scatter; markersize = 10))
    draw(plt; axis = (; title = "Posterior mean and 5%–95% interval",
                       xticklabelrotation = length(iv.name) > 6 ? π / 4 : 0.0),
         figure = (; size = figsize))
end

"""
    plot_pairs(x, a, b; figsize = (600, 500), markersize = 4, alpha = 0.4)

Scatter plot of the draws of two columns (e.g. `"b.1"`, `"b.2"`), by chain.
"""
function plot_pairs(x, a, b; figsize = (600, 500), markersize = 4, alpha = 0.4)
    df = as_dataframe(x)
    color = "chain" in names(df) ? (; color = :chain => nonnumeric => "chain") : (;)
    plt = data(df) * mapping(Symbol(a), Symbol(b); color...) *
          visual(Scatter; markersize, alpha)
    draw(plt; figure = (; size = figsize))
end

end # module
