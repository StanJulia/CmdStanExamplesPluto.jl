# CmdStanExamplesPluto

[![notebooks](https://github.com/StanJulia/CmdStanExamplesPluto.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/StanJulia/CmdStanExamplesPluto.jl/actions/workflows/CI.yml?query=branch%3Amain)

Pluto notebooks for the [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl)
examples, one notebook per example script. Each notebook runs the example with
[CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) 7, shows the summary and
the other ways to read the results, and plots them with CairoMakie and
AlgebraOfGraphics. It ends with the example's `@test` checks.

The notebooks mirror the `examples/` folder of CmdStanExamples: for example,
`notebooks/Methods/Quap/howell1.jl` runs `examples/Methods/Quap/howell1.jl`.

## Usage

The notebooks need:

* Julia 1.11 or later.
* CmdStan 2.40 or later, with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`)
  set to its folder, e.g. in `~/.julia/config/startup.jl`.
* [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl) cloned
  next to this project, as `~/.julia/dev/CmdStanExamples`. It is not
  registered; `Project.toml` finds it through `[sources]`.

1. Clone both projects into `~/.julia/dev` and install the dependencies:

```
$ cd ~/.julia/dev
$ git clone https://github.com/StanJulia/CmdStanExamples.jl.git CmdStanExamples
$ git clone https://github.com/StanJulia/CmdStanExamplesPluto.jl.git CmdStanExamplesPluto
$ cd CmdStanExamplesPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

2. Start Pluto from an environment that includes it:

```
$ cd notebooks
$ julia -e 'using Pluto; Pluto.run()'
```

3. In the Pluto page, type `./` in the `open a file` box and pick a folder and
   a notebook.

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))`,
so they run in this project's environment instead of Pluto's built-in
package manager. That is why the project has to be in `~/.julia/dev`.
Switching between notebooks is also much faster this way.

## Plot helpers

`src/CmdStanExamplesPluto.jl` holds the helpers the notebooks share. They take
a `StanResult`; `plot_density`, `plot_trace`, `plot_pairs` and `draws_long` also
take a `DataFrame` made from one. `summary_df` and `plot_intervals` run CmdStan's
`stansummary`, so they need the `StanResult` itself:

| Function | What it does |
|---|---|
| `summary_df(fit, vars)` | CmdStan's `stansummary` as a DataFrame, all its columns (Mean, MCSE, StdDev, MAD, percentiles, ESS, R_hat), without `lp__` and the other sampler rows; `columns = [...]` narrows it |
| `plot_density(fit, vars)` | a density per variable, one line per chain |
| `plot_trace(fit, vars)` | a trace plot per variable |
| `plot_intervals(fit, vars)` | the mean and 5%–95% interval of each element |
| `plot_pairs(fit, "a", "b")` | a scatter plot of two columns, colored by chain |
| `draws_long(fit, vars)` | the draws in long form (`chain`, `draw`, `parameter`, `value`), for your own AlgebraOfGraphics plots |

Variables are given by their Stan name: `:b` selects `b.1`, `b.2`, …, while
`"Rho.1.2"` selects a single element.

`notebook_layout()`, which widens Pluto's main column, comes from
[StatisticalRethinkingCmdStanPlutoSupport.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingCmdStanPlutoSupport.jl);
the notebooks import only that name from it.

`density` is exported by both Makie and AlgebraOfGraphics, so the notebooks
write `AlgebraOfGraphics.density()`.

## Notebooks

| Notebook | What it shows |
|---|---|
| `Bernoulli/bernoulli.jl` | basic sampling; `Chains`, `DataFrame`, `stansummary`; draws against the exact Beta posterior |
| `Bernoulli/bernoulli2.jl` | one model, two runs with their own files; warmup draws |
| `Binomial/binomial.jl` | prior and posterior predictive draws (integer generated quantities) |
| `Binormal/binormal.jl` | a model without data; a pair plot |
| `EightSchools/schools8.jl` | non-centered eight schools; nested DataFrame; shrinkage plot |
| `Walkthrough/walkthrough1.jl` | the smallest complete run, per-chain summaries |
| `Walkthrough/walkthrough2.jl` | simulated data, inits, flat and shaped results; collinear slopes |
| `Walkthrough/walkthrough3.jl` | plotting the posterior with Makie and with AlgebraOfGraphics |
| `ARM/Ch03/Kid/kidscore.jl` | linear regression with fitted lines and posterior draws of them |
| `Chimpanzees/chimpanzees.jl` | selected chains, starting values, nested results |
| `Diagnose/diagnose.jl` | Neal's funnel: `sampler_diagnostics`, centered vs non-centered, divergences |
| `Dyes/dyes.jl` | matrix data in a `Dict` or `NamedTuple`; regrouped `Chains` sections |
| `InferenceData/inferencedata.jl` | `InferenceData` with warmup, log likelihood, posterior predictive and observed data |
| `LKJ/sr2_m14.6.jl` | an instrumental variable with a correlation matrix |
| `LKJ/test_LKJ.jl` | `corr_matrix` vs its Cholesky factor, against the true values |
| `Methods/Diagnose/diagnose.jl` | the `Diagnose` method: autodiff vs finite-difference gradients |
| `Methods/GenerateQuantities/generate_quantities.jl` | generated quantities from earlier draws |
| `Methods/Include/include.jl` | `#include` and string interpolation in a Stan program |
| `Methods/Optimize/optimize.jl` | the mode, saved iterations, `jacobian = true` |
| `Methods/Pathfinder/pathfinder.jl` | Pathfinder, and NUTS started from it |
| `Methods/Quap/howell1.jl` | `quap` (Optimize + Laplace) compared with NUTS |
| `Methods/Variational/variational.jl` | ADVI against the exact posterior |
| `WaffleDivorce/waffle_divorce.jl` | regression with a posterior band; log likelihood |
| `PosteriorDB/posteriordb.jl` | a posteriordb model against its reference posterior |
| `RedCardsStudy/redcardstudy.jl` | `reduce_sum`: processes vs threads (downloads 32 MB once; takes minutes) |

The script examples' random data are seeded here, so the notebooks give the
same data on every run.

## Running all notebooks

The test runs each notebook in its own Julia process and runs the checks at
its end:

```
$ julia --project=. test/runtests.jl
```

Logs go to `test/logs/`. If a notebook fails, the end of its log is printed.

| Variable | Effect |
|---|---|
| `CSEP_NOTEBOOKS=Bernoulli,LKJ` | only run notebooks whose path contains one of these |
| `CSEP_ALL=true` | also run the optional `RedCardsStudy` notebook |
| `CSEP_NTASKS=4` | notebooks run at once (default 2) |
| `CSEP_TIMEOUT=1800` | seconds allowed per notebook (default 1200) |
