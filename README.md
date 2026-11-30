# 02-120-Project: Population crashes, growth and genetic variation

**Live app:** https://dqy5p6gtahng9wvgfeyyst.streamlit.app/ (free hosting: if the app has been
idle, press the button to wake it and wait about a minute)

**Research question:** Does a rapid population crash or rapid growth change the genetic
variation of later generations? If so, how long does the effect last?

This project simulates genetic drift and mutation with the Wright-Fisher model, samples DNA
sequences from the simulated populations, and measures genetic variation with nucleotide
diversity (π), Watterson's θ and Tajima's D (Tajima 1989). Each crash or growth scenario is
compared with a steady control population to see when the two can no longer be told apart.

## Answer in brief

- **Yes, both change variation, and the effect lasts far longer than the event.** A
  20-generation crash from N = 200 to N = 10 is still detectable about 800 generations later
  (Tajima's D) and 950 generations later (π).
- **For crashes, strength is what matters**, length / (2 × crash size). A short, severe crash
  and a long, mild one of equal strength take about the same time to recover from. Halving
  the population for 20 generations barely registers.
- **Growth leaves a longer mark than any crash**: about 2.5–6.5 × the new population size in
  generations (about 5,600 generations for growth from N = 200 to 1000).
- **π takes longer to recover than D** after both crashes and growth.
- **Working backwards**, one sample of 20 sequences reveals a severe crash or large growth
  most of the time, but a mild crash looks like a steady population.
- The simulation matches population-genetics theory throughout (π follows its predicted
  values; D averages 0 when steady, is positive after a crash and negative after growth).

**Contents:** [Results](#results) ·
[Site frequency spectrum](#why-d-moves-the-site-frequency-spectrum) ·
[Working backwards](#working-backwards-what-happened-to-this-population) ·
[Linked sites](#linked-sites-does-the-simplification-matter) ·
[Wrong population size](#working-backwards-with-the-wrong-population-size) ·
[Limitations](#limitations) · [Setup](#setup) · [Interactive app](#interactive-app) ·
[Running](#running) · [Tests](#tests) · [How it works](#how-it-works)

## Results

A 20-generation crash from N = 200 (200 simulated populations per line):

![Tajima's D and π after crashes of different sizes](figures/crash_recovery.png)

- During a crash, D jumps positive (rare variants are lost first). It then drops *below* zero
  and climbs back slowly, as new mutations accumulate in the recovering population.
- π falls during the crash and takes hundreds of generations to recover.
- The dotted lines are π predicted by theory alone, with no simulation: each generation
  at size N keeps a share (1 − 1/2N) of the variation, and mutation adds 2μ
  (`expected_sample_pi`). The simulated π follows them closely, which is a check that
  the simulation is right.
- The more severe the crash, the longer the effect lasts. A 20-generation crash to N = 10
  is still detectable roughly 800 generations later for D and 950 for π.

How recovery time depends on crash size (5 random seeds of 200 populations each; dots are
single seeds, lines are averages; times are also saved in `figures/recovery_vs_crash_size.csv`):

![Recovery time against crash size for Tajima's D and π](figures/recovery_vs_crash_size.png)

- Halving the population (N = 100) for 20 generations barely registers: D recovers within
  about 40 generations, and the drop in π is too small to detect.
- Below that, recovery time rises steeply with severity, then levels off around
  600–700 generations for D and 950 for π for crashes to N = 15 or less.
- π takes longer to recover than D for every crash size that π can detect.

Is a short, severe crash worse than a long, mild one? Crashes to N = 40, 20 and 10 lasting
5, 10, 20 or 40 generations, plotted against crash strength, length / (2 × crash size)
(times also saved in `figures/recovery_vs_crash_strength.csv`):

![Recovery time against crash strength for three crash depths](figures/recovery_vs_crash_strength.png)

- Crashes with the same strength take about the same time to recover from, whatever their
  depth. For example, at strength 0.5 (N = 40 for 40 generations, N = 20 for 20, or N = 10
  for 10), D recovers after 520, 506 and 496 generations, and π after 708, 766 and 696.
- This matches theory: each generation at size N multiplies heterozygosity by (1 − 1/2N),
  so a crash of length L at size N_c removes about the same variation whenever L / 2N_c
  is the same.
- So what matters is the strength of the crash, not its depth or length alone: a brief,
  severe crash and a long, mild one of equal strength leave the same mark.

Twenty generations of rapid growth from N = 200:

![Tajima's D and π after growth of different sizes](figures/growth_recovery.png)

- D turns negative (growth adds many new, rare mutations) and stays negative for over
  1,000 generations. The bigger the growth, the more negative D gets.
- π rises slowly toward the larger population's new equilibrium, 4N·μ, which takes
  about 4N generations to reach. Again it follows the theory (dotted lines) closely.

How long does growth leave a mark? After growth the population stays large, so it can never
look like the old steady population again (its π settles permanently higher). Instead, each
grown population is compared with a steady control that has *always* been at the new size:
it has recovered once it looks like it was always that large. Growth from N = 200 to 300,
400, 600 and 1000 over 20 generations, followed for 10 × the new size (5 random seeds of
200 populations each; times also saved in `figures/recovery_vs_growth_size.csv`):

![Recovery time against population size after growth](figures/recovery_vs_growth_size.png)

| Grow to | D recovers (generations, mean ± SD) | π recovers (generations, mean ± SD) |
|---|---|---|
| 300 (1.5×) | 753 ± 162 | 1107 ± 147 |
| 400 (2×) | 1536 ± 160 | 1864 ± 89 |
| 600 (3×) | 3168 ± 826 | 3450 ± 268 |
| 1000 (5×) | 5570 ± 250 | 6520 ± 485 |

- Growth leaves a mark far longer than a crash. Even the most severe crash recovered within
  about 950 generations; growth to N = 1000 takes about 5,600 (D) and 6,500 (π).
- The new size sets the pace. The missing variation fills in by a factor of about
  (1 − 1/2N) per generation at the new size N, so a large population takes a long time to
  build up the variation it should have. Recovery takes about 2.5–6.5 × the new size.
- Bigger jumps take longer even after dividing by the new size (right panel). Part of this is
  biology (a bigger jump leaves a bigger gap to fill), and part is measurement: larger
  populations have more variable sites, so their averages are less noisy and smaller
  leftover gaps can be detected.
- As after crashes, π takes longer to recover than D.

### Why D moves: the site frequency spectrum

Tajima's D compares π, which is driven by variants at middle frequencies, with θ_W, which
counts every variable site and so is driven by rare ones. The site frequency spectrum shows
both at once: how many variable sites are carried by 1, 2, ..., n − 1 of the n sampled
sequences. In a steady population, a site carried by i sequences is expected in
proportion to 1/i. The figure divides each class's share of variable sites by that steady
share, so a steady population lies along 1 (500 populations, n = 20):

![Site frequency spectrum at several times after a crash and after growth](figures/sfs.png)

- Before either event, the spectrum lies along 1, as theory predicts.
- **At the end of a crash** (generation 20), singletons are at about 0.35 × their steady
  share and common variants at about 2 ×: the crash lost the rare variants first. Too few
  rare variants makes D positive.
- **After the crash** (generation 100), the tilt reverses: singletons are *above* their
  steady share (1.34 ×) and middle frequencies below it. The crash removed most of the old
  variation, and every new mutation starts as a singleton, so new rare variants make up
  more of what is left. This is why D dips below zero while the population recovers.
- **After growth**, singletons climb to 1.8 × their steady share by generation 100 and 2 ×
  by generation 500, while every other class falls below 1. A large population gains many
  new mutations each generation, and they have not had time to drift to higher
  frequencies. This is the negative D.

### Working backwards: what happened to this population?

The results above run forwards: given a history, what does variation look like? A real
study works backwards: it has **one sample** of sequences and asks what happened.
`inference.py` answers this with Approximate Bayesian Computation (ABC):

1. **Reference table.** Simulate 200 populations for each of 21 histories (steady; crashes
   to N = 10, 20, 40 or 100 lasting 5, 10, 20 or 40 generations; growth to N = 400, 1000,
   2000 or 4000 over 20 generations), and sample each one every 10 generations for 1000
   generations. This gives 424,200 samples whose history is known. The time since the
   event costs nothing extra: one simulation, sampled at many times, covers them all.
2. **Compare.** Each sample is summarized by π, S and the number of singletons, which
   together capture the shape of the site frequency spectrum. Each is divided by its spread
   among steady samples, so the three are on a common scale.
3. **Keep the closest.** The 500 reference samples nearest the observed one show which
   histories could have produced it. Steady, crash and growth start with equal odds.

To test it, 9,000 reference samples (3,000 each of steady, crash and growth) were each
treated as an observation, and their history was inferred from the rest of the table, after
removing every sample from the same simulated population so no near-copy was left to find:

![How often one sample reveals the right history, and one worked example](figures/inference.png)

- **Severe crashes are clear; mild ones are invisible.** Crashes of strength above 1 are
  recognized 98% of the time in the first 300 generations, strong ones (0.4–1) 84%, but
  moderate (0.1–0.4) and weak (below 0.1) ones only 48% and 34%. A mild crash leaves a sample
  that looks steady, so a third of truly steady samples are also blamed on mild crashes
  (66% are called steady).
- **The crash signal fades** as the population recovers, in line with the recovery times
  above. **Growth gets easier to see with time** (75% in the first 300 generations, 98%
  after 600), because the excess of rare variants keeps building.
- **Strength, not depth or length.** In the worked example (right), the most likely cells
  are at the true strength, 0.5. The method can estimate the strength
  length / (2 × crash size), but not the depth and length separately, as the crash
  strength results above predict.
- **The uncertainty is honest.** The 90% ranges contain the true crash strength 97% of the
  time and the true time since the event 92% of the time. Single samples are noisy, though:
  the typical error in time since a crash is about 220 generations (80 after growth).

The reference table assumes the sample comes from a population with the same N, μ and n,
and, like the rest of this project, that sites drift independently. The next two sections
test what happens when either assumption is wrong.

### Linked sites: does the simplification matter?

The simulation above lets every site drift on its own, as if each were on a different
chromosome. In a real stretch of DNA with no recombination, all sites share one family tree.
`linkage.py` simulates that case: it traces the sampled sequences' ancestry back through the
same size history, and mutations fall on the branches of that one tree. The population model
and mutation rate are the same, so the averages should be too; only how much single samples
vary should change.

![Tajima's D after a crash and recovery times, unlinked against linked sites](figures/linkage.png)

- **Same averages.** After a crash to N = 10 for 20 generations, average D follows the same
  path for linked and unlinked sites (0.97 and 0.77 at the end of the crash; −0.44 and −0.57
  at generation 200).
- **Much noisier single samples.** In steady populations, the middle 90% of single-sample
  D values spans −1.50 to 1.38 for linked sites but only −0.61 to 0.65 for unlinked ones.
  When all sites share one tree, one deep or shallow tree moves every site at once.
- **Shorter measured recovery times.** Linked sites recover sooner by this measure (for a
  crash to N = 10, D after 404 generations instead of 732, π after 616 instead of 918; a crash
  to N = 100 is not detected at all). This is mostly measurement, not biology: the averages
  match, but with noisier samples the leftover difference is lost in the noise sooner. The
  pattern is the same: more severe crashes take longer, and π takes longer than D.

Working backwards with linked samples (3000 test samples per row, 1000 each of steady,
crash and growth; the first row repeats the unlinked test above on this smaller set, so its
numbers differ slightly from the 9000-sample test):

| Test samples | Reference table | Steady called steady | Severe early crash called crash | Growth called growth | 90% range holds crash strength | holds crash time |
|---|---|---|---|---|---|---|
| unlinked | unlinked | 67% | 94% | 91% | 96% | 92% |
| linked | unlinked | 35% | 94% | 88% | 85% | 82% |
| linked | linked | 46% | 81% | 84% | 97% | 91% |

Severe crashes and growth are still recognized with linked samples, but steady samples
are often blamed on an event, and the ranges become overconfident when the table assumes
the wrong model (82% instead of 90% for crash time). A table built from linked
simulations makes the ranges honest again, though the noisier samples leave less to go
on, so fewer histories are recognized. Real DNA, with some recombination, lies between
the two cases.

### Working backwards with the wrong population size

The reference table assumes N = 200 before any event, but a real study only has an estimate
of N. To test this, the same grid of histories was simulated starting from real sizes of 100
to 400 (30 populations per history), and 3000 samples from each (1000 each of steady,
crash and growth) were judged against the N = 200 table. The row for N = 200 uses newly
simulated populations rather than the table's own, so it differs slightly from the tests
above:

![How often working backwards is right when the real population size differs from the assumed one](figures/inference_wrong_size.png)

| Real N | Steady called steady | Severe early crash called crash | Growth called growth | 90% range holds crash time |
|---|---|---|---|---|
| 100 | 0% | 100% | 83% | 56% |
| 130 | 8% | 100% | 86% | 78% |
| 160 | 30% | 93% | 88% | 87% |
| **200 (assumed)** | **68%** | **93%** | **91%** | **90%** |
| 250 | 70% | 93% | 96% | 90% |
| 300 | 27% | 86% | 98% | 87% |
| 400 | 0% | 71% | 100% | 62% |

- **Steady populations are the first casualty.** A population smaller than assumed has less
  variation than a steady N = 200 one, so it looks like it went through a crash; a larger
  one has more, so it looks like it grew. A real N of 250 makes no difference, but at 160 or
  300 only about 30% of steady samples are still called steady, and at half or double the
  assumed N, none are.
- **Severe crashes and growth stay visible.** Their signal is large enough that a severe
  recent crash is still called a crash 71–100% of the time, and growth 83–100%, across the
  whole range.
- **The ranges become overconfident.** The 90% range for time since a crash holds the truth
  only 56–62% of the time at half or double the assumed N.
- So working backwards needs a good estimate of N (and μ) first. A steady verdict is the
  most sensitive to this; a confident crash or growth verdict is more robust.

## Limitations

- **Unlinked sites.** The main simulation lets every site drift on its own, as if each
  were on a different chromosome. Real DNA sequences are partly linked. Linked sites give
  the same averages but noisier single samples (see [linked sites](#linked-sites-does-the-simplification-matter)).
  The averages hold, but with linked sites the measured recovery times come out shorter
  and single-sample results (and working backwards) are less certain than shown here.
- **Recovery times depend on the settings.** They are measured against a steady control
  with 200 simulated populations; more populations detect smaller leftover differences,
  so times are longer. They vary by up to about a hundred generations between random
  seeds after crashes, and several hundred after growth. Compare them only at the same
  settings.
- **Neutral, idealized populations.** Wright-Fisher populations have no selection, no
  migration, no population structure, non-overlapping generations and random mating.
  Every mutation hits a new site (infinite sites), and no site mutates twice.
- **Simple histories.** Each history has one event: a crash with an instant drop and
  instant recovery, or exponential growth to a new size that then stays fixed. Real
  populations may have several events or gradual changes.
- **Working backwards needs the right settings.** The reference table assumes
  N = 200, μ = 0.0125 and n = 20, and only the histories in its grid. A real study would
  need to estimate N and μ first (see
  [wrong population size](#working-backwards-with-the-wrong-population-size)).
- **Small populations.** To keep the runs fast, populations have hundreds to a few
  thousand individuals, far fewer than most real species. Theory suggests the results
  scale with N (time measured relative to N, crash strength as length / 2N), but larger
  sizes were not simulated directly.

## Setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv          # on Debian/Ubuntu, first: sudo apt install python3-venv
.venv/bin/pip install -r requirements.txt
```

## Interactive app

The app is online at https://dqy5p6gtahng9wvgfeyyst.streamlit.app/, hosted free on Streamlit
Community Cloud, which rebuilds it from this repository's `main` branch after every push. It
runs slower there than on a fast computer. To run it yourself:

```bash
.venv/bin/streamlit run app.py
```

This opens the app in your browser. It has two modes, chosen at the top of the sidebar.

**Explore an event.** Pick a steady, crash or growth history in the sidebar
(normal and event population size, event length, mutation rate, sample size, number of
populations), or press one of the **Examples** buttons, then press **Run simulation**
(about 5–60 seconds; the app shows an estimate first, and a progress bar shows how far it
has got. Settings that were already simulated come back at once, and settings estimated to
take over 2 minutes cannot be run). The app simulates the event alongside a steady control
and shows:

- **Averages over time:** Tajima's D, π, θ_W and S averaged over the populations, with the
  generation at which the event can no longer be told apart from the control. For π, dotted
  lines show the theory's prediction.
- **Site frequency spectrum:** an animation of the spectrum of the event and the control,
  relative to a steady population's (as in the figure above). Press **▶ Play** to watch
  rare variants vanish during a crash and return as the population recovers, or drag the
  slider. A small chart of population size above it marks the generation shown.
- **Single samples:** how often one sample from one population has a D outside the middle
  95% of D values in the steady control, and an animated histogram of D across populations
  over time.
- **Data:** the numbers behind the charts, including the theory's π.

**Work backwards.** Infers the history from one sample (see above). Either let the app
simulate a **mystery population** (it picks a random history and shows one sample's π, S
and singletons; press **Reveal the truth** afterwards), or **enter your own numbers**. The
app shows the chance of steady, crash and growth, the likely strength (or size after
growth) and time since the event, and a heat map of the possibilities. The app's reference
table (N = 200, μ = 0.0125, n = 20) is included in `inference_cache/`, so this mode starts at
once.

The simulation lets every site drift independently, as if sites were unlinked. This gives
the right averages, but D varies less from population to population than Tajima's test
assumes (it assumes linked sites with no recombination). Tajima's standard limits would
therefore almost never flag a sample, so the app takes its limits from the simulated
steady control instead. The app shows Tajima's limits alongside for comparison. (The
[linked sites](#linked-sites-does-the-simplification-matter) section tests what changes
when sites are linked.)

## Running

| Command | What it does | Time |
|---|---|---|
| `.venv/bin/python plots.py` | Makes all nine figures in `figures/` | ~25 min |
| `.venv/bin/python plots.py crash` | Only the crash figure | ~15 s |
| `.venv/bin/python plots.py growth` | Only the growth figure | ~50 s |
| `.venv/bin/python plots.py severity` | Only the recovery time vs. crash size figure, plus its CSV | ~1 min |
| `.venv/bin/python plots.py length` | Only the crash length vs. depth figure, plus its CSV | ~2 min |
| `.venv/bin/python plots.py growthsize` | Only the recovery time vs. growth size figure, plus its CSV | ~10 min |
| `.venv/bin/python plots.py sfs` | Only the site frequency spectrum figure | ~25 s |
| `.venv/bin/python plots.py inference` | Only the working-backwards figure | ~1.5 min (+45 s the first time) |
| `.venv/bin/python plots.py linkage` | Only the linked-sites figure, plus the inference test with linked samples | ~6 min (+1 min the first time) |
| `.venv/bin/python plots.py wrongsize` | Only the wrong-population-size figure | ~2 min |
| `.venv/bin/python inference.py` | Builds the reference table, infers four mystery populations and prints the validation | ~1 min (+45 s the first time) |
| `.venv/bin/python recovery.py` | Prints recovery times for crashes of several sizes | ~20 s |
| `.venv/bin/python diversity.py` | Prints average Tajima's D over time for steady, crash and growth | ~5 s |
| `.venv/bin/python infinite_sites.py` | Runs one population to equilibrium and prints its variation | <1 s |
| `.venv/bin/python wright_fisher.py` | Single-locus drift demos | <1 s |
| `.venv/bin/python linkage.py` | Compares linked and unlinked sites in a steady population | ~10 s |

Times are for an 8-core computer. The severity, length and growthsize figures repeat their
experiment with 5 random seeds, which run at the same time on different CPU cores; with
fewer cores they take longer, but give exactly the same results.

## Tests

```bash
.venv/bin/python -m unittest -v test_wright_fisher test_infinite_sites test_diversity test_recovery test_inference test_app test_animation test_linkage
```

The 102 tests take about 55 seconds. Besides unit tests with hand-worked answers, they check
the simulation against population-genetics theory:

- A neutral allele fixes with probability equal to its starting frequency.
- Heterozygosity shrinks by a factor of (1 − 1/2N) each generation, through a crash.
- With mutation, total heterozygosity follows H′ = (1 − 1/2N)(H + 2μ) and levels off at 4Nμ − 2μ.
- In a steady population, E[π] = E[θ_W] = 4Nμ and Tajima's D averages about 0.
- Tajima's D is positive just after a crash and negative after rapid growth.
- The 5% limits of Tajima's test are near ±1.96 for large samples and widen at stricter levels.
- Limits taken from one set of steady populations flag about 5% of a new set.
- After growth, π recovers against a control at the new size but never against one at the old size.
- The theory for π (`expected_sample_pi`) equals 4Nμ at equilibrium and matches simulated
  samples through a crash.
- In a steady population the site frequency spectrum matches θ/i in every class; just
  after a crash singletons are too few, and during growth too many.
- Running seeds in parallel gives exactly the same recovery times as running them one
  after another.
- The app runs even when a crash leaves fewer gene copies than the usual sample size:
  the sample size is limited to 2N during a crash (`test_app.py` drives the real app), and
  shows both animations, also when the same settings are run again.
- The app's run-time estimate keeps the default settings runnable, errs on the slow side
  (checked against measured times) and turns off **Run simulation** for settings that
  would take many minutes.
- Each **Examples** button sets the controls it names, resets the others to their defaults,
  and gives settings that can run.
- Each animation has one frame per recorded generation, fixed axes, and frames that
  match the simulated numbers.
- Working backwards finds a recent severe crash and large growth from single samples, and
  gives each kind 1/3 prior odds even though the grid has more crash histories.
- Linked sites give the same averages as unlinked ones (π, θ_W and singletons all near 4Nμ
  when steady; D positive and π matching just after a crash), but D varies at least 1.8 ×
  as much between samples. A sample from generation 1 has only singletons, since
  generation 0 has no variation.

## How it works

| File | Contents |
|---|---|
| `wright_fisher.py` | One locus, two alleles: one generation of drift, population size histories (`make_crash_history`, `make_growth_history`), fixation probability. Also holds the shared random number generator (`set_seed`). |
| `infinite_sites.py` | Many sites under the infinite-sites model: every mutation hits a new site. `sites_generation_many` advances many independent populations in one NumPy call. `expected_sample_pi` predicts the average π for any population size history from theory alone. |
| `diversity.py` | Samples n sequences without replacement and computes S, π, θ_W and Tajima's D. `average_sample_stats` averages them over many populations at chosen generations; `sample_stats_per_trial` keeps each population's values. `tajima_critical_values` gives the limits of Tajima's test, and `control_limits` the limits from simulated steady populations. `sample_stats_and_sfs` also averages the site frequency spectrum, and `sfs_ratio` compares its shape with a steady population's. |
| `recovery.py` | Compares event populations with one steady control and finds the recovery time: the first generation after which they stay within 4 standard errors of each other. The control can be a different size from the starting population (`control_size`), which `growth_recovery_times` uses to compare grown populations with a control at the new size. `run_in_parallel` runs independent seeds on separate CPU cores; each seed sets its own random numbers, so the results are the same as running them one after another. |
| `inference.py` | Works backwards from one sample: builds the reference table (`build_reference_table`, saved in `inference_cache/`), keeps the closest simulated samples (`infer`), summarizes them (`summarize`) and tests the method on samples with known histories (`validate`). |
| `plots.py` | Draws the figures above. |
| `app.py` | The interactive Streamlit app. |
| `linkage.py` | Simulates completely linked sites (no recombination): each sample's family tree is traced back through the size history (`linked_sample_stats`), and mutations fall on its branches. Same inputs and outputs as `sample_stats_per_trial`, so `compare_histories`, `recovery_times_over_seeds` (`simulate=`) and `build_reference_table` (`linked=True`) can use it instead. |
| `animation.py` | Builds the app's animated Plotly charts (the site frequency spectrum and the spread of D over time), with play and pause buttons, a slider and a time marker. |

Each simulation starts with no variation and runs a burn-in of 10N generations at the normal
size, so variation reaches equilibrium before the crash or growth begins.

Each file starts with pseudocode for its main functions.

## Reference

Tajima, Fumio. "Statistical Method for Testing the Neutral Mutation Hypothesis by DNA
Polymorphism." *Genetics*, vol. 123, no. 3, 1989, pp. 585–595.
https://doi.org/10.1093/genetics/123.3.585
